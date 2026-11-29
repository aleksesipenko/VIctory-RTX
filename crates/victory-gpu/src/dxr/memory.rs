use super::capture::Checked;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, Weak};
use windows::Win32::Graphics::{
    Direct3D::ID3DDestructionNotifier, Direct3D12::*, Dxgi::Common::*, Dxgi::*,
};
use windows::core::Interface;

const MIB: u64 = 1 << 20;
const SLAB: u64 = 64 * MIB;
static SLAB_BYTES: AtomicU64 = AtomicU64::new(0);
/// Bytes of the slabs handed out as BLAS slices (live or retiring).
static SLAB_USED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn slab_bytes() -> u64 {
    SLAB_BYTES.load(Ordering::Relaxed)
}
pub(super) fn slab_used() -> u64 {
    SLAB_USED.load(Ordering::Relaxed)
}

/// What the upload budget (`crate::host::upload_vram_ceiling`) keeps for
/// slabs not made yet: [`room_target`] less the slabs' bytes.
pub(crate) fn slab_headroom() -> u64 {
    if !super::requested() {
        return 0;
    }
    room_target().saturating_sub(slab_bytes())
}

/// What a sidecar buffer is for, for its own-bytes census ([`own`]). Every
/// [`Memory::buffer`] is counted under one from creation until the D3D
/// resource is destroyed (the last COM reference: a flight, a pool, a pin,
/// a descriptor), by a destruction callback.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Class {
    /// 64 MiB BLAS slabs (and an oversized BLAS's own).
    Slab,
    /// One committed buffer per TLAS.
    Tlas,
    Scratch,
    /// The decode pass's index output.
    Expand,
    /// Patched instance descriptors.
    Instances,
    /// The BLAS address table the patcher reads.
    Table,
    /// Postbuild/report buffers.
    Report,
    /// Upload and readback heaps (the PC's memory on a discrete card).
    Host,
}
const CLASSES: usize = 8;
static OWN: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];

pub(crate) fn own(class: Class) -> u64 {
    OWN[class as usize].load(Ordering::Relaxed)
}
/// The sidecar's own bytes in the card's memory (every class but [`Class::Host`]).
pub(crate) fn own_local() -> u64 {
    OWN[..Class::Host as usize].iter().map(|n| n.load(Ordering::Relaxed)).sum()
}

struct Counted(Class, u64);
impl Drop for Counted {
    fn drop(&mut self) {
        OWN[self.0 as usize].fetch_sub(self.1, Ordering::Relaxed);
    }
}
/// Counts `bytes` of `r` under `class` until `r` is destroyed. (If the
/// callback cannot be registered the guard drops at once: not counted.)
fn count(r: &ID3D12Resource, class: Class, bytes: u64) {
    OWN[class as usize].fetch_add(bytes, Ordering::Relaxed);
    let _ = keep_on_resource(r, Counted(class, bytes));
}

/// The cap of the running sidecar (0: none), for [`card_room_kept`].
static CAP: AtomicU64 = AtomicU64::new(0);

/// The bytes the sidecar may hold in all before the texture queue stops for
/// it: `VICTORY_CARD_ROOM_FOR_DXR_MB` (1,024; 0: nothing kept).
fn room_target() -> u64 {
    static TARGET: OnceLock<u64> = OnceLock::new();
    *TARGET.get_or_init(|| {
        std::env::var("VICTORY_CARD_ROOM_FOR_DXR_MB")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map_or(1024 * MIB, |mb| mb.min(16384) * MIB)
    })
}

/// What the texture queue's room test (`crate::resource::room`) counts as
/// used for native RT, with the queue's `line` for a `budget`: the part of
/// the line above the sidecar's process-wide limit ([`limit`] without a cap:
/// past it every new BLAS is refused, "LOCAL peak guard"), plus what of
/// [`room_target`] the sidecar does not hold yet (all its own card bytes,
/// not only slabs). 0 without a sidecar.
///
/// Measured on an RTX 4090 (city, standing, 24.36 GB budget): the queue
/// filled the card to its line exactly as without RT (9.9 to 21.9 GB in use
/// over six minutes), up to the sidecar's limit, and from then on tens of
/// thousands of BLAS builds were refused and frames traced the empty TLAS,
/// while the sidecar itself held 1.5 GB of slabs.
pub(crate) fn card_room_kept(budget: u64, line: u64) -> u64 {
    if CAP.load(Ordering::Relaxed) == 0 {
        return 0;
    }
    kept_for(line, limit(u64::MAX, budget), room_target(), own_local())
}
pub(super) fn kept_for(line: u64, limit: u64, target: u64, own: u64) -> u64 {
    if target == 0 {
        return 0;
    }
    line.saturating_sub(limit) + target.min(limit / 4).saturating_sub(own)
}

/// The budget less a tenth (at least 1 GiB), or `cap` if smaller. The
/// sidecar's guard ([`Budget::reserve`]) takes the first as the line for the
/// whole process's use of the card and `cap` (`VICTORY_DXR_VRAM_CAP_MB`)
/// as the line for the sidecar's own bytes ([`own_local`]).
pub(super) fn limit(cap: u64, budget: u64) -> u64 {
    cap.min(budget.saturating_sub((budget / 10).max(1024 * MIB)))
}

pub(super) fn groups(adapter: &IDXGIAdapter3) -> Checked<[u64; 4]> {
    let mut local = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
    let mut other = local;
    // SAFETY: both destinations match the queried DXGI segment on node 0.
    unsafe {
        adapter
            .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut local)
            .map_err(|_| "LOCAL budget unavailable")?;
        adapter
            .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut other)
            .map_err(|_| "NON_LOCAL budget unavailable")?;
    }
    Ok([
        local.Budget,
        local.CurrentUsage,
        other.Budget,
        other.CurrentUsage,
    ])
}

/// Keep Rust ownership alive exactly as long as the D3D resource itself, including
/// references held by a shader-visible descriptor after the map changes generation.
pub(super) fn keep_on_resource<T: Send + 'static>(r: &ID3D12Resource, value: T) -> Checked<()> {
    unsafe extern "system" fn release<T>(p: *mut c_void) {
        // SAFETY: one successful registration, invoked once on destruction.
        drop(unsafe { Box::from_raw(p.cast::<T>()) });
    }
    let notify = r
        .cast::<ID3DDestructionNotifier>()
        .map_err(|_| "resource lifetime notification unavailable")?;
    let p = Box::into_raw(Box::new(value));
    // SAFETY: transferred on success; reclaimed here on failure.
    if unsafe { notify.RegisterDestructionCallback(Some(release::<T>), p.cast()) }.is_err() {
        drop(unsafe { Box::from_raw(p) });
        return Err("resource lifetime notification failed");
    }
    Ok(())
}

/// Common to the submit thread and a thin worker materializing a new GPU
/// input shadow. The lock covers admission through MakeResident/creation.
pub(crate) struct Budget {
    adapter: IDXGIAdapter3,
    cap: u64,
    ledger: Mutex<Ledger>,
}
struct Ledger {
    last: u64,
    peak: u64,
    unreflected: VecDeque<(Weak<()>, u64)>,
}
impl Ledger {
    fn observed(&mut self, used: u64) -> u64 {
        let mut increase = used.saturating_sub(self.last);
        self.last = used;
        self.peak = self.peak.max(used);
        self.unreflected.retain_mut(|(live, bytes)| {
            if live.strong_count() == 0 {
                return false;
            }
            let reflected = increase.min(*bytes);
            *bytes -= reflected;
            increase -= reflected;
            *bytes != 0
        });
        self.unreflected.iter().map(|(_, n)| n).sum()
    }
}

pub(crate) struct Reservation<'a> {
    budget: &'a Budget,
    ledger: MutexGuard<'a, Ledger>,
    charge: u64,
}
impl Budget {
    pub(super) fn new(adapter: IDXGIAdapter3, cap: u64, used: u64) -> Arc<Self> {
        Arc::new(Self {
            adapter,
            cap,
            ledger: Mutex::new(Ledger {
                last: used,
                peak: used,
                unreflected: VecDeque::new(),
            }),
        })
    }
    /// Admits `charge` new bytes on the card while the whole process stays
    /// under the budget less a tenth (at least 1 GiB): "LOCAL peak guard".
    /// (The title-buffer host copies DXR reads, `shadow::dxr_input`.)
    pub(crate) fn reserve(&self, charge: u64) -> Checked<Reservation<'_>> {
        self.admit(charge, false)
    }
    /// As [`Self::reserve`], and the sidecar's own card bytes ([`own_local`])
    /// stay under `VICTORY_DXR_VRAM_CAP_MB`: "sidecar VRAM cap".
    ///
    /// (The cap used to bound the whole process: on a 24 GB card the title
    /// and its texture queue pass 12.8 GB on their own, and from then on
    /// every BLAS was refused although the card had room.)
    pub(super) fn reserve_own(&self, charge: u64) -> Checked<Reservation<'_>> {
        self.admit(charge, true)
    }
    fn admit(&self, charge: u64, own: bool) -> Checked<Reservation<'_>> {
        let mut l = self.ledger.lock().unwrap_or_else(|e| e.into_inner());
        let [budget, used, ..] = groups(&self.adapter)?;
        let pending = l.observed(used);
        if used.saturating_add(pending).saturating_add(charge) > limit(u64::MAX, budget) {
            return Err("LOCAL peak guard");
        }
        if own && own_local().saturating_add(charge) > self.cap {
            return Err("sidecar VRAM cap");
        }
        Ok(Reservation {
            budget: self,
            ledger: l,
            charge,
        })
    }
    pub(super) fn usage(&self) -> Checked<([u64; 4], u64)> {
        let mut ledger = self.ledger.lock().unwrap_or_else(|e| e.into_inner());
        let now = groups(&self.adapter)?;
        ledger.observed(now[1]);
        Ok((now, ledger.peak))
    }
}
impl Reservation<'_> {
    pub(crate) fn finish_shadow(self, r: &ID3D12Resource) -> Checked<()> {
        let mut props = D3D12_HEAP_PROPERTIES::default();
        // A two-sided shadow can put its GPU side in system memory. Account it
        // by its actual heap properties rather than the shadow's logical kind.
        unsafe { r.GetHeapProperties(Some(&mut props), None) }
            .map_err(|_| "shadow memory segment unknown")?;
        self.finish(
            r,
            props.Type == D3D12_HEAP_TYPE_DEFAULT
                || props.MemoryPoolPreference == D3D12_MEMORY_POOL_L1,
        )
    }
    pub(super) fn finish(mut self, r: &ID3D12Resource, local: bool) -> Checked<()> {
        if !local || self.charge == 0 {
            return Ok(());
        }
        let token = Arc::new(());
        self.ledger
            .unreflected
            .push_back((Arc::downgrade(&token), self.charge));
        if let Ok([_, now, ..]) = groups(&self.budget.adapter) {
            self.ledger.observed(now);
        }
        if Arc::weak_count(&token) != 0 {
            keep_on_resource(r, token)?;
        }
        Ok(())
    }
}
pub(super) struct Memory {
    pub dev: ID3D12Device5,
    pub cap: u64,
    pub start: [u64; 4],
    pub budget: Arc<Budget>,
    slabs: Vec<Weak<Slab>>,
}
impl Memory {
    pub fn new(dev: ID3D12Device5, adapter: IDXGIAdapter3) -> Checked<Self> {
        let cap = match std::env::var_os("VICTORY_DXR_VRAM_CAP_MB") {
            None => 12_800 * MIB,
            Some(v) => v
                .to_str()
                .and_then(|s| s.parse::<u64>().ok())
                .and_then(|mb| mb.checked_mul(MIB))
                .ok_or("invalid VICTORY_DXR_VRAM_CAP_MB")?,
        };
        let start = groups(&adapter)?;
        CAP.store(cap.max(1), Ordering::Relaxed);
        Ok(Self {
            dev,
            budget: Budget::new(adapter, cap, start[1]),
            cap,
            start,
            slabs: vec![],
        })
    }

    pub fn buffer(
        &mut self,
        bytes: u64,
        heap: D3D12_HEAP_TYPE,
        state: D3D12_RESOURCE_STATES,
        flags: D3D12_RESOURCE_FLAGS,
        class: Class,
    ) -> Checked<ID3D12Resource> {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: flags,
            ..Default::default()
        };
        // Charge the allocation's aligned physical size, including a new 64 MiB slab,
        // not its logical slice. UMA shares its local pool with CPU-visible heaps.
        let size = unsafe { self.dev.GetResourceAllocationInfo(0, &[desc]) }.SizeInBytes;
        if bytes == 0 || size == u64::MAX {
            return Err("invalid allocation size");
        }
        let cpu_nonlocal = heap != D3D12_HEAP_TYPE_DEFAULT
            && unsafe { self.dev.GetCustomHeapProperties(0, D3D12_HEAP_TYPE_DEFAULT) }
                .MemoryPoolPreference
                == D3D12_MEMORY_POOL_L1;
        let charge = if cpu_nonlocal { 0 } else { size };
        // (Upload/readback heaps are not the sidecar's card bytes: no cap.)
        let reservation = if heap == D3D12_HEAP_TYPE_DEFAULT {
            self.budget.reserve_own(charge)?
        } else {
            self.budget.reserve(charge)?
        };
        let mut r = None;
        let props = D3D12_HEAP_PROPERTIES {
            Type: heap,
            CreationNodeMask: 1,
            VisibleNodeMask: 1,
            ..Default::default()
        };
        // SAFETY: committed, resident buffer in its required initial state.
        unsafe {
            self.dev.CreateCommittedResource(
                &props,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                state,
                None,
                &mut r,
            )
        }
        .map_err(|_| "CreateCommittedResource")?;
        let r: ID3D12Resource = r.ok_or("null resource")?;
        reservation.finish(&r, true)?;
        count(&r, if heap == D3D12_HEAP_TYPE_DEFAULT { class } else { Class::Host }, size);
        Ok(r)
    }

    pub fn as_storage(&mut self, bytes: u64, tlas: bool) -> Checked<Storage> {
        let size = bytes
            .checked_next_multiple_of(256)
            .filter(|&n| n != 0)
            .ok_or("invalid AS size")?;
        if tlas {
            // A cached SRV owns a COM resource. Give each TLAS its own resource so an
            // old descriptor can never observe a recycled slice. It also owns its BLAS pins.
            let buf = self.buffer(
                size,
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                Class::Tlas,
            )?;
            return Ok(Storage {
                gpu: unsafe { buf.GetGPUVirtualAddress() },
                buffer: buf,
                bytes: size,
                _slice: None,
            });
        }
        self.slabs.retain(|s| s.strong_count() != 0);
        for s in &self.slabs {
            if let Some(slab) = s.upgrade()
                && let Some(storage) = slab.take(size)
            {
                return Ok(storage);
            }
        }
        let bytes = size.max(SLAB);
        let buf = self.buffer(
            bytes,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            Class::Slab,
        )?;
        let slab = Arc::new(Slab {
            buffer: buf,
            bytes,
            free: Mutex::new(vec![(0, bytes)]),
        });
        SLAB_BYTES.fetch_add(bytes, Ordering::Relaxed);
        self.slabs.push(Arc::downgrade(&slab));
        slab.take(size).ok_or("empty AS slab")
    }
}

struct Slab {
    buffer: ID3D12Resource,
    bytes: u64,
    free: Mutex<Vec<(u64, u64)>>,
}
impl Drop for Slab {
    fn drop(&mut self) {
        SLAB_BYTES.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}
impl Slab {
    fn take(self: &Arc<Self>, size: u64) -> Option<Storage> {
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        let i = free.iter().position(|&(_, n)| n >= size)?;
        let (offset, n) = free[i];
        if n == size {
            free.remove(i);
        } else {
            free[i] = (offset + size, n - size);
        }
        SLAB_USED.fetch_add(size, Ordering::Relaxed);
        Some(Storage {
            gpu: unsafe { self.buffer.GetGPUVirtualAddress() } + offset,
            buffer: self.buffer.clone(),
            bytes: size,
            _slice: Some(Slice {
                slab: self.clone(),
                offset,
                size,
            }),
        })
    }
}
struct Slice {
    slab: Arc<Slab>,
    offset: u64,
    size: u64,
}
impl Drop for Slice {
    fn drop(&mut self) {
        SLAB_USED.fetch_sub(self.size, Ordering::Relaxed);
        let mut f = self.slab.free.lock().unwrap_or_else(|e| e.into_inner());
        let mut i = f.partition_point(|&(a, _)| a < self.offset);
        f.insert(i, (self.offset, self.size));
        if i > 0 && f[i - 1].0 + f[i - 1].1 == f[i].0 {
            let (_, n) = f.remove(i);
            i -= 1;
            f[i].1 += n;
        }
        if i + 1 < f.len() && f[i].0 + f[i].1 == f[i + 1].0 {
            let (_, n) = f.remove(i + 1);
            f[i].1 += n;
        }
    }
}

pub(super) struct Storage {
    pub gpu: u64,
    pub buffer: ID3D12Resource,
    pub bytes: u64,
    _slice: Option<Slice>,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dxr_peak_guard_counts_only_unobserved_live_allocations() {
        let a = Arc::new(());
        let b = Arc::new(());
        let mut l = Ledger {
            last: 1024,
            peak: 1024,
            unreflected: VecDeque::from([(Arc::downgrade(&a), 512), (Arc::downgrade(&b), 256)]),
        };
        assert_eq!(l.observed(1280), 512);
        assert_eq!(l.observed(1536), 256);
        assert_eq!(l.observed(1536), 256);
        drop(b);
        assert_eq!(l.observed(1400), 0);
        assert_eq!(l.peak, 1536);
    }

    #[test]
    fn dxr_texture_room_leaves_the_sidecar_its_share() {
        const GIB: u64 = 1 << 30;
        // An RTX 4090: budget 24.36 GB; a texture line of 95 %, sidecar limit 90 %.
        let budget = 24_359_215_104;
        let line = budget - budget / 20;
        let l = limit(u64::MAX, budget);
        assert_eq!(l, budget - budget / 10);
        // Nothing held yet: the gap between the lines plus the whole target.
        assert_eq!(kept_for(line, l, 2 * GIB, 0), line - l + 2 * GIB);
        // What the sidecar holds comes off the target, not off the gap.
        assert_eq!(kept_for(line, l, 2 * GIB, GIB / 2), line - l + 3 * GIB / 2);
        assert_eq!(kept_for(line, l, 2 * GIB, 5 * GIB), line - l);
        // 0: as before.
        assert_eq!(kept_for(line, l, 0, 0), 0);
        // A small card: never more than a quarter of the limit for the target.
        assert_eq!(kept_for(line / 4, l / 4, 8 * GIB, 0), line / 4 - l / 4 + l / 16);
    }
}
