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
    /// The decode/clamp passes' index output.
    Expand,
    /// Patched instance descriptors.
    Instances,
    /// The BLAS address table the patcher reads.
    Table,
    /// Postbuild/report buffers.
    Report,
    /// `VICTORY_NATIVE_RT_NORMALS=1`: the pool of hit normals and instance
    /// tables ([`super::normals`]).
    Normals,
    /// Upload and readback heaps (the PC's memory on a discrete card).
    Host,
}
const CLASSES: usize = 9;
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
/// it, for a card's `budget`: `VICTORY_CARD_ROOM_FOR_DXR_MB` if given (0:
/// nothing kept, as before), else [`default_room`].
fn room_target(budget: u64) -> u64 {
    static TARGET: OnceLock<Option<u64>> = OnceLock::new();
    TARGET
        .get_or_init(|| {
            std::env::var("VICTORY_CARD_ROOM_FOR_DXR_MB")
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
                .map(|mb| mb.min(16384) * MIB)
        })
        .unwrap_or_else(|| default_room(budget))
}

/// The room kept for the sidecar unless `VICTORY_CARD_ROOM_FOR_DXR_MB` says
/// otherwise: an eighth of the budget, at least 1,024 MB and at most 2,048 MB.
/// The sidecar held 0.6-0.7 GB in the house and 1.0-1.5 GB in the city
/// (r455, r459, r470); a fixed 2 GB with the gap to its old line of 90 % kept
/// 2.1-2.5 GB from the textures of a 15,000 MB budget, which then waited for
/// room (r470). Within this room the sidecar is admitted even when the
/// process is past its line ([`Budget::reserve`]).
pub(super) fn default_room(budget: u64) -> u64 {
    (2048 * MIB).min((budget / 8).max(1024 * MIB))
}

/// The sidecar's cap on its own bytes unless `VICTORY_DXR_VRAM_CAP_MB` says
/// otherwise: a quarter of the budget (24 GB card: about 5.8 GB, 16 GB: 3.7,
/// 8 GB: 1.7; the most measured is 1.5 GB, the city).
pub(super) fn default_cap(budget: u64) -> u64 {
    budget / 4
}

/// What the texture queue's room test (`crate::resource::room`) counts as
/// used for native RT, with the queue's `line` for a `budget`: the part of
/// the line above the sidecar's process-wide limit ([`limit`] without a cap:
/// past it every new BLAS is refused, "LOCAL peak guard"), plus what of
/// [`room_target`] the sidecar does not hold yet. 0 without a sidecar.
///
/// Run r162 (city, standing, 24.36 GB budget): the queue filled the card to
/// its line of 95 % exactly as without RT (r163: 9.9 to 21.9 GB in use over
/// six minutes), past the sidecar's limit of 90 %, and from 09:21 on 23 k
/// BLAS builds were refused and 59 k frames traced the empty TLAS. The
/// sidecar itself held 1.5 GB of slabs.
pub(crate) fn card_room_kept(budget: u64, line: u64) -> u64 {
    if CAP.load(Ordering::Relaxed) == 0 {
        return 0;
    }
    kept_for(line, limit(u64::MAX, budget), room_target(budget), own_local())
}
/// Whether the process's use of the card after an allocation (`after`)
/// passes the sidecar's guard at `limit`: under it, or with the sidecar's
/// own bytes after it (`own_after`) still within the `room` the texture
/// queue keeps for it ([`card_room_kept`]). On a card whose budget the
/// process passes anyway (r471: 8 GB played, 6.9 GB in use against a line
/// of 6.0) every build was refused before: 337 k failed, 127 k frames traced
/// the empty TLAS, and the picture was the sky's light through every wall.
pub(super) fn peak_admits(after: u64, limit: u64, own_after: u64, room: u64) -> bool {
    after <= limit || own_after <= room
}
pub(super) fn kept_for(line: u64, limit: u64, target: u64, own: u64) -> u64 {
    if target == 0 {
        return 0;
    }
    line.saturating_sub(limit) + target.min(limit / 4).saturating_sub(own)
}

/// The texture queue's own line for `budget` (as `crate::resource::room_line`
/// unless `VICTORY_TEXTURE_ROOM_PERCENT` moves that: the budget less 768 MiB
/// or a twentieth, whichever is more, never under 90 %), or `cap` if
/// smaller. The sidecar's guard ([`Budget::reserve`]) takes the first as the
/// line for the whole process's use of the card and `cap`
/// (`VICTORY_DXR_VRAM_CAP_MB`) as the line for the sidecar's own bytes
/// ([`own_local`]). (It was the budget less a tenth, at least 1 GiB, and the
/// texture queue kept the 0.7-1.2 GB between the two lines free as well:
/// r470.)
pub(super) fn limit(cap: u64, budget: u64) -> u64 {
    let line = budget
        .saturating_sub((768 * MIB).max(budget / 20))
        .max(budget / 100 * 90);
    cap.min(line)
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
    // The budget as the rest of the layer takes it: no more than
    // `VICTORY_VRAM_BUDGET_MB` (`crate::host::vram_budget_cap`), so a run
    // that plays a smaller card plays it for the sidecar too.
    let budget = crate::host::vram_budget_cap().map_or(local.Budget, |cap| local.Budget.min(cap));
    Ok([
        budget,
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
    pub(crate) fn reserve(&self, charge: u64) -> Checked<Reservation<'_>> {
        let mut l = self.ledger.lock().unwrap_or_else(|e| e.into_inner());
        let [budget, used, ..] = groups(&self.adapter)?;
        let pending = l.observed(used);
        if !peak_admits(
            used.saturating_add(pending).saturating_add(charge),
            limit(u64::MAX, budget),
            own_local().saturating_add(charge),
            room_target(budget),
        ) {
            return Err("LOCAL peak guard");
        }
        if own_local().saturating_add(charge) > self.cap {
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
    #[allow(dead_code)] // (VIctory-RTX's shadow admission; not ported)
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
        let start = groups(&adapter)?;
        // `VICTORY_DXR_VRAM_CAP_MB`: the cap in MB; not given, a quarter of
        // the budget at the start ([`default_cap`]; it was 12,800 MB, and the
        // launcher's `-RayTracing` set 22,000).
        let cap = match std::env::var_os("VICTORY_DXR_VRAM_CAP_MB") {
            None => default_cap(start[0]),
            Some(v) => v
                .to_str()
                .and_then(|s| s.parse::<u64>().ok())
                .and_then(|mb| mb.checked_mul(MIB))
                .ok_or("invalid VICTORY_DXR_VRAM_CAP_MB")?,
        };
        CAP.store(cap.max(1), Ordering::Relaxed);
        tracing::info!(
            budget_mb = start[0] >> 20,
            in_use_mb = start[1] >> 20,
            cap_mb = cap >> 20,
            limit_mb = limit(u64::MAX, start[0]) >> 20,
            room_kept_for_rt_mb = room_target(start[0]) >> 20,
            "native RT memory: the card's budget (VICTORY_VRAM_BUDGET_MB caps it), the sidecar's cap on its own bytes (VICTORY_DXR_VRAM_CAP_MB; a quarter of the budget), the line for the whole process (the texture queue's), the room the texture queue keeps for the sidecar (VICTORY_CARD_ROOM_FOR_DXR_MB; an eighth of the budget, at most 2,048)"
        );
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
        let reservation = self.budget.reserve(charge)?;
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
        // r162's card: budget 24.36 GB, texture line 95 %; the sidecar's
        // limit was 90 %, it is the texture line now.
        let budget = 24_359_215_104;
        let line = budget - budget / 20;
        assert_eq!(limit(u64::MAX, budget), line);
        let l = budget - budget / 10;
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

    /// The defaults follow the budget: a 24 GB card keeps the room it had,
    /// a 16 GB and an 8 GB card keep less for the sidecar (r470, r471).
    #[test]
    fn dxr_defaults_follow_the_budget() {
        let mb = |n: u64| n * MIB;
        // 24 GB (budget 23,370 MB): the room as before, the cap well above
        // the 1.5 GB the city needed.
        assert_eq!(default_room(mb(23_370)), mb(2048));
        assert_eq!(default_cap(mb(23_370)) >> 20, 5842);
        // 16 GB (15,000 MB) and 8 GB (7,000 MB).
        assert_eq!(default_room(mb(15_000)), mb(1875));
        assert_eq!(default_cap(mb(15_000)), mb(3750));
        assert_eq!(default_room(mb(7_000)), mb(1024));
        assert_eq!(default_cap(mb(7_000)), mb(1750));
        // The line for the whole process is the texture queue's: nothing
        // between two lines is kept from the textures.
        let budget = mb(15_000);
        let line = limit(u64::MAX, budget);
        assert_eq!(line, mb(15_000 - 768));
        assert_eq!(kept_for(line, line, default_room(budget), mb(638)), mb(1875 - 638));
        // Past the line, the sidecar still gets the room kept for it, and no
        // more (r471: 6.9 GB in use against 6.3).
        let room = default_room(mb(7_000));
        assert!(peak_admits(mb(6_000), mb(6_300), mb(3_000), room));
        assert!(peak_admits(mb(6_900), mb(6_300), mb(450), room));
        assert!(!peak_admits(mb(6_900), mb(6_300), mb(1_100), room));
        assert!(!peak_admits(mb(6_900), mb(6_300), 1, 0));
    }
}
