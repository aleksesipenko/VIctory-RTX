//! Opt-in, submission-ordered host DXR 1.1 sidecar. The console builder still
//! supplies all title-visible results. No shader translation depends on this module.
//! ABI and instance patching adapted from maren-halv/VIctory-DXR @ e1740b3, GPL-3.0.
//!
//! Ported into this tree from aleksesipenko/VIctory-RTX (GPL-3.0): 32a6462
//! (sidecar), 41d8a1e, 3e75555, 123009c, 43e5a29 (in-place TLAS, `PinSlot`,
//! pooled instance/table buffers, `ScratchBatcher`, typeless index
//! canonicalization) and bbc3f6c (compressed typeless BLAS indices fail
//! closed). Off unless `VICTORY_NATIVE_RT=1`. Not ported: that fork's
//! admission of new title-buffer host copies against [`Budget`]
//! (`shadow::dxr_input`) and its upload/residency budgets around its
//! `slab_headroom` (here the texture queue keeps room instead:
//! [`card_room_kept`]); the reusable-list
//! replay of a batch (a list here runs empty when submitted again unreset).
mod abi;
mod capture;
mod commands;
mod dump;
mod geometry;
mod memory;
mod normals;
// (VIctory-RTX also writes these packets from a frame recording, under
// `diagnostics`; that recorder hook is not ported: tests only)
#[cfg(test)]
mod packet;
#[cfg(test)]
mod tests;

pub use abi::{GuestBatchedDesc2, GuestBuildAsDesc};
pub use capture::{Captured, capture_build, capture_rehydrate};
pub(crate) use geometry::Work;
#[allow(unused_imports)] // (`Budget`: VIctory-RTX's shadow admission, not ported)
pub(crate) use memory::{Budget, card_room_kept};
pub(crate) use normals::{NONE as NO_HIT_TABLE, requested as normals_requested, table_of as hit_table_of};

use capture::{Checked, Op};
use commands::{Commands, Expander, PATCH_REPORT, Patcher, Table, barrier};
use geometry::Native;
use memory::{Class, Memory, Storage};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::{Direct3D12::*, Dxgi::IDXGIAdapter3};
use windows::core::Interface;

pub fn requested() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_NATIVE_RT").is_some_and(|v| v == "1"))
}

fn strict_tlas() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DXR_STRICT_TLAS").is_some_and(|v| v == "1"))
}

const AS_ALIGN: u64 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT as u64;
const MIN_SCRATCH_BYTES: u64 = 16 << 20;
const MIN_TLAS_RESERVE_BYTES: u64 = 4 << 20;
const MIN_INST_POOL_BYTES: u64 = 64 * 1024;
const MAX_POOLED_INST_BYTES: u64 = 4 << 20;
const MAX_FREE_INST: usize = 8;
const MAX_FREE_TABLES: usize = 4;
/// Idle expansion output buffers kept: at most this many, of at most this
/// many bytes in all (one batch's buffer is a power of two of its triangles).
const MAX_FREE_EXPAND: usize = 4;
const MAX_FREE_EXPAND_BYTES: u64 = 256 << 20;

/// Gives `item` back to `pool` within [`MAX_FREE_EXPAND`] and
/// [`MAX_FREE_EXPAND_BYTES`]: past the bytes the largest go, past the count
/// the smallest.
fn pool_bounded<T>(pool: &mut Vec<T>, item: T, width: impl Fn(&T) -> u64) {
    pool.push(item);
    loop {
        let total: u64 = pool.iter().map(&width).sum();
        let pick = if total > MAX_FREE_EXPAND_BYTES {
            pool.iter().enumerate().max_by_key(|(_, b)| width(b))
        } else if pool.len() > MAX_FREE_EXPAND {
            pool.iter().enumerate().min_by_key(|(_, b)| width(b))
        } else {
            break;
        };
        let i = pick.map(|(i, _)| i).unwrap();
        pool.swap_remove(i);
    }
}
fn pool_expand(pool: &mut Vec<ID3D12Resource>, buf: ID3D12Resource) {
    pool_bounded(pool, buf, |b| unsafe { b.GetDesc() }.Width);
}
const DEFAULT_REFIT_PERIOD: u32 = 64;

fn refit_dynamic_blas() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_NATIVE_RT_REFIT").is_some_and(|v| v == "1"))
}

fn parse_refit_period(raw: Option<&str>) -> u32 {
    raw.and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(DEFAULT_REFIT_PERIOD)
}

fn refit_period() -> u32 {
    static PERIOD: OnceLock<u32> = OnceLock::new();
    *PERIOD.get_or_init(|| {
        parse_refit_period(std::env::var("VICTORY_NATIVE_RT_REFIT_PERIOD").ok().as_deref())
    })
}

/// Bump-allocates 256B-aligned scratch slices across consecutive independent BLAS
/// builds within one submission so they run without per-BLAS `UAV` barriers,
/// flushing only on destination/source VA hazards, scratch exhaustion, or before
/// a dependent op (`CopyAs`, `BuildTlas`, or end of command list).
#[derive(Default)]
struct ScratchBatcher {
    buf_id: usize,
    cursor: u64,
    written_dests: Vec<u64>,
}

impl ScratchBatcher {
    fn has_pending(&self) -> bool {
        !self.written_dests.is_empty()
    }

    fn reset(&mut self) {
        self.cursor = 0;
        self.written_dests.clear();
    }

    /// Reserves a 256B-aligned scratch slice of `need` bytes within scratch buffer
    /// `buf_id` (`capacity >= aligned(need)`). Returns `(emit_uav_barrier_first, byte_offset)`.
    fn alloc(
        &mut self,
        buf_id: usize,
        capacity: u64,
        need: u64,
        dest_va: u64,
        src_va: u64,
    ) -> (bool, u64) {
        let aligned = need.max(AS_ALIGN).next_multiple_of(AS_ALIGN);
        if buf_id != self.buf_id {
            self.buf_id = buf_id;
            self.cursor = 0;
        }
        let dest_conflict = self.written_dests.contains(&dest_va);
        let src_conflict = src_va != 0 && self.written_dests.contains(&src_va);
        let fits = self
            .cursor
            .checked_add(aligned)
            .is_some_and(|end| end <= capacity);
        let need_barrier = self.has_pending() && (dest_conflict || src_conflict || !fits);
        if need_barrier {
            self.reset();
        }
        let offset = self.cursor;
        self.cursor = offset.saturating_add(aligned);
        self.written_dests.push(dest_va);
        (need_barrier, offset)
    }

    fn flush(&mut self, list: &ID3D12GraphicsCommandList4) {
        if self.has_pending() {
            barrier(list);
            self.reset();
        }
    }
}

/// The submitting thread's time in the sidecar since the last totals line, in
/// microseconds: [`Sidecar::collect`], pointing the title's slots at the newest
/// top levels (`descriptor::refresh_native_slots`), [`Sidecar::execute`] (recording
/// and sending the builds), the waits for the card in
/// [`Sidecar::finish_slot_readers`]; then how many of those waits and executes.
pub(crate) static SEND_US: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
pub(crate) const SEND_COLLECT: usize = 0;
pub(crate) const SEND_REFRESH: usize = 1;
pub(crate) const SEND_EXECUTE: usize = 2;
pub(crate) const SEND_FENCE: usize = 3;
pub(crate) const SEND_FENCES: usize = 4;
pub(crate) const SEND_EXECUTES: usize = 5;

/// Adds the microseconds since `since` to [`SEND_US`]`[i]`.
pub(crate) fn send_took(i: usize, since: std::time::Instant) {
    SEND_US[i].fetch_add(since.elapsed().as_micros() as u64, Relaxed);
}

static UNRECORDED: AtomicU64 = AtomicU64::new(0);
static EMPTY_TLAS_FALLBACKS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn unrecorded(count: u64, reason: &str) {
    UNRECORDED.fetch_add(count, Relaxed);
    tracing::warn!(target:"victory_gpu::host", count,reason,"native RT capture failed");
}

pub(crate) fn note_empty_tlas_fallback(key: u64) {
    let n = EMPTY_TLAS_FALLBACKS.fetch_add(1, Relaxed) + 1;
    if n <= 8 || n.is_power_of_two() {
        tracing::warn!(
            target: "victory_gpu::host",
            key = format_args!("{key:#x}"),
            fallbacks = n,
            "native TLAS missing for non-zero guest VA; bound empty TLAS"
        );
    }
}

pub(crate) fn prepare(batch: Captured, list: &crate::host::HostList) -> Arc<[Work]> {
    batch
        .0
        .into_iter()
        .map(|op| Work::prepare(op, list))
        .collect()
}

type PinSlot = Arc<Mutex<Vec<(u64, Arc<Entry>)>>>;

/// Merges all candidate BLAS entries from `table` into `slot` (deduplicated by `Arc::ptr_eq`)
/// without dropping existing pins. Used on in-place TLAS failure paths so any GPU draw queued
/// after the failed build still keeps every potential BLAS slab slice alive until the TLAS
/// resource's `ID3DDestructionNotifier` fires (strictly after `finish_slot_readers()`).
fn retain_table_pins(slot: &PinSlot, table: &Table) {
    let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
    for &(_, key, ref entry) in &table.slots {
        if !guard.iter().any(|(_, existing)| Arc::ptr_eq(existing, entry)) {
            guard.push((key, entry.clone()));
        }
    }
}

/// Preserves candidate BLAS pins for every unprocessed in-place TLAS observation in a
/// popped flight before returning an early error from `collect()`.
fn retain_in_place_pins<'a>(observations: impl IntoIterator<Item = &'a Observation>) {
    for obs in observations {
        if obs.in_place
            && let (Some(slot), Some(table)) = (&obs.entry.pins, &obs.table)
        {
            retain_table_pins(slot, table);
        }
    }
}

struct Entry {
    storage: Storage,
    top: bool,
    serial: u64,
    /// Monotonic generation stamped on creation and incremented on every in-place
    /// TLAS write so an earlier failed observation never evicts a later queued rebuild.
    write_serial: AtomicU64,
    flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS,
    shape: Option<Vec<geometry::UpdateGeometry>>,
    update_scratch: u64,
    full_size: u64,
    consecutive_refits: u32,
    /// A compacted copy (for the totals' census).
    compacted: bool,
    compact_size: AtomicU64,
    ready: AtomicBool,
    deps: Mutex<Option<Vec<(u64, u64)>>>,
    /// Single-registration pin slot attached once to a TLAS `storage.buffer` via
    /// `keep_on_resource`, storing `(guest_blas_va, Arc<Entry>)` pairs. Swapped
    /// in-place in `collect()` after the rebuilding flight's fence completes so old
    /// BLASes remain alive for all prior GPU readers and release once unreachable.
    pins: Option<PinSlot>,
    /// `VICTORY_NATIVE_RT_NORMALS=1`: a BLAS's slice of the pool (its
    /// triangles' normals; a compacted copy shares its source's), a TLAS's
    /// instance table (also held by its buffer). `None`: there is none.
    normals: Option<Arc<normals::PoolSlice>>,
    /// A BLAS none of whose geometries was decoded from the console's
    /// compressed streams (`VICTORY_NATIVE_RT_FACE=decode+plain` turns the
    /// winding of its instances over; marked in bit 0 of the address table's
    /// BLAS address for `patch.hlsl`).
    plain: bool,
}
struct Observation {
    key: u64,
    entry: Arc<Entry>,
    offset: u64,
    table: Option<Arc<Table>>,
    kind: Kind,
    compacted_from: Option<u64>,
    in_place: bool,
    write_serial: u64,
}
#[derive(Clone, Copy)]
enum Kind {
    Dynamic,
    Static,
    Refit,
    Top,
    Copy,
    AutoCompact,
    Empty,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Origin {
    Guest,
    Empty,
    Maintenance,
}
#[derive(Default)]
struct Stats {
    input: u64,
    built: u64,
    skipped: u64,
    failed: u64,
    dynamic: u64,
    static_blas: u64,
    refits: u64,
    tlas: u64,
    tlas_reused: u64,
    blas_batched: u64,
    compacted: u64,
    missing_blas: u64,
    auto_compacted: u64,
    auto_refused: u64,
    stale: u64,
    gpu_ticks: u64,
    /// `VICTORY_NATIVE_RT_TYPELESS_AS_UINT=1`: BLASes and triangles that went
    /// through the clamp pass, and triangles it made degenerate (an index
    /// `>=` the vertex count).
    clamped_blas: u64,
    clamped_tris: u64,
    clamped_degenerate: u64,
    /// `VICTORY_NATIVE_RT_DECODE`: BLASes and triangles decoded from the
    /// compressed stream, and triangles that failed a check (made degenerate).
    decoded_blas: u64,
    decoded_tris: u64,
    decode_rejected: u64,
    reasons: BTreeMap<&'static str, u64>,
    /// Builds by class (static, dynamic, top) and the title's low flag bits.
    build_flags: BTreeMap<(&'static str, u32), u64>,
    /// Geometries of the BLASes built, by their flags (opaque, no duplicate any-hit).
    geometry_flags: BTreeMap<i32, u64>,
    /// BLAS builds by class, whether a geometry was decoded from a compressed
    /// stream, and the first geometry's index format as the title gave it.
    build_paths: BTreeMap<(&'static str, bool, i32), u64>,
    /// Instances of the top levels built (all of them; the most in one since the
    /// last log line).
    tlas_instances: u64,
    tlas_instances_most: u32,
}
impl Stats {
    fn reject(&mut self, n: u64, why: &'static str, skip: bool) {
        if skip {
            self.skipped += n
        } else {
            self.failed += n
        }
        *self.reasons.entry(why).or_default() += n;
    }
    fn built(&mut self, k: Kind) {
        match k {
            Kind::Empty => return,
            Kind::AutoCompact => {
                self.auto_compacted += 1;
                return;
            }
            Kind::Copy => self.compacted += 1,
            Kind::Top => self.tlas += 1,
            Kind::Dynamic => self.dynamic += 1,
            Kind::Refit => {
                self.refits += 1;
                self.dynamic += 1
            }
            Kind::Static => self.static_blas += 1,
        }
        self.built += 1;
    }
}

#[derive(Default, Debug)]
struct Census {
    blas_entries: u64,
    blas_live: u64,
    blas_retiring: u64,
    compacted: u64,
    slab_free: u64,
    expand_pooled: u64,
}

struct Flight {
    fence: u64,
    cmd: Commands,
    bytes: u64,
    observations: Vec<Observation>,
    // Inputs and destinations may be superseded several times before the signal.
    _work: Arc<[Work]>,
    resources: Vec<ID3D12Resource>,
    patched: Vec<ID3D12Resource>,
    table_uploads: Vec<ID3D12Resource>,
    sources: Vec<Arc<Entry>>,
    /// `VICTORY_NATIVE_RT_DUMP_INDICES`: streams and their readback buffers
    /// (index, vertex) with the bytes copied.
    dumps: Vec<(dump::Pending, [Option<(ID3D12Resource, u64)>; 2])>,
    /// The expansion passes' output buffer (back to the pool when done).
    expand: Option<ID3D12Resource>,
    /// The pool of hit normals, once this list writes to it (in
    /// UNORDERED_ACCESS from then to the list's end).
    normals: Option<Arc<normals::Pool>>,
}

struct Engine {
    mem: Memory,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    next: u64,
    generation: u64,
    frequency: u64,
    compactions: VecDeque<(u64, u64)>,
    entries: HashMap<u64, Arc<Entry>>,
    table: Option<Arc<Table>>,
    table_words: Vec<[u32; 4]>,
    free_table_bufs: Vec<ID3D12Resource>,
    free_table_uploads: Vec<ID3D12Resource>,
    free_inst: Vec<ID3D12Resource>,
    patch: Patcher,
    /// `VICTORY_NATIVE_RT_NORMALS=1`: the pool and its pass, and the patch
    /// pass that also writes a TLAS's instance table.
    normals: Option<(normals::Normals, Patcher)>,
    clamp: Option<Expander>,
    decode: Option<Expander>,
    /// Pooled buffers for the expansion passes' output, one per flight.
    free_expand: Vec<ID3D12Resource>,
    scratch: Option<(u64, ID3D12Resource)>,
    pending: VecDeque<Flight>,
    pool: Vec<Commands>,
    stats: Stats,
    private_start: u64,
    last_log: std::time::Instant,
}

/// All GPU mutation runs under Host::submit's queue lock. Guest compute and direct
/// both execute on Host.queue (DIRECT); the renderer's readback COPY queue never
/// accesses native AS allocations. The private fence follows every batch on DIRECT.
pub(crate) struct Sidecar {
    engine: Mutex<Engine>,
    #[allow(dead_code)] // (read by VIctory-RTX's shadow admission, not ported)
    pub(crate) budget: Arc<Budget>,
    /// `VICTORY_NATIVE_RT_NORMALS=1`: the pool of hit normals and instance
    /// tables (one buffer for the sidecar's life).
    normals: Option<Arc<normals::Pool>>,
}

impl Sidecar {
    pub(crate) fn new(
        dev: &ID3D12Device,
        queue: &ID3D12CommandQueue,
        adapter: Option<&IDXGIAdapter3>,
    ) -> Checked<Self> {
        #[cfg(feature = "diagnostics")]
        let _native_buffers = crate::replay::record::unrecorded();
        let dev: ID3D12Device5 = dev.cast().map_err(|_| "missing ID3D12Device5")?;
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
        unsafe {
            dev.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS5,
                (&raw mut o).cast(),
                size_of_val(&o) as u32,
            )
        }
        .map_err(|_| "DXR tier query")?;
        if o.RaytracingTier.0 < D3D12_RAYTRACING_TIER_1_1.0 {
            return Err("DXR tier 1.1 required");
        }
        let mut e = Engine {
            mem: Memory::new(
                dev.clone(),
                adapter.ok_or("DXGI adapter unavailable")?.clone(),
            )?,
            queue: queue.clone(),
            fence: unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.map_err(|_| "DXR fence")?,
            frequency: unsafe { queue.GetTimestampFrequency() }
                .map_err(|_| "DIRECT timestamp frequency")?,
            next: 1,
            generation: 0,
            compactions: VecDeque::new(),
            entries: HashMap::new(),
            table: None,
            table_words: Vec::new(),
            free_table_bufs: Vec::new(),
            free_table_uploads: Vec::new(),
            free_inst: Vec::new(),
            patch: Patcher::new(&dev)?,
            normals: None,
            clamp: if geometry::typeless_as_uint() {
                tracing::warn!(target:"victory_gpu::host", "native RT: typeless index streams taken as plain indices (VICTORY_NATIVE_RT_TYPELESS_AS_UINT, experiment)");
                Some(Expander::new(&dev, false)?)
            } else {
                None
            },
            decode: if geometry::decode_mode() != geometry::Decode::Off {
                tracing::info!(target:"victory_gpu::host", mode=?geometry::decode_mode(), "native RT: compressed geometry decoded (VICTORY_NATIVE_RT_DECODE)");
                Some(Expander::new(&dev, true)?)
            } else {
                None
            },
            free_expand: Vec::new(),
            scratch: None,
            pending: VecDeque::new(),
            pool: vec![],
            stats: Stats::default(),
            private_start: crate::host::private_bytes(),
            last_log: std::time::Instant::now(),
        };
        // Legal null descriptors and unavailable/stale generations use a permanent
        // built, zero-instance TLAS. Never publish an unbuilt reservation as a TLAS.
        let w = Work {
            op: Op::Build(capture::Build {
                desc: GuestBuildAsDesc {
                    dest_va: 0,
                    inputs: abi::GuestBuildAsInputs {
                        kind: 0,
                        flags: 0,
                        num_descs: 0,
                        descs_layout: 0,
                        ptr_or_va: 0,
                    },
                    source_va: 0,
                    scratch_va: 0,
                },
                inputs: Ok(capture::Inputs::Tlas {
                    count: 0,
                    address: 0,
                }),
                postbuild: vec![],
                stream: vec![],
                rehydrate: None,
            }),
            input: Ok(Native::Tlas(0, 0)),
            buffers: vec![],
            dumps: Default::default(),
        };
        e.submit(Arc::from([w]), Origin::Empty)?;
        e.wait(1)?;
        if !e.entries.get(&0).is_some_and(|e| e.ready.load(Relaxed)) {
            return Err("empty TLAS build failed");
        }
        tracing::info!(target:"victory_gpu::host", cap_mb=e.mem.cap>>20, "native RT sidecar ready on DIRECT");
        if normals::requested() {
            // (after the empty TLAS: without the pool everything is as before)
            match normals::Normals::new(&mut e.mem).and_then(|n| Ok((n, Patcher::make(&dev, true)?))) {
                Ok(n) => {
                    tracing::info!(target:"victory_gpu::host", pool_mb=unsafe { n.0.pool.buffer.GetDesc() }.Width>>20, "native RT hit normals on (VICTORY_NATIVE_RT_NORMALS)");
                    e.normals = Some(n);
                }
                Err(why) => tracing::warn!(target:"victory_gpu::host", why, "native RT hit normals unavailable"),
            }
        }
        let budget = e.mem.budget.clone();
        let normals = e.normals.as_ref().map(|n| n.0.pool.clone());
        Ok(Self {
            engine: Mutex::new(e),
            budget,
            normals,
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Engine> {
        self.engine.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn collect(&self) {
        let since = std::time::Instant::now();
        let mut e = self.lock();
        if let Err(why) = e.collect() {
            drop(e);
            crate::host::fail(format_args!("native RT completion: {why}"));
        }
        #[cfg(feature = "diagnostics")]
        let _native_buffers = crate::replay::record::unrecorded();
        if let Err(why) = e.maintain() {
            drop(e);
            crate::host::fail(format_args!("native RT compaction: {why}"));
        }
        if e.last_log.elapsed().as_secs() >= 2 {
            e.log();
            e.stats.tlas_instances_most = 0;
            e.last_log = std::time::Instant::now();
        }
        if let Some((n, _)) = &mut e.normals {
            n.log();
        }
        drop(e);
        send_took(SEND_COLLECT, since);
    }

    /// `VICTORY_NATIVE_RT_NORMALS=1`: the pool of hit normals and instance
    /// tables (`victory_shader::emit::SLOT_HIT_NORMALS`) and its address.
    pub(crate) fn hit_normals(&self) -> Option<(&ID3D12Resource, u64)> {
        self.normals.as_ref().map(|p| (&p.buffer, p.gpu))
    }
    pub(crate) fn execute(&self, work: Arc<[Work]>) {
        let since = std::time::Instant::now();
        SEND_US[SEND_EXECUTES].fetch_add(1, Relaxed);
        let mut e = self.lock();
        #[cfg(feature = "diagnostics")]
        let _native_buffers = crate::replay::record::unrecorded();
        if let Err(why) = e.submit(work, Origin::Guest) {
            drop(e);
            crate::host::fail(format_args!("native RT submission: {why}"));
        }
        drop(e);
        send_took(SEND_EXECUTE, since);
    }

    /// Read-only lookup for descriptor writers. Incomplete or stale TLASes are
    /// never exposed. Each returned resource owns all its exact BLAS dependencies.
    pub(crate) fn slot_target(&self, key: u64) -> (ID3D12Resource, bool) {
        let e = self.lock();
        let t = e.entries.get(&key).filter(|t| t.top);
        let pending = t.is_some_and(|t| !t.ready.load(Relaxed));
        let selected = t
            .filter(|t| t.ready.load(Relaxed))
            .unwrap_or(&e.entries[&0]);
        (selected.storage.buffer.clone(), pending)
    }

    /// Before changing a shader-visible slot, finish *all* its previous readers,
    /// including guest work sent after the most recent sidecar command list.
    pub(crate) fn finish_slot_readers(&self) {
        let since = std::time::Instant::now();
        SEND_US[SEND_FENCES].fetch_add(1, Relaxed);
        let mut e = self.lock();
        let n = e.next;
        e.next += 1;
        if unsafe { e.queue.Signal(&e.fence, n) }.is_err() || e.wait(n).is_err() {
            drop(e);
            crate::host::fail(format_args!("native RT descriptor reader fence failed"));
        }
        drop(e);
        send_took(SEND_FENCE, since);
    }

    pub(crate) fn srv(&self, key: u64) -> Option<ID3D12Resource> {
        let e = self.lock();
        let t = e.entries.get(&key)?;
        (t.top && t.ready.load(Relaxed)).then(|| t.storage.buffer.clone())
    }
}

impl Engine {
    fn log(&self) {
        let s = &self.stats;
        let lost = UNRECORDED.load(Relaxed);
        let gpu_ms = s.gpu_ticks as f64 * 1000. / self.frequency as f64;
        let Ok(([budget, local, _, other], local_peak)) = self.mem.budget.usage() else {
            return;
        };
        let private = crate::host::private_bytes();
        let c = self.census();
        // Count input at admission, independently of every outcome. Outstanding
        // GPU queries are the only guest items not classifiable at this instant.
        let pending_items = self
            .pending
            .iter()
            .flat_map(|f| &f.observations)
            .filter(|o| !matches!(o.kind, Kind::Empty | Kind::AutoCompact))
            .count() as u64;
        let input_items = (s.input + lost).saturating_sub(pending_items);
        let accounted = s.built + s.skipped + s.failed + lost;
        if input_items != accounted {
            tracing::error!(target: "victory_gpu::host", input_items, accounted, pending_items, "native RT item accounting mismatch");
        }
        tracing::info!(target:"victory_gpu::host", input_items, submitted_items=s.input+lost, pending_items,
            built=s.built, skipped=s.skipped, failed=s.failed+lost,
            dynamic_blas=s.dynamic, static_blas=s.static_blas,refits=s.refits,tlas=s.tlas,tlas_reused=s.tlas_reused,blas_batched=s.blas_batched,compacted=s.compacted+s.auto_compacted, auto_compacted=s.auto_compacted, auto_refused=s.auto_refused,
            missing_blas=s.missing_blas,stale_tlas=s.stale,
            clamped_blas=s.clamped_blas, clamped_tris=s.clamped_tris, clamped_degenerate=s.clamped_degenerate,
            decoded_blas=s.decoded_blas, decoded_tris=s.decoded_tris, decode_rejected=s.decode_rejected, empty_tlas_fallbacks=EMPTY_TLAS_FALLBACKS.load(Relaxed), pending_batches=self.pending.len(), reasons=?s.reasons, build_flags=?s.build_flags, geometry_flags=?s.geometry_flags, build_paths=?s.build_paths,
            compressed=?*geometry::COMPRESSED.lock().unwrap_or_else(|e| e.into_inner()),
            plain=?*geometry::PLAIN.lock().unwrap_or_else(|e| e.into_inner()), tlas_instances=s.tlas_instances, tlas_instances_most=s.tlas_instances_most,
            slab_mb=memory::slab_bytes()>>20, local_bytes=local, non_local_bytes=other, budget_bytes=budget,
            limit_bytes=memory::limit(u64::MAX,budget), local_peak_bytes=local_peak,
            own_mb=memory::own_local()>>20, cap_mb=self.mem.cap>>20, blas_entries=c.blas_entries, blas_live_mb=c.blas_live>>20,
            blas_retiring_mb=c.blas_retiring>>20, compacted_mb=c.compacted>>20, slab_free_mb=c.slab_free>>20,
            tlas_mb=memory::own(Class::Tlas)>>20, scratch_mb=memory::own(Class::Scratch)>>20,
            decode_mb=memory::own(Class::Expand)>>20, decode_pooled_mb=c.expand_pooled>>20,
            inst_mb=memory::own(Class::Instances)>>20, table_mb=(memory::own(Class::Table)+memory::own(Class::Report))>>20,
            host_heap_mb=memory::own(Class::Host)>>20, rt_room_kept_mb=card_room_kept(budget, crate::resource::room_line(budget))>>20,
            non_local_delta=other as i64-self.mem.start[3] as i64,private_commit_delta=private as i64-self.private_start as i64,
            gpu_ms,"native RT submission totals");
        let [collect, refresh, execute, fence, fences, executes] = std::array::from_fn(|i| SEND_US[i].swap(0, Relaxed));
        tracing::info!(target:"victory_gpu::host",
            "native RT on the submitting thread since the last totals ({:.1} s): collecting {:.1} ms, pointing slots at top levels {:.1} ms (of them {fences} waits for the card, {:.1} ms), {executes} batches recorded and sent {:.1} ms",
            self.last_log.elapsed().as_secs_f64(),
            collect as f64 / 1e3,
            refresh as f64 / 1e3,
            fence as f64 / 1e3,
            execute as f64 / 1e3);
    }
    /// Where the sidecar's own bytes are, beyond the per-class counts of
    /// [`memory::own`]: BLASes the title can still name (`entries`), slab
    /// slices no longer named but still alive (a TLAS's pins, the address
    /// table, a flight, until the GPU is past them), of the live ones the
    /// compacted copies, and the slabs' free room.
    fn census(&self) -> Census {
        let mut c = Census::default();
        for e in self.entries.values().filter(|e| !e.top) {
            c.blas_entries += 1;
            c.blas_live += e.storage.bytes;
            if e.compacted {
                c.compacted += e.storage.bytes;
            }
        }
        let used = memory::slab_used();
        c.blas_retiring = used.saturating_sub(c.blas_live);
        c.slab_free = memory::slab_bytes().saturating_sub(used);
        c.expand_pooled = self.free_expand.iter().map(|b| unsafe { b.GetDesc() }.Width).sum();
        c
    }
    fn wait(&mut self, n: u64) -> Checked<()> {
        // A null event makes SetEventOnCompletion synchronous (no busy polling).
        if unsafe { self.fence.GetCompletedValue() } < n {
            unsafe { self.fence.SetEventOnCompletion(n, HANDLE::default()) }
                .map_err(|_| "DXR fence wait")?;
        }
        self.collect()
    }

    fn recycle_table(&mut self, table: Arc<Table>) {
        // SAFETY of state/lifetime: `Arc::try_unwrap` succeeds only when neither
        // `self.table` nor any remaining in-flight `Flight` holds `table`. All prior
        // SRV reads have completed on DIRECT and decayed `table.buf` back to COMMON.
        if let Ok(t) = Arc::try_unwrap(table)
            && self.free_table_bufs.len() < MAX_FREE_TABLES
        {
            self.free_table_bufs.push(t.buf);
        }
    }

    fn clear_table(&mut self) {
        if let Some(old_table) = self.table.take() {
            self.recycle_table(old_table);
        }
    }

    fn collect(&mut self) -> Checked<()> {
        let done = unsafe { self.fence.GetCompletedValue() };
        if done == u64::MAX {
            return Err("device removed from DXR fence");
        }
        let strict = strict_tlas();
        while self.pending.front().is_some_and(|p| p.fence <= done) {
            let f = self.pending.pop_front().unwrap();
            let bytes = match commands::read_bytes(&f.cmd.read, f.bytes as usize) {
                Ok(bytes) => bytes,
                Err(why) => {
                    retain_in_place_pins(&f.observations);
                    return Err(why);
                }
            };
            let u64_at = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
            self.stats.gpu_ticks += u64_at(8).saturating_sub(u64_at(0));
            if let Some(buf) = f.expand {
                pool_expand(&mut self.free_expand, buf);
            }
            for (p, rb) in f.dumps {
                p.write(rb.map(|r| {
                    r.and_then(|(buf, len)| commands::read_bytes(&buf, len as usize).ok())
                        .unwrap_or_default()
                }));
            }
            let mut obs_iter = f.observations.into_iter();
            while let Some(obs) = obs_iter.next() {
                if !obs.entry.top && matches!(obs.kind, Kind::Dynamic | Kind::Static | Kind::Refit) {
                    // The expansion passes' counts (0 without one): report bytes
                    // 8..12 (clamp) and 12..16 (decode) of a BLAS.
                    let at = obs.offset as usize + 8;
                    let u32_at = |at: usize| u64::from(u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()));
                    self.stats.clamped_degenerate += u32_at(at);
                    self.stats.decode_rejected += u32_at(at + 4);
                }
                let is_latest_write = obs.entry.write_serial.load(Relaxed) == obs.write_serial;
                let size = u64_at(obs.offset as usize);
                if size == 0 || size > obs.entry.storage.bytes {
                    if matches!(obs.kind, Kind::AutoCompact) {
                        self.stats.auto_refused += 1;
                    } else if !matches!(obs.kind, Kind::Empty) {
                        self.stats
                            .reject(1, "invalid postbuild compacted size", false);
                    }
                    if obs.in_place
                        && let (Some(slot), Some(table)) = (&obs.entry.pins, &obs.table)
                    {
                        // Preserve every potential BLAS dependency on the TLAS resource's
                        // destruction notifier before dropping `obs.table` so draws queued
                        // after `f` cannot hit a freed BLAS slab slice before `finish_slot_readers()`.
                        retain_table_pins(slot, table);
                    }
                    if is_latest_write {
                        obs.entry.ready.store(false, Relaxed);
                        if self
                            .entries
                            .get(&obs.key)
                            .is_some_and(|e| Arc::ptr_eq(e, &obs.entry))
                        {
                            self.replace(obs.key, None);
                        }
                    }
                    if let Some(table) = obs.table {
                        self.recycle_table(table);
                    }
                    // A prebuild-validated in-place TLAS (already bound to a live shader-visible
                    // descriptor) or an exposed BLAS still referenced by a live/pending TLAS
                    // reporting `size == 0 || size > storage.bytes` indicates a fatal GPU/driver
                    // fault; fail closed instead of letting subsequent draws trace corrupted data.
                    if obs.in_place {
                        retain_in_place_pins(obs_iter.as_slice());
                        return Err("invalid in-place TLAS postbuild size");
                    }
                    if !obs.entry.top
                        && !matches!(obs.kind, Kind::AutoCompact | Kind::Empty)
                        && !strict
                        && Arc::strong_count(&obs.entry) > 1
                    {
                        retain_in_place_pins(obs_iter.as_slice());
                        return Err("invalid referenced BLAS postbuild size");
                    }
                    continue;
                }
                obs.entry.compact_size.store(size, Relaxed);
                if matches!(obs.kind, Kind::Static)
                    && obs.entry.storage.bytes.saturating_sub(size) >= 4096
                    && size <= obs.entry.storage.bytes - obs.entry.storage.bytes / 8
                    && self.compactions.len() < 4096
                {
                    self.compactions.push_back((obs.key, obs.entry.serial));
                }
                if let Some(serial) = obs.compacted_from {
                    // If the guest already rebuilt this BLAS while compaction was in flight,
                    // never overwrite it. In strict mode also refuse if a TLAS started using it.
                    if self
                        .entries
                        .get(&obs.key)
                        .is_none_or(|e| e.serial != serial)
                        || (strict && self.tlas_uses(obs.key, serial))
                    {
                        self.stats.auto_refused += 1;
                        if let Some(table) = obs.table {
                            self.recycle_table(table);
                        }
                        continue;
                    }
                    self.replace(obs.key, Some(obs.entry.clone()));
                }
                if let Some(table) = obs.table {
                    let base = obs.offset as usize + 16;
                    let missing = u32::from_le_bytes(bytes[base..base + 4].try_into().unwrap());
                    self.stats.missing_blas += u64::from(missing);
                    let mut deps = Vec::new();
                    let mut pins = Vec::new();
                    for (slot, key, entry) in &table.slots {
                        if bytes[base + 8 + slot / 8] & (1 << (slot % 8)) != 0 {
                            deps.push((*key, entry.serial));
                            pins.push((*key, entry.clone()));
                        }
                    }
                    // `patch.hlsl` already masks missing BLAS entries with `last.zw = 0`
                    // (legal null instance in DXR). Reject the whole TLAS only when zero
                    // valid instances survived or strict certification mode is requested.
                    if missing != 0 && (deps.is_empty() || strict) {
                        self.stats.reject(1, "TLAS references missing BLAS", false);
                        if obs.in_place
                            && let Some(slot) = &obs.entry.pins
                        {
                            // Unconditionally retain candidate BLAS pins on the resource's
                            // PinSlot (overwritten by any later queued rebuild on completion,
                            // or released when the resource is destroyed after `finish_slot_readers()`).
                            retain_table_pins(slot, &table);
                        }
                        if is_latest_write {
                            obs.entry.ready.store(false, Relaxed);
                            if self
                                .entries
                                .get(&obs.key)
                                .is_some_and(|e| Arc::ptr_eq(e, &obs.entry))
                            {
                                self.replace(obs.key, None);
                            }
                        }
                        self.recycle_table(table);
                        continue;
                    }
                    // In strict mode invalidate if any referenced BLAS changed generation.
                    // In live mode every BLAS slice is immutable and pinned in `obs.entry.pins`,
                    // so the TLAS remains completely valid until the next TLAS build completes.
                    let current = !strict
                        || deps
                            .iter()
                            .all(|(k, g)| self.entries.get(k).is_some_and(|e| e.serial == *g));
                    if let Some(slot) = &obs.entry.pins {
                        // Prior readers of the previous TLAS generation finished before
                        // `f.fence <= done`; swap in this generation's exact BLAS pins.
                        *slot.lock().unwrap_or_else(|e| e.into_inner()) = pins;
                    }
                    *obs.entry.deps.lock().unwrap_or_else(|e| e.into_inner()) = Some(deps);
                    if !current {
                        if is_latest_write {
                            obs.entry.ready.store(false, Relaxed);
                            self.stats.stale += 1;
                            if self
                                .entries
                                .get(&obs.key)
                                .is_some_and(|e| Arc::ptr_eq(e, &obs.entry))
                            {
                                self.replace(obs.key, None);
                            }
                        }
                    } else if self
                        .entries
                        .get(&obs.key)
                        .is_some_and(|e| Arc::ptr_eq(e, &obs.entry))
                    {
                        obs.entry.ready.store(true, Relaxed);
                    }
                    self.recycle_table(table);
                } else {
                    let valid = !strict
                        || obs
                            .entry
                            .deps
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .as_ref()
                            .is_none_or(|ds| {
                                ds.iter().all(|(k, g)| {
                                    self.entries.get(k).is_some_and(|e| e.serial == *g)
                                })
                            });
                    obs.entry.ready.store(valid, Relaxed);
                    if !valid
                        && is_latest_write
                        && self
                            .entries
                            .get(&obs.key)
                            .is_some_and(|e| Arc::ptr_eq(e, &obs.entry))
                    {
                        self.stats.stale += 1;
                        self.replace(obs.key, None);
                    }
                }
                self.stats.built(obs.kind);
            }
            for buf in f.patched {
                // SAFETY: `f.fence <= done`; buffer ended in NON_PIXEL_SHADER_RESOURCE and
                // decayed to COMMON after ExecuteCommandLists.
                if self.free_inst.len() < MAX_FREE_INST
                    && unsafe { buf.GetDesc().Width } <= MAX_POOLED_INST_BYTES
                {
                    self.free_inst.push(buf);
                }
            }
            for upload in f.table_uploads {
                if self.free_table_uploads.len() < MAX_FREE_TABLES {
                    self.free_table_uploads.push(upload);
                }
            }
            if self.pool.len() < 8 && f.cmd.capacity <= 2 << 20 {
                self.pool.push(f.cmd);
            }
        }
        Ok(())
    }

    fn replace(&mut self, key: u64, new: Option<Arc<Entry>>) {
        let old = self.entries.remove(&key);
        if let Some(ref evicted) = old
            && evicted.top
        {
            evicted.ready.store(false, Relaxed);
        }
        let changed_blas = old.as_ref().is_some_and(|e| !e.top);
        if changed_blas || new.as_ref().is_some_and(|e| !e.top) {
            self.clear_table();
        }
        if changed_blas && strict_tlas() {
            self.entries.retain(|_, t| {
                let stale = t.top
                    && t.deps
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .as_ref()
                        .is_some_and(|ds| ds.iter().any(|(k, _)| *k == key));
                if stale {
                    t.ready.store(false, Relaxed);
                    self.stats.stale += 1;
                }
                !stale
            });
        }
        if let Some(e) = new {
            self.entries.insert(key, e);
        }
    }

    fn tlas_uses(&self, key: u64, serial: u64) -> bool {
        self.pending
            .iter()
            .any(|f| f.observations.iter().any(|o| o.entry.top))
            || self.entries.values().any(|t| {
                t.top
                    && t.deps
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .as_ref()
                        .is_some_and(|ds| ds.contains(&(key, serial)))
            })
    }

    fn maintain(&mut self) -> Checked<()> {
        // Avoid piling maintenance copies onto an active TLAS submission.
        if self
            .pending
            .iter()
            .any(|f| f.observations.iter().any(|o| o.entry.top))
        {
            return Ok(());
        }
        let strict = strict_tlas();
        let mut ops = Vec::new();
        while ops.len() < 8
            && let Some((key, serial)) = self.compactions.pop_front()
        {
            if self.entries.get(&key).is_none_or(|e| e.serial != serial)
                || (strict && self.tlas_uses(key, serial))
            {
                continue;
            }
            ops.push(Work {
                op: Op::Copy {
                    src: key,
                    dst: key,
                    mode: 1,
                },
                input: Ok(Native::Copy),
                buffers: vec![],
                dumps: Default::default(),
            });
        }
        if !ops.is_empty() {
            self.submit(ops.into(), Origin::Maintenance)?;
        }
        Ok(())
    }

    fn reject_work(&mut self, origin: Origin, w: &Work, why: &'static str) {
        if origin == Origin::Maintenance {
            self.stats.auto_refused += 1;
            return;
        }
        let n = w.op.item_count();
        let noop = matches!(w.op,Op::Copy{mode,..} if mode!=1);
        self.stats.reject(n, why, noop);
        // A rejected original HRESULT (and an ignored copy mode) has no guest write.
        let key = match &w.op {
            Op::Build(b) if b.rehydrate.as_ref().is_none_or(|r| r.hr >= 0) => b.desc.dest_va,
            Op::Copy { dst, mode: 1, .. } => *dst,
            _ => 0,
        };
        if key != 0 {
            self.replace(key, None);
        } else if matches!(&w.op, Op::Rejected { .. }) {
            // In strict certification mode clear everything; in live gameplay
            // drop TLAS entries so no stale TLAS persists while keeping built BLASes.
            if strict_tlas() {
                self.entries.retain(|&k, _| k == 0);
                self.clear_table();
            } else {
                self.entries.retain(|&k, e| k == 0 || !e.top);
                tracing::warn!(target: "victory_gpu::host", why, "native RT rejected batch without destination VA; invalidated TLAS entries");
            }
        }
    }

    fn submit(&mut self, work: Arc<[Work]>, origin: Origin) -> Checked<()> {
        self.collect()?;
        if origin == Origin::Guest {
            self.stats.input += work.iter().map(|w| w.op.item_count()).sum::<u64>();
        }
        if self.pending.len() >= 16 {
            self.wait(self.pending.front().unwrap().fence)?;
        }
        // Real Copy is a separate ABI call/boundary. If its source has any pending
        // build (initial build or in-place TLAS rebuild), wait for that producer so
        // `compact_size` and TLAS `pins`/`deps` match the exact copied generation.
        if let [w] = &*work
            && let Op::Copy { src, mode: 1, .. } = w.op
            && let Some(e) = self.entries.get(&src)
            && let Some(f) = self
                .pending
                .iter()
                .rev()
                .find(|f| f.observations.iter().any(|o| Arc::ptr_eq(&o.entry, e)))
        {
            self.wait(f.fence)?;
        }
        let needed = work
            .iter()
            .try_fold(16u64, |n, w| n.checked_add(report_size(w)))
            .ok_or("DXR report overflow")?;
        let cmd = if let Some(i) = self.pool.iter().position(|c| c.capacity >= needed) {
            self.pool.swap_remove(i)
        } else {
            match Commands::new(&mut self.mem, needed) {
                Ok(c) => c,
                Err(why) => {
                    for w in &*work {
                        self.reject_work(origin, w, why);
                    }
                    return Ok(());
                }
            }
        };
        cmd.begin(needed)?;
        let mut f = Flight {
            fence: self.next,
            cmd,
            bytes: needed,
            observations: vec![],
            _work: work.clone(),
            resources: vec![],
            patched: vec![],
            table_uploads: vec![],
            sources: vec![],
            dumps: vec![],
            expand: None,
            normals: None,
        };
        for w in work.iter() {
            let pending = std::mem::take(&mut *w.dumps.lock().unwrap_or_else(|e| e.into_inner()));
            for p in pending {
                let mut rb = [None, None];
                for (k, src) in p.gpu.iter().enumerate() {
                    let Some(src) = src else { continue };
                    let Ok(buf) = self.mem.buffer(
                        src.len,
                        D3D12_HEAP_TYPE_READBACK,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_FLAG_NONE,
                        memory::Class::Host,
                    ) else {
                        continue;
                    };
                    // SAFETY: the range lies in the host copy (checked when found); the
                    // pending dump keeps the source, the flight the readback, past the fence.
                    unsafe {
                        f.cmd
                            .list
                            .CopyBufferRegion(&buf, 0, &src.buffer, src.offset, src.len)
                    };
                    rb[k] = Some((buf, src.len));
                }
                f.dumps.push((p, rb));
            }
        }
        let expanded = self.expand(&mut f, &work);
        let mut scratch_batch = ScratchBatcher::default();
        let mut offset = 16;
        for (i, w) in work.iter().enumerate() {
            let res = match &w.op {
                Op::Build(b) => self.build(
                    &mut f,
                    &mut scratch_batch,
                    w,
                    b,
                    offset,
                    origin == Origin::Empty,
                    expanded[i].as_deref(),
                ),
                Op::Copy { dst, src, mode } => {
                    scratch_batch.flush(&f.cmd.list);
                    self.copy(&mut f, *dst, *src, *mode, offset, origin)
                }
                Op::Rejected { why, .. } => Err(*why),
            };
            if let Err(why) = res {
                self.reject_work(origin, w, why);
            }
            offset += report_size(w);
        }
        scratch_batch.flush(&f.cmd.list);
        if let Some(pool) = &f.normals {
            normals::Normals::close(pool, &f.cmd.list);
        }
        let list = f.cmd.finish(needed)?;
        // No fallible allocation or publication outside the submit lock. Signal failure
        // is fatal, since without a fence no resource can safely be released.
        unsafe {
            self.queue.ExecuteCommandLists(&[Some(list)]);
            self.pending.push_back(f);
            self.queue
                .Signal(&self.fence, self.next)
                .map_err(|_| "DXR queue signal")?;
        }
        self.next += 1;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn result(
        &mut self,
        bytes: u64,
        top: bool,
        flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS,
        shape: Option<Vec<geometry::UpdateGeometry>>,
        full_size: u64,
        update_scratch: u64,
        consecutive_refits: u32,
    ) -> Checked<Arc<Entry>> {
        let storage = self.mem.as_storage(bytes, top)?;
        let pins = if top {
            let slot: PinSlot = Arc::new(Mutex::new(Vec::new()));
            memory::keep_on_resource(&storage.buffer, slot.clone())?;
            Some(slot)
        } else {
            None
        };
        self.generation += 1;
        Ok(Arc::new(Entry {
            storage,
            top,
            serial: self.generation,
            write_serial: AtomicU64::new(self.generation),
            flags,
            shape,
            update_scratch,
            full_size,
            consecutive_refits,
            compacted: false,
            compact_size: AtomicU64::new(0),
            ready: AtomicBool::new(false),
            deps: Mutex::new(None),
            pins,
            normals: None,
            plain: false,
        }))
    }

    fn take_inst_buffer(&mut self, need: u64) -> Checked<ID3D12Resource> {
        let best = self
            .free_inst
            .iter()
            .enumerate()
            .filter_map(|(i, b)| {
                let w = unsafe { b.GetDesc().Width };
                (w >= need).then_some((i, w))
            })
            .min_by_key(|&(_, w)| w)
            .map(|(i, _)| i);
        if let Some(i) = best {
            return Ok(self.free_inst.swap_remove(i));
        }
        let want = need
            .checked_next_power_of_two()
            .unwrap_or(need)
            .max(MIN_INST_POOL_BYTES);
        match self.mem.buffer(
            want,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            memory::Class::Instances,
        ) {
            Ok(buf) => Ok(buf),
            Err(_) if want > need => self.mem.buffer(
                need,
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                memory::Class::Instances,
            ),
            Err(why) => Err(why),
        }
    }

    fn ensure_scratch(&mut self, need: u64) -> Checked<(u64, ID3D12Resource)> {
        let aligned = need.max(AS_ALIGN).next_multiple_of(65536);
        if self.scratch.as_ref().is_none_or(|(n, _)| *n < aligned) {
            let cur = self.scratch.as_ref().map_or(0, |(n, _)| *n);
            let want = aligned
                .max(MIN_SCRATCH_BYTES)
                .max(cur.saturating_mul(2).min(64 << 20))
                .next_multiple_of(65536);
            let (cap, buf) = match self.mem.buffer(
                want,
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                memory::Class::Scratch,
            ) {
                Ok(buf) => (want, buf),
                Err(_) if want > aligned => (
                    aligned,
                    self.mem.buffer(
                        aligned,
                        D3D12_HEAP_TYPE_DEFAULT,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                        memory::Class::Scratch,
                    )?,
                ),
                Err(why) => return Err(why),
            };
            self.scratch = Some((cap, buf));
        }
        let (cap, buf) = self.scratch.as_ref().unwrap();
        Ok((*cap, buf.clone()))
    }

    /// Runs the expansion passes of every BLAS in `work` that has some, into
    /// one pooled buffer, ahead of all builds (one state change for all of it).
    /// Gives each such work its geometries with the index buffers filled in;
    /// `None` where it has none or the pass could not be recorded.
    fn expand(
        &mut self,
        f: &mut Flight,
        work: &[Work],
    ) -> Vec<Option<Vec<D3D12_RAYTRACING_GEOMETRY_DESC>>> {
        let mut out: Vec<Option<Vec<D3D12_RAYTRACING_GEOMETRY_DESC>>> = vec![None; work.len()];
        let size = |e: &geometry::Expand| (u64::from(e.tris) * 12).next_multiple_of(256);
        let need: u64 = work
            .iter()
            .filter_map(|w| match &w.input {
                Ok(Native::Blas(_, ex)) => Some(ex.iter().map(size).sum::<u64>()),
                _ => None,
            })
            .sum();
        if need == 0 {
            return out;
        }
        let buf = match self.take_expand(need) {
            Ok(buf) => buf,
            Err(_) => return out,
        };
        let base = unsafe { buf.GetGPUVirtualAddress() };
        let report = unsafe { f.cmd.report.GetGPUVirtualAddress() };
        // The quantized geometries' transforms ([`geometry::dequantize`]): 48
        // bytes each in an upload buffer the flight keeps.
        let transforms: Vec<[f32; 12]> = work
            .iter()
            .filter_map(|w| match &w.input {
                Ok(Native::Blas(_, ex)) => Some(ex.iter().filter_map(|e| e.transform)),
                _ => None,
            })
            .flatten()
            .collect();
        let matrices = if transforms.is_empty() {
            None
        } else {
            let bytes: Vec<u8> = transforms.iter().flatten().flat_map(|f| f.to_le_bytes()).collect();
            match commands::upload(&mut self.mem, &bytes) {
                Ok(m) => {
                    let gpu = unsafe { m.GetGPUVirtualAddress() };
                    f.resources.push(m);
                    Some(gpu)
                }
                Err(_) => return out,
            }
        };
        let mut matrix = 0u64;
        // SAFETY: a pooled or new buffer, COMMON (decayed) at the start of the list.
        unsafe {
            f.cmd.list.ResourceBarrier(&[crate::host::transition(
                &buf,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
        let (mut at, mut roff) = (0u64, 16u64);
        for (i, w) in work.iter().enumerate() {
            if let Ok(Native::Blas(g, ex)) = &w.input
                && !ex.is_empty()
            {
                let mut geoms = g.clone();
                let mut done = true;
                for e in ex {
                    let pass = if e.decode { &self.decode } else { &self.clamp };
                    let Some(pass) = pass else {
                        done = false;
                        break;
                    };
                    pass.record(&f.cmd.list, e, base + at, report + roff + if e.decode { 12 } else { 8 });
                    // (a triangle geometry: the expansion came from one)
                    geoms[e.geom].Anonymous.Triangles.IndexBuffer = base + at;
                    if let (Some(gpu), Some(_)) = (matrices, e.transform) {
                        geoms[e.geom].Anonymous.Triangles.Transform3x4 = gpu + 48 * matrix;
                        matrix += 1;
                    }
                    at += size(e);
                    if e.decode {
                        self.stats.decoded_tris += u64::from(e.tris);
                    } else {
                        self.stats.clamped_tris += u64::from(e.tris);
                    }
                }
                if done {
                    if ex[0].decode {
                        self.stats.decoded_blas += 1;
                    } else {
                        self.stats.clamped_blas += 1;
                    }
                    out[i] = Some(geoms);
                }
            }
            roff += report_size(w);
        }
        // SAFETY: as above; the global barrier orders the report counters
        // before the builds' postbuild writes.
        unsafe {
            f.cmd.list.ResourceBarrier(&[crate::host::transition(
                &buf,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
        }
        barrier(&f.cmd.list);
        f.expand = Some(buf);
        out
    }

    fn take_expand(&mut self, need: u64) -> Checked<ID3D12Resource> {
        // The smallest that fits (the pool keeps big ones for big batches).
        if let Some((i, _)) = self
            .free_expand
            .iter()
            .map(|b| unsafe { b.GetDesc() }.Width)
            .enumerate()
            .filter(|&(_, w)| w >= need)
            .min_by_key(|&(_, w)| w)
        {
            return Ok(self.free_expand.swap_remove(i));
        }
        self.mem.buffer(
            need.checked_next_power_of_two().unwrap_or(need).max(1 << 20),
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            memory::Class::Expand,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        &mut self,
        f: &mut Flight,
        scratch_batch: &mut ScratchBatcher,
        w: &Work,
        b: &capture::Build,
        off: u64,
        empty: bool,
        expanded: Option<&[D3D12_RAYTRACING_GEOMETRY_DESC]>,
    ) -> Checked<()> {
        const UPDATE: i32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0;
        const ALLOW: i32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0;
        let native = w.input.as_ref().map_err(|e| *e)?;
        let top = matches!(native, Native::Tlas(..));
        let raw = b.desc.inputs.flags as i32;
        let auto_refit = refit_dynamic_blas() && !top && b.rehydrate.is_none();
        let period = refit_period();
        // The low six bits are the console's standard DXR flags. Do not pass
        // platform-only optimization bits through to NVIDIA's driver.
        let mut flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(
            (raw & 0x1f) | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0,
        );
        let class = if top {
            "top"
        } else if b.rehydrate.is_some() {
            "static"
        } else {
            "dynamic"
        };
        *self.stats.build_flags.entry((class, raw as u32 & 0x1f)).or_default() += 1;
        if let Native::Blas(g, ex) = native {
            for d in g.iter() {
                *self.stats.geometry_flags.entry(d.Flags.0).or_default() += 1;
            }
            let decoded = ex.iter().any(|e| e.decode);
            let index = g.first().map_or(0, |d| unsafe { d.Anonymous.Triangles.IndexFormat.0 });
            *self.stats.build_paths.entry((class, decoded, index)).or_default() += 1;
        }
        if flags.0 & 12 == 12 {
            return Err("conflicting AS build preferences");
        }
        if top {
            flags.0 &= !ALLOW;
        } else if auto_refit {
            flags.0 |= ALLOW;
        }
        let shape = match native {
            Native::Blas(g, _) if flags.0 & ALLOW != 0 || raw & UPDATE != 0 => {
                geometry::update_shape(g)
            }
            _ => None,
        };
        let explicit_update = raw & UPDATE != 0;
        let candidate_va = if explicit_update {
            b.desc.source_va
        } else if auto_refit {
            b.desc.dest_va
        } else {
            0
        };
        let source = (candidate_va != 0 && (explicit_update || auto_refit))
            .then(|| self.entries.get(&candidate_va))
            .flatten()
            .filter(|e| {
                !top && !e.top
                    && e.flags.0 & ALLOW != 0
                    && (e.flags.0 & !ALLOW) == (flags.0 & !ALLOW)
                    && shape.is_some()
                    && e.shape == shape
                    && e.update_scratch > 0
                    && (!auto_refit || period == 0 || e.consecutive_refits < period)
            })
            .cloned();
        // Typeless streams read the expansion pass's R32 output ([`Engine::expand`]).
        if let Native::Blas(_, ex) = native
            && !ex.is_empty()
            && expanded.is_none()
        {
            return Err("typeless index expansion unavailable");
        }
        let mut inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: if top {
                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL
            } else {
                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL
            },
            Flags: flags,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            ..Default::default()
        };
        let (num, inst_src) = match native {
            Native::Blas(g, _) => {
                let g = expanded.unwrap_or(g);
                inputs.NumDescs = g.len() as u32;
                inputs.Anonymous.pGeometryDescs = g.as_ptr();
                (0, 0)
            }
            Native::Tlas(n, gpu) => {
                self.stats.tlas_instances += u64::from(*n);
                self.stats.tlas_instances_most = self.stats.tlas_instances_most.max(*n);
                inputs.NumDescs = *n;
                (*n, *gpu)
            }
            Native::Copy => return Err("missing AS build inputs"),
        };
        let mut pre = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        unsafe {
            self.mem
                .dev
                .GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut pre)
        };
        if pre.ResultDataMaxSizeInBytes == 0 {
            return Err("unsupported DXR prebuild inputs");
        }
        let (result_bytes, scratch_need) = source.as_ref().map_or(
            (pre.ResultDataMaxSizeInBytes, pre.ScratchDataSizeInBytes),
            |e| (e.full_size, e.update_scratch),
        );
        let (scratch_cap, scratch) = self.ensure_scratch(scratch_need)?;
        let reuse = if top && !empty && num > 0 && !strict_tlas() {
            self.entries
                .get(&b.desc.dest_va)
                .filter(|e| e.top && e.ready.load(Relaxed) && e.storage.bytes >= result_bytes)
                // (with hit normals: its instance table must hold `num` too)
                .filter(|e| self.normals.is_none() || e.normals.as_ref().is_some_and(|t| t.len >= num))
                .cloned()
        } else {
            None
        };
        let in_place = reuse.is_some();
        let next_refits = source
            .as_ref()
            .map_or(0, |e| e.consecutive_refits.saturating_add(1));
        let mut entry = if let Some(existing) = reuse {
            existing
        } else if top && !empty && num > 0 && !strict_tlas() {
            let reserve = result_bytes
                .checked_next_power_of_two()
                .unwrap_or(result_bytes)
                .max(MIN_TLAS_RESERVE_BYTES);
            match self.result(reserve, top, flags, shape.clone(), result_bytes, 0, 0) {
                Ok(e) => e,
                Err(_) if reserve > result_bytes => {
                    self.result(result_bytes, top, flags, shape, result_bytes, 0, 0)?
                }
                Err(why) => return Err(why),
            }
        } else {
            self.result(
                result_bytes,
                top,
                source.as_ref().map_or(flags, |e| e.flags),
                shape,
                result_bytes,
                source
                    .as_ref()
                    .map_or(pre.UpdateScratchDataSizeInBytes, |e| e.update_scratch),
                next_refits,
            )?
        };
        // `VICTORY_NATIVE_RT_NORMALS=1`: a new BLAS's slice of normals with what
        // the pass reads, a new TLAS's instance table (an in-place TLAS keeps
        // its own). Without one the structure is built as before, without normals.
        let mut blas_normals = None;
        if let Some((n, _)) = &mut self.normals
            && !in_place
        {
            let slice = match native {
                Native::Blas(g, _) => {
                    blas_normals = n.blas(expanded.unwrap_or(g));
                    blas_normals.as_ref().map(|(s, _)| s.clone())
                }
                Native::Tlas(..) if !empty && num > 0 => n.table(&entry.storage.buffer, num),
                _ => None,
            };
            if let Some(m) = Arc::get_mut(&mut entry) {
                m.normals = slice;
            }
        }
        if let (Native::Blas(_, ex), Some(m)) = (native, Arc::get_mut(&mut entry)) {
            m.plain = !ex.iter().any(|e| e.decode);
        }
        let report = unsafe { f.cmd.report.GetGPUVirtualAddress() } + off;
        // Complete all fallible allocations before recording any GPU commands.
        let (inst, new_table) = if num != 0 {
            let inst = self.take_inst_buffer(u64::from(num) * 64)?;
            let new_table = if self.table.is_none() {
                match Table::build(
                    &mut self.mem,
                    &self.entries,
                    &mut self.table_words,
                    &mut self.free_table_bufs,
                    &mut self.free_table_uploads,
                    self.normals.is_some(),
                ) {
                    Ok(pair) => Some(pair),
                    Err(why) => {
                        if self.free_inst.len() < MAX_FREE_INST
                            && unsafe { inst.GetDesc().Width } <= MAX_POOLED_INST_BYTES
                        {
                            self.free_inst.push(inst);
                        }
                        return Err(why);
                    }
                }
            } else {
                None
            };
            (Some(inst), new_table)
        } else {
            (None, None)
        };

        // Past this point every step is infallible.
        if top {
            // Flush any batched BLAS builds (and their postbuild report writes) before
            // patching instances and building a TLAS that may reference them.
            scratch_batch.flush(&f.cmd.list);
        }
        if let Some((snapshot, upload)) = new_table {
            // Each new hash version uses its own upload + GPU snapshot until fence completion.
            // Multiple TLAS builds in one batch can see different contents of the same guest VA.
            unsafe {
                f.cmd.list.ResourceBarrier(&[crate::host::transition(
                    &snapshot.buf,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                )]);
                let bytes = if self.normals.is_some() {
                    commands::TABLE_BYTES_NORMALS
                } else {
                    commands::TABLE_BYTES
                };
                f.cmd.list.CopyBufferRegion(&snapshot.buf, 0, &upload, 0, bytes);
                f.cmd.list.ResourceBarrier(&[crate::host::transition(
                    &snapshot.buf,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                )]);
            }
            f.table_uploads.push(upload);
            self.table = Some(snapshot);
        }
        let mut table = None;
        if let Some(inst) = inst {
            let t = self.table.as_ref().unwrap().clone();
            if let (Some((n, patch)), Some(at)) = (&self.normals, entry.normals.as_ref().map(|s| s.at)) {
                // The same pass also writes the TLAS's instance table: with an
                // in-place TLAS, in the list that rebuilds it and before the build.
                if f.normals.is_none() {
                    n.open(&f.cmd.list);
                    f.normals = Some(n.pool.clone());
                }
                patch.record(&f.cmd.list, num, inst_src, &t, &inst, report + 16, Some((n.pool.gpu, at)));
            } else {
                self.patch
                    .record(&f.cmd.list, num, inst_src, &t, &inst, report + 16, None);
            }
            inputs.Anonymous.InstanceDescs = unsafe { inst.GetGPUVirtualAddress() };
            f.patched.push(inst);
            table = Some(t);
        }
        let kind = if empty {
            Kind::Empty
        } else if top {
            Kind::Top
        } else if source.is_some() {
            Kind::Refit
        } else if b.rehydrate.is_some() {
            Kind::Static
        } else {
            Kind::Dynamic
        };
        if let Some(src) = &source {
            inputs.Flags.0 = src.flags.0 | UPDATE;
        }
        if let (Some((n, _)), Some((slice, sources)), Native::Blas(g, _)) =
            (&mut self.normals, &blas_normals, native)
        {
            if f.normals.is_none() {
                n.open(&f.cmd.list);
                f.normals = Some(n.pool.clone());
            }
            n.record(&f.cmd.list, expanded.unwrap_or(g), sources, slice);
        }
        let src_gpu = source.as_ref().map_or(0, |e| e.storage.gpu);
        let scratch_off = if top {
            0
        } else {
            let (need_barrier, off) = scratch_batch.alloc(
                scratch.as_raw() as usize,
                scratch_cap,
                scratch_need,
                entry.storage.gpu,
                src_gpu,
            );
            if need_barrier {
                barrier(&f.cmd.list);
            } else if scratch_batch.written_dests.len() > 1 {
                self.stats.blas_batched += 1;
            }
            off
        };
        let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            Inputs: inputs,
            DestAccelerationStructureData: entry.storage.gpu,
            SourceAccelerationStructureData: src_gpu,
            ScratchAccelerationStructureData: unsafe { scratch.GetGPUVirtualAddress() }
                + scratch_off,
        };
        let post = [
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                DestBuffer: report,
                InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE,
            },
        ];
        // All fallible setup precedes GPU mutation/publication. BLAS destinations are
        // always fresh immutable slab slices; steady-state TLASes rebuild in-place on
        // DIRECT between UAV barriers so shader-visible descriptors remain stable.
        unsafe {
            f.cmd
                .list
                .BuildRaytracingAccelerationStructure(&desc, Some(&post))
        };
        if top {
            barrier(&f.cmd.list);
        }
        if !f.resources.iter().any(|r| r == &scratch) {
            f.resources.push(scratch);
        }
        if let Some(src) = source {
            f.sources.push(src);
        }
        let write_serial = if in_place {
            self.stats.tlas_reused += 1;
            self.generation += 1;
            entry.write_serial.store(self.generation, Relaxed);
            self.generation
        } else {
            self.replace(b.desc.dest_va, Some(entry.clone()));
            entry.serial
        };
        f.observations.push(Observation {
            key: b.desc.dest_va,
            entry,
            offset: off,
            table,
            kind,
            compacted_from: None,
            in_place,
            write_serial,
        });
        Ok(())
    }

    fn copy(
        &mut self,
        f: &mut Flight,
        dst: u64,
        src: u64,
        mode: u32,
        off: u64,
        origin: Origin,
    ) -> Checked<()> {
        if mode != 1 {
            return Err("console ignores copy mode");
        }
        if dst == 0 || src == 0 || !dst.is_multiple_of(256) || !src.is_multiple_of(256) {
            return Err("invalid compact address");
        }
        let s = self
            .entries
            .get(&src)
            .cloned()
            .ok_or("compact source missing")?;
        let n = s.compact_size.load(Relaxed);
        if n == 0 || n > s.storage.bytes || s.top && !s.ready.load(Relaxed) {
            return Err("compact source incomplete");
        }
        // Always allocates a fresh non-overlapping slice/buffer (including when dst == src,
        // because `s` remains alive through `f.sources` until `f.fence` completes).
        let mut e = self.result(
            n,
            s.top,
            s.flags,
            s.shape.clone(),
            s.full_size,
            s.update_scratch,
            s.consecutive_refits,
        )?;
        if let Some(m) = Arc::get_mut(&mut e) {
            m.compacted = true;
            // The same geometry: the copy shares the source's normals. (A
            // copied TLAS gets no instance table: its descriptors read "none".)
            if !s.top {
                m.normals = s.normals.clone();
                m.plain = s.plain;
            }
        }
        if s.top
            && let Some((n, _)) = &mut self.normals
        {
            n.refuse();
        }
        if s.top {
            // Snapshot the source TLAS's exact current BLAS pins into `e`'s own PinSlot
            // so future in-place rebuilds of `s` cannot release BLASes referenced by `e`.
            let copied_pins = s
                .pins
                .as_ref()
                .map(|p| p.lock().unwrap_or_else(|err| err.into_inner()).clone())
                .unwrap_or_default();
            if let Some(dst_pins) = &e.pins {
                *dst_pins.lock().unwrap_or_else(|err| err.into_inner()) = copied_pins;
            }
            let copied_deps = s.deps.lock().unwrap_or_else(|err| err.into_inner()).clone();
            *e.deps.lock().unwrap_or_else(|err| err.into_inner()) = copied_deps;
        }

        unsafe {
            f.cmd.list.CopyRaytracingAccelerationStructure(
                e.storage.gpu,
                s.storage.gpu,
                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT,
            );
        }
        barrier(&f.cmd.list);
        let post = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
            DestBuffer: unsafe { f.cmd.report.GetGPUVirtualAddress() } + off,
            InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE,
        };
        unsafe {
            f.cmd
                .list
                .EmitRaytracingAccelerationStructurePostbuildInfo(&post, &[e.storage.gpu]);
        }
        let compacted_from = (origin == Origin::Maintenance).then_some(s.serial);
        f.sources.push(s);
        if compacted_from.is_none() {
            self.replace(dst, Some(e.clone()));
        }
        let write_serial = e.serial;
        f.observations.push(Observation {
            key: dst,
            entry: e,
            offset: off,
            table: None,
            kind: if origin == Origin::Maintenance {
                Kind::AutoCompact
            } else {
                Kind::Copy
            },
            compacted_from,
            in_place: false,
            write_serial,
        });
        Ok(())
    }
}

fn report_size(w: &Work) -> u64 {
    if matches!(w.input,Ok(Native::Tlas(n,_)) if n>0) {
        (16 + PATCH_REPORT).next_multiple_of(16)
    } else {
        16
    }
}
