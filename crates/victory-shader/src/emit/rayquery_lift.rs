//! Adapted from maren-halv/VIctory-DXR @ cd87189 (GPL-3.0).
//! Lifts Microsoft XDXR inline `RayQuery` GFX10 BVH traversal loops into
//! hardware SM 6.6 DXIL `RayQuery` intrinsics (`dx.op.allocateRayQuery`,
//! `dx.op.rayQuery_TraceRayInline`, `dx.op.rayQuery_Proceed`, `dx.op.rayQuery_State*`).
//!
//! Recognises both XDXR traversal templates emitted on Xbox Series X:
//! - Template A (`image_bvh64_intersect_ray`): per-lane 64-bit pointer traversal.
//! - Template B (`image_bvh_intersect_ray`): shared-TLAS outer loop enclosing a
//!   per-lane BLAS inner loop.
//!
//! Fail-safe invariant: any loop with an unrecognised side effect, ambiguous
//! `InstanceMask`/`RayFlags`, post-loop BVH pointer dereference, or unclassified
//! live-out SSA value is rejected so `lower.rs` falls back cleanly to software
//! intersection (`emit/intersect.rs`).
//!
//! Integration with guest registers, metadata loads and paired Wave64 lives in
//! `rayquery_lower.rs`. The matcher returns complete regions before any guest
//! instruction is replaced.
//!
//! Under VICTORY_NATIVE_RT=1 an entered hardware traversal may finish even
//! when a guest step watchdog would expire later. A lane that skips the first
//! guest intersection must retain its guest outputs, including timeout.
//! An explicit ACCEPT_FIRST_HIT_AND_END_SEARCH flag uses the first accepted
//! triangle in the hardware BVH order, including its distance and metadata.

mod accept;
mod address;
pub(super) mod entry;
mod initial;
pub(super) mod normal;
mod shadow;
pub(super) mod shared;
mod watchdog;
use address::Word;
use std::collections::{HashMap, HashSet};

use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{EXEC, Exit, Inst, Program, Reg, Value, idoms, operand_reads_rt as operand_reads, reverse_postorder};
use crate::resource::{Address, BvhNodes, CODE, MEMORY, Resources, Site, Source, inline};
use crate::structure::{Atom, Bool, LaneExit, Structured};

use super::bitcode::{Bin, Cast, Term, V, pred};
use super::ray_query::{Ray, RayQuery, rq_op};
use super::shader::Shader;

/// `VICTORY_RT_DUMP`: the program as text, a block a paragraph (`B<n> @<offset> preds [..]`,
/// its phis, each instruction in SP3 syntax with the SSA values it reads and writes, its exit).
pub(crate) fn dump(p: &Program) -> String {
    use std::fmt::Write;
    let mut s = String::new();
    let _ = writeln!(s, "RT-DUMP wave64={} inputs={:?}", p.wave64, p.inputs);
    for (b, blk) in p.blocks.iter().enumerate() {
        let _ = writeln!(s, "B{b} @{:#x} preds {:?} -> {:?}", blk.offset, blk.preds, blk.exit);
        for phi in &blk.phis {
            let _ = writeln!(s, "    phi {:?} {:?} = {:?}", phi.reg, phi.value, phi.args);
        }
        for inst in &blk.insts {
            let r: Vec<String> = inst.reads.iter().map(|(r, v)| format!("{r:?}={}", v.0)).collect();
            let w: Vec<String> = inst.writes.iter().map(|(r, v)| format!("{r:?}={}", v.0)).collect();
            let _ = writeln!(
                s,
                "  {:#06x} {:<48} w[{}] r[{}]",
                inst.machine.offset,
                inst.machine.text(p.wave64),
                w.join(" "),
                r.join(" ")
            );
        }
    }
    s
}

/// `VICTORY_WAVE_WHY=1`: why the recognizer gives up on a loop (`None` passes through).
fn why<T>(x: Option<T>, what: impl FnOnce() -> String) -> Option<T> {
    if x.is_none() && std::env::var_os("VICTORY_WAVE_WHY").is_some() {
        eprintln!("RayQuery recognizer: {} [{}]", what(), super::lower::rt_label());
    }
    x
}

/// DXR `D3D12_RAY_FLAGS` constants.
#[allow(dead_code)]
pub(crate) mod ray_flag {
    pub const NONE: u32 = 0x00;
    pub const FORCE_OPAQUE: u32 = 0x01;
    pub const FORCE_NON_OPAQUE: u32 = 0x02;
    pub const ACCEPT_FIRST_HIT_AND_END_SEARCH: u32 = 0x04;
    pub const SKIP_CLOSEST_HIT_SHADER: u32 = 0x08;
    pub const CULL_BACK_FACING_TRIANGLES: u32 = 0x10;
    pub const CULL_FRONT_FACING_TRIANGLES: u32 = 0x20;
    pub const CULL_OPAQUE: u32 = 0x40;
    pub const CULL_NON_OPAQUE: u32 = 0x80;
    pub const SKIP_TRIANGLES: u32 = 0x100;
    pub const SKIP_PROCEDURAL_PRIMITIVES: u32 = 0x200;
}

/// XDXR BVH traversal template on GFX10.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RayTemplate {
    /// Template A: per-lane 64-bit pointer traversal (`image_bvh64_intersect_ray`).
    Bvh64,
    /// Template B: shared-TLAS outer loop + per-lane BLAS inner loop (`image_bvh_intersect_ray`).
    Bvh32SharedTlas,
}

/// Constant or dynamic 32-bit input for `TraceRayInline`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RayInput {
    /// Compile-time constant.
    Const(u32),
    /// Dynamic 32-bit IR value ready to pass directly.
    Val(Value),
    /// Dynamic 32-bit IR value holding an 8-bit `InstanceMask` in bits `31:24`
    /// (`emit_ray_loop` shifts right by 24).
    ShiftedMask(Value),
}

/// A BVH node metadata `global_load_*` replaced by an SM 6.6 `RayQuery` state query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RayMetaKind {
    /// `inst_addr + 48` (bits `23:0` = `InstanceID`).
    InstanceId,
    /// `inst_addr + 52` (bits `23:0` = `InstanceContributionToHitGroupIndex`).
    InstanceContribution,
    /// `inst_addr + 60` (`blas_base >> 8`, only feeds replaced `tri_addr` loads -> `0`).
    BlasBaseZero,
    /// `inst_addr + 112` (`0x70` = `InstanceIndex`).
    InstanceIndex,
    /// `inst_addr + 0..44` (`ObjectToWorld3x4`, starting byte offset for 1..4 dword load).
    ObjectToWorld(u32),
    /// `tri_addr + 48` (`(GeometryIndex << 8) | flags` -> `GeometryIndex << 8`).
    GeometryIndexShl8,
    /// `tri_addr + 52/56` (`PrimitiveIndex`).
    PrimitiveIndex,
    /// `tri_addr + 60` (a byte per slot: which of the node's vertices are the slot's three;
    /// proven to feed only the addresses of the replaced vertex loads -> `0`). Only with
    /// `VICTORY_NATIVE_RT_NORMALS=1` (`rayquery_lift/normal.rs`), as the two below.
    TriRotationZero,
    /// `(blas_base << 8) + 60` (the BLAS header's dword 15: the vertex scaling and the
    /// constant matrix of the stored space; the host's normal is in the object space -> `0`).
    BlasHeaderZero,
    /// `tri_addr + 12 * vertex` (a `float3`): a vertex of the committed triangle, read only
    /// by the proven geometric-normal block. `role` 0 gives `Pk = 0`, 1 `Pi = t1`, 2
    /// `Pj = t2` with `cross(t1, t2)` the host's normal of the hit (`negate`: its opposite);
    /// three zero vertices where the host has none.
    HitVertex { role: u8, negate: bool },
}

/// Replacement metadata load bound to a specific lifted [`RayLoop`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RayMetaLoad {
    pub loop_idx: usize,
    pub candidate: bool,
    pub kind: RayMetaKind,
}

/// Candidate value injected at the entry of a preserved in-loop any-hit sub-CFG.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum CandidateInput {
    RayT,
    Bary(u8),
    FrontFace,
    /// Immediate scaffolding input, including hit sentinels and dead addresses.
    Constant(u32),
    /// Pre-loop value copied through deleted BVH scaffolding.
    CopyOf(Value),
    /// Index into [`AnyHitInfo::state_vars`] (reads the `Proceed()` loop PHI).
    StateVar(usize),
}

/// Loop-carried user state variable read/updated inside an in-loop any-hit sub-CFG.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AnyHitStateVar {
    pub init: RayInput,
    pub next: Value,
    pub reg: Reg,
}

/// Preserved in-loop any-hit sub-CFG lowered inside `while (q.Proceed())`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AnyHitInfo {
    /// Deleted `opacity_block` whose fallthrough entered `entry_block`.
    pub opacity_block: usize,
    /// First IR block of the preserved any-hit sub-CFG.
    pub entry_block: usize,
    /// Unique exit IR block of the preserved any-hit sub-CFG.
    pub tail_block: usize,
    /// All IR blocks in the preserved any-hit sub-CFG (NOT skipped during lowering).
    pub body_blocks: Vec<usize>,
    /// Trailing commit-select `v_cndmask_b32` instruction indices in `tail_block` to skip.
    pub skipped_tail_insts: Vec<usize>,
    /// Lane-mask `Value` in `tail_block` selecting whether the candidate is accepted.
    pub accept_mask: Value,
    /// When `true`, accept when `accept_mask` is `false`.
    pub accept_invert: bool,
    /// When `true`, also call `rayQuery_Abort(rq)` after `CommitNonOpaqueTriangleHit`.
    pub accept_first_hit: bool,
    /// Deleted-scaffolding values read inside `body_blocks`, mapped to injected DXIL values.
    pub inputs: Vec<(Value, CandidateInput)>,
    /// Deleted-scaffolding `Atom::Lane(v)` predicates provably constant on `reach[entry_block]`.
    pub const_lane_atoms: Vec<(Value, bool)>,
    /// Loop-carried user state variables carried across `Proceed()` iterations.
    pub state_vars: Vec<AnyHitStateVar>,
    /// Candidate BVH metadata `global_load_*` sites inside `body_blocks`.
    pub cand_meta_loads: Vec<(Site, RayMetaKind)>,
}

/// DXR `RayQuery` state field represented by a live-out IR `Value`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum RayOutput {
    /// Committed triangle or instance node pointer: `0` on miss, `1` on triangle hit.
    CommittedStatusTriNode,
    /// `CommittedRayT()` on hit, or pre-loop `t_max` on miss.
    CommittedRayT,
    /// `CommittedTriangleBarycentrics()` component (`0` = U, `1` = V).
    CommittedBary(u8),
    /// `CommittedTriangleFrontFace()` using XDXR's `0xfe` (front) / `0xff` (back) encoding.
    CommittedFrontFace,
    /// `CommittedInstanceIndex()`.
    CommittedInstanceIndex,
    /// `CommittedInstanceID()`.
    CommittedInstanceId,
    /// `CommittedInstanceContributionToHitGroupIndex()`.
    CommittedInstanceContribution,
    /// `CommittedGeometryIndex()`.
    CommittedGeometryIndex,
    /// `CommittedPrimitiveIndex()`.
    CommittedPrimitiveIndex,
    /// `CommittedObjectToWorld3x4()[row][col]`.
    CommittedObjectToWorld(u32, u8),
    /// `CommittedWorldToObject3x4()[row][col]`.
    CommittedWorldToObject(u32, u8),
    /// `FrontBackTrack` minimum front-face hit distance (`f32` bitcast to `i32`).
    FrontBackMinFrontT,
    /// Loop-carried user state variable `idx` from [`RayLoopKind::AnyHit`].
    AnyHitState(usize),
    /// Guest scratch proven dead on every observable lane.
    Zero,
    /// A proven guest watchdog is false after the hardware traversal completes.
    CompletedWatchdog,
    /// Unmodified pre-loop value carried through the loop.
    CopyOf(Value),
}

/// Live-out IR `Value` defined inside a lifted loop and its `RayQuery` source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RayOutputBinding {
    pub value: Value,
    pub output: RayOutput,
    /// Pre-loop value preserved on miss or in lanes where `active_ray` is false.
    pub fallback: Option<Value>,
}

/// Classification of a lifted traversal loop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RayLoopKind {
    /// Pure opaque traversal with no in-loop any-hit handler.
    OpaqueOnly,
    /// `FORCE_NON_OPAQUE` loop tracking `minFrontFaceT` on front faces and committing back faces.
    FrontBackTrack { init_min_front_t: RayInput },
    /// General in-loop any-hit sub-CFG lowered normally inside `while (q.Proceed())`.
    AnyHit(AnyHitInfo),
}

/// A verified XDXR BVH traversal loop ready to be lowered as SM 6.6 `RayQuery`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RayLoop {
    /// Shared `RayQuery` handle group index (loops that feed the same post-loop
    /// `committed_meta_loads` block share one `AllocateRayQuery` handle).
    pub rq_group: usize,
    /// Loop header IR block where `emit_ray_loop` runs.
    pub entry_block: usize,
    /// Canonical post-loop IR block reached after traversal finishes.
    pub exit_block: usize,
    /// Predecessor in `p.blocks[exit_block].preds` whose `self.tail[exit_pred]`
    /// receives the final DXIL block emitted by `emit_ray_loop`.
    pub exit_pred: usize,
    /// Blocks omitted during lowering: deleted BVH scaffolding plus folded pure-jump
    /// exit trampolines (excludes `entry_block` and any preserved [`AnyHitInfo::body_blocks`]).
    pub skipped_blocks: Vec<usize>,
    pub template: RayTemplate,
    pub kind: RayLoopKind,
    /// `s_load_dwordx4` site loading the TLAS descriptor from a table or resource heap.
    pub tlas_load: Site,
    /// Optional per-lane ray-enable mask SGPR (Template B checkerboard/sparse rays).
    pub active_ray_mask: Option<Value>,
    /// World-space ray origin `(x, y, z)` (already shifted by `dir * TMin` by XDXR).
    pub origin: [RayInput; 3],
    /// Optional `TMin` (`None` -> `0.0`, matching XDXR's pre-shifted origin).
    pub t_min: Option<RayInput>,
    /// World-space ray direction `(x, y, z)`.
    pub dir: [RayInput; 3],
    /// Ray `TMax` (`TMax - TMin`).
    pub t_max: RayInput,
    /// 8-bit `InstanceInclusionMask`.
    pub instance_mask: RayInput,
    /// `RAY_FLAG_*` bitmask.
    pub ray_flags: RayInput,
    /// Every live-out IR `Value` defined in the loop, mapped to its `RayQuery` output.
    pub outputs: Vec<RayOutputBinding>,
    /// Post-loop BVH metadata `global_load_*` sites replaced by `COMMITTED_*` queries.
    /// Mask PHIs observed solely after an intervening definition on this path.
    pub dead_exit_masks: Vec<Value>,
    pub shared_entry: Option<(crate::ir::SharedRayEntry, usize)>,
    pub committed_meta_loads: Vec<(Site, RayMetaKind)>,
    /// Original watchdog comparisons whose limit can be zero.
    pub completed_timeouts: Vec<Site>,
    /// LDS stores outside the loop that a live-out of it only addresses or fills (a later
    /// traversal's stack sentinel): the lift is valid only when the plan removes all of them
    /// (`dead_bvh_lds_writes`: no LDS reader left outside the lifted traversals).
    pub stack_stores: Vec<Site>,
    /// The committed node values this loop leaves (triangle and instance node).
    pub post_roots: Vec<Value>,
    /// Values taken, where they join this loop's committed node on the way to a load of the
    /// hit's records, to be another lifted traversal's committed node (or no node): lanes
    /// this traversal did not run for. `Analyzer::run` keeps the loop only if they are.
    pub foreign_nodes: Vec<Value>,
    /// (`VICTORY_NATIVE_RT_NORMALS=1`) As `foreign_nodes`, for an address word of a hit
    /// load behind a join of two traversals' hit code: (the PHI, its incoming value taken
    /// to be the other traversal's). `own_words`: the PHI edges this loop's own analysis
    /// proved. `Analyzer::run` keeps the loop only if every foreign edge is an own edge
    /// of another lifted loop of its query group.
    pub foreign_words: Vec<(Value, Value)>,
    pub own_words: Vec<(Value, Value)>,
}

/// Resolved DXIL `V` operands passed from `Lower` into [`emit_ray_loop`].
pub(crate) struct ResolvedRayInputs {
    /// Pre-allocated `RayQuery` handle (allocated in function entry block for dominance).
    pub rq: RayQuery,
    /// Optional Pass 1 opaque-only (`CULL_NON_OPAQUE`) `RayQuery` handle for two-pass
    /// `tMax` pre-shrink on eligible closest-hit `AnyHit` loops.
    pub rq_opaque: Option<RayQuery>,
    /// Bound `RaytracingAccelerationStructure` SRV handle (`Lower::handle(..., (16, 0))`).
    pub tlas: V,
    /// Per-lane ray-active `i1` predicate when `active_ray_mask` is non-trivial.
    pub active_ray: Option<V>,
    /// Ray origin dwords (`i32` bit patterns of `f32`).
    pub origin: [V; 3],
    /// Optional `t_min` dword (`i32` bit pattern of `f32`); `None` uses `0.0f32`.
    pub t_min: Option<V>,
    /// Ray direction dwords (`i32` bit patterns of `f32`).
    pub dir: [V; 3],
    /// Ray `t_max` dword (`i32` bit pattern of `f32`).
    pub t_max: V,
    /// Dynamic `instance_mask` `i32` (`None` when `rl.instance_mask` is `Const`).
    pub instance_mask: Option<V>,
    /// Dynamic `ray_flags` `i32` (`None` when `rl.ray_flags` is `Const`).
    pub ray_flags: Option<V>,
    /// Constant `constRayFlags` baked into `AllocateRayQuery` for `rq`.
    pub group_const_flags: u32,
    /// Constant `constRayFlags` baked into `AllocateRayQuery` for `rq_opaque` (when two-pass).
    pub group_opaque_const_flags: u32,
    /// Initial `minFrontFaceT` `i32` (`f32` bits) for [`RayLoopKind::FrontBackTrack`].
    pub init_min_front_t: Option<V>,
    /// Initial loop-carried user state values for [`RayLoopKind::AnyHit`].
    pub anyhit_inits: Vec<V>,
    /// DXIL block of [`AnyHitInfo::entry_block`] for [`RayLoopKind::AnyHit`].
    pub anyhit_entry_dxil: Option<usize>,
    /// Pre-loop fallback `i32` values keyed by IR `Value`.
    pub fallbacks: HashMap<Value, V>,
    /// Exact entry registers of lanes bypassing a wave-wide paired trace.
    pub inactive: HashMap<Value, V>,
}

/// Pending `Proceed()` loop blocks/PHIs completed when `Lower` reaches [`AnyHitInfo::tail_block`].
pub(crate) struct PendingAnyHit {
    pub start_blk: usize,
    /// `None` when `SKIP_PROCEDURAL_PRIMITIVES` is constant and `cand_check_blk` was elided.
    pub cand_check_blk: Option<usize>,
    pub anyhit_bridge_blk: usize,
    pub do_commit_blk: usize,
    pub latch_blk: usize,
    pub state_phis: Vec<V>,
    pub latch_phis: Vec<V>,
    pub init_vals: Vec<V>,
}

/// Returns `true` when `rl` is eligible for two-pass `tMax` pre-shrink:
/// a closest-hit `AnyHit` loop with no loop-carried state variables and constant
/// `ray_flags` that do not force or cull opaque/non-opaque geometry.
pub(crate) fn is_two_pass_eligible(rl: &RayLoop) -> bool {
    let RayLoopKind::AnyHit(ah) = &rl.kind else {
        return false;
    };
    if ah.accept_first_hit || !ah.state_vars.is_empty() {
        return false;
    }
    matches!(
        rl.ray_flags,
        RayInput::Const(f)
            if (f
                & (ray_flag::FORCE_OPAQUE
                    | ray_flag::FORCE_NON_OPAQUE
                    | ray_flag::CULL_OPAQUE
                    | ray_flag::CULL_NON_OPAQUE
                    | ray_flag::ACCEPT_FIRST_HIT_AND_END_SEARCH))
                == 0
    )
}

/// Returns `true` when a `FrontBackTrack` loop's static flags are structurally
/// compatible with two pure-opaque zero-exit traces (Pass A: `CULL_BACK`, Pass B: `CULL_FRONT`).
pub(crate) fn is_front_back_two_pass_shape(rl: &RayLoop) -> bool {
    matches!(rl.kind, RayLoopKind::FrontBackTrack { .. })
        && matches!(
            rl.ray_flags,
            RayInput::Const(f)
                if (f & ray_flag::FORCE_NON_OPAQUE) != 0
                    && (f
                        & (ray_flag::FORCE_OPAQUE
                            | ray_flag::ACCEPT_FIRST_HIT_AND_END_SEARCH
                            | ray_flag::CULL_BACK_FACING_TRIANGLES
                            | ray_flag::CULL_FRONT_FACING_TRIANGLES
                            | ray_flag::CULL_OPAQUE
                            | ray_flag::CULL_NON_OPAQUE
                            | ray_flag::SKIP_TRIANGLES))
                        == 0
        )
}

/// Returns `true` when a `FrontBackTrack` loop should be lowered as two pure-opaque
/// zero-exit traces (`VICTORY_NATIVE_RT_FBT_TWOPASS` unset or `1`; [`super::FbtMode`]).
pub(crate) fn is_front_back_two_pass_eligible(rl: &RayLoop) -> bool {
    super::native_rt_fbt_mode() != super::FbtMode::Single && is_front_back_two_pass_shape(rl)
}

/// Whether an eligible `FrontBackTrack` loop checks each trace's committed face and
/// falls back to the candidate loop where it is the wrong one (the default).
pub(crate) fn front_back_checked() -> bool {
    super::native_rt_fbt_mode() == super::FbtMode::Checked
}

/// Constant `constRayFlags` mask for `AllocateRayQuery`. For two-pass pure-opaque
/// `FrontBackTrack`, replaces `FORCE_NON_OPAQUE` with `FORCE_OPAQUE` so hardware
/// traversal runs without `Proceed()` exits; checked, with neither (each trace,
/// the candidate loop of the fallback too, gives its own as a dynamic flag).
pub(crate) fn effective_const_ray_flags(rl: &RayLoop) -> Option<u32> {
    match rl.ray_flags {
        RayInput::Const(f) => Some(if is_front_back_two_pass_eligible(rl) {
            if front_back_checked() {
                f & !ray_flag::FORCE_NON_OPAQUE
            } else {
                (f & !ray_flag::FORCE_NON_OPAQUE) | ray_flag::FORCE_OPAQUE
            }
        } else {
            f
        }),
        _ => None,
    }
}

/// Output of [`emit_ray_loop`].
pub(crate) struct RayLoopEmission {
    pub tail: usize,
    pub outs: Vec<(Value, V)>,
    pub pending_anyhit: Option<PendingAnyHit>,
}

// ---------------------------------------------------------------------------
// Analysis pass
// ---------------------------------------------------------------------------

/// Definition site of an SSA `Value`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Def {
    Input(Reg),
    Phi(usize, usize),
    Inst(usize, usize),
}

struct Analyzer<'a> {
    p: &'a Program,
    st: &'a Structured,
    res: &'a Resources,
    scalar: &'a HashMap<Site, Address>,
    order: Vec<usize>,
    rpo: Vec<usize>,
    idom: Vec<usize>,
    defs: Vec<Option<Def>>,
    /// Direct instruction/phi users of each `Value`.
    uses: Vec<Vec<(usize, Option<usize>)>>,
    /// `Resources::bvh` indexed by `Site`.
    bvh_nodes: HashMap<Site, BvhNodes>,
    /// `Resources::descriptors` indexed by `Site`.
    descriptors: HashMap<Site, &'a Source>,
    // A single non-reentrant query. Only its post-exit paths read native
    // metadata; all other paths keep the original guest load.
    post_path: Option<(usize, usize, HashSet<usize>)>,
    /// The traversals lifted with the one looked at, and the blocks that are then not there
    /// (theirs, and what only their versions' software sides reach), where it is looked at
    /// on its own with them ([`isolated_ray_loop_set`]): for the step-count rules
    /// (`watchdog.rs`), which otherwise follow a count through every later block.
    with_lifted: (Vec<RayLoop>, HashSet<usize>),
    /// Accept a live-out whose post-loop uses only build the address or data of LDS stores
    /// (`stack_store_use`); the stores found are kept in `stack_stores` for the loop.
    stack_stores_ok: bool,
    stack_stores: std::cell::RefCell<Vec<Site>>,
    /// The first two dwords (0, 1) of every candidate loop's top-level descriptor load.
    tlas_words: std::cell::RefCell<HashMap<Value, u8>>,
    /// Set while the uses of a committed node after its loop are looked at, all loops
    /// together ([`Analyzer::tlas_word`]).
    any_tlas: std::cell::Cell<bool>,
    /// [`RayLoop::post_roots`] and [`RayLoop::foreign_nodes`] of the loop being looked at.
    post_roots: std::cell::RefCell<Vec<Value>>,
    foreign_nodes: std::cell::RefCell<Vec<Value>>,
    foreign_words: std::cell::RefCell<Vec<(Value, Value)>>,
    own_words: std::cell::RefCell<Vec<(Value, Value)>>,
    /// Whether foreign words are taken at all (as `foreign_ok`).
    words_ok: std::cell::Cell<bool>,
    /// Whether foreign nodes are taken at all (not on the second try, after one was not
    /// what it was taken for).
    foreign_ok: std::cell::Cell<bool>,
    /// `VICTORY_NATIVE_RT_NORMALS=1`: the geometric-normal block after a traversal is a
    /// shape (`normal.rs`); `normal_flip` (`VICTORY_NATIVE_RT_NORMAL_FLIP=1`) turns the
    /// supplied normal over.
    normals: bool,
    normal_flip: bool,
}

/// Finds all verified XDXR BVH traversal loops in `p` that can be safely lifted
/// to SM 6.6 `RayQuery`.
pub(crate) fn find_ray_loops(
    p: &Program,
    structured: &Structured,
    res: &Resources,
    scalar: &HashMap<Site, Address>,
    stack_stores: bool,
) -> Vec<RayLoop> {
    if res.bvh.is_empty() || p.blocks.is_empty() {
        return Vec::new();
    }
    let mut a = Analyzer::new(p, structured, res, scalar);
    a.stack_stores_ok = stack_stores;
    a.run()
}

pub(crate) fn isolated_ray_loops(
    p: &Program,
    st: &Structured,
    res: &Resources,
    scalar: &HashMap<Site, Address>,
    mut admit: impl FnMut(Vec<RayLoop>) -> bool,
) {
    let mut a = Analyzer::new(p, st, res, scalar);
    for (h, nodes, sites) in a.candidates().into_iter().rev() {
        let Some((exit, pred, _)) = a.canonical_exit(&nodes) else {
            continue;
        };
        let mut path = HashSet::new();
        let mut work = vec![exit];
        while let Some(b) = work.pop() {
            if path.insert(b) {
                work.extend(p.blocks[b].exit.successors())
            }
        }
        if !path.is_disjoint(&nodes) {
            continue;
        }

        a.post_path = Some((exit, pred, path));
        if let Some(r) = a.analyze_loop(
            h,
            &nodes,
            &sites,
            &[],
            &HashSet::new(),
            &HashMap::new(),
            &HashSet::new(),
        ) && admit(vec![r])
        {
            break;
        }
    }
}

/// Every traversal that is taken when looked at on its own (as [`isolated_ray_loops`] does:
/// everything else software), in the candidates' order, each as query group 0 and `false`.
/// Then, `true`: those taken only with all of the first kind lifted (their blocks gone, as in
/// [`Analyzer::run`]'s later passes: a register one traversal leaves and a later one only
/// uses as scratch). Such a one may be lifted only together with every one of the first kind.
pub(crate) fn isolated_ray_loop_set(
    p: &Program,
    st: &Structured,
    res: &Resources,
    scalar: &HashMap<Site, Address>,
) -> Vec<(RayLoop, bool)> {
    let candidates = Analyzer::new(p, st, res, scalar).candidates();
    let look = |k: usize, lifted: &[RayLoop]| -> Option<RayLoop> {
        let (h, nodes, sites) = &candidates[k];
        // (a fresh analysis each: nothing one traversal's left behind is used for another)
        let mut a = Analyzer::new(p, st, res, scalar);
        let (exit, pred, _) = a.canonical_exit(nodes)?;
        let mut path = HashSet::new();
        let mut work = vec![exit];
        while let Some(b) = work.pop() {
            if path.insert(b) {
                work.extend(p.blocks[b].exit.successors())
            }
        }
        if !path.is_disjoint(nodes) {
            return None;
        }
        a.post_path = Some((exit, pred, path));
        let mut claimed = HashSet::new();
        let mut committed = HashMap::new();
        let mut cand = HashSet::new();
        for (g, rl) in lifted.iter().enumerate() {
            claimed.insert(rl.entry_block);
            claimed.extend(rl.skipped_blocks.iter().copied());
            if let RayLoopKind::AnyHit(ah) = &rl.kind {
                claimed.extend(ah.body_blocks.iter().copied());
                cand.extend(ah.cand_meta_loads.iter().map(|&(s, _)| s));
            }
            for &(s, kind) in &rl.committed_meta_loads {
                committed.insert(s, (kind, g));
            }
        }
        // The software copies of those traversals' versions run in no wave that lifts one:
        // lifted together their guards all decide alike (`LiftPlan::admit_impl`, which takes
        // several shared-form versions on no other terms). What only a guard's software side
        // reaches is not there either.
        let mut gone: HashSet<usize> = HashSet::new();
        let fast: Vec<(usize, usize)> = lifted
            .iter()
            .filter_map(|rl| {
                let (guard, pre) = rl.shared_entry?;
                guard.fast_edges(p, pre, rl.entry_block)
            })
            .flatten()
            .collect();
        if !fast.is_empty() {
            let mut reached = HashSet::new();
            let mut work = vec![0];
            while let Some(b) = work.pop() {
                if reached.insert(b) {
                    match fast.iter().find(|e| e.0 == b) {
                        Some(&(_, next)) => work.push(next),
                        None => work.extend(p.blocks[b].exit.successors()),
                    }
                }
            }
            gone.extend((0..p.blocks.len()).filter(|b| !reached.contains(b)));
        }
        claimed.extend(gone.iter().copied());
        if nodes.iter().any(|b| claimed.contains(b)) {
            return None;
        }
        // (an AnyHit traversal's own code stays: only headers and removed scaffolding)
        for rl in lifted {
            gone.insert(rl.entry_block);
            gone.extend(rl.skipped_blocks.iter().copied());
        }
        a.with_lifted = (lifted.to_vec(), gone);
        let rl = a.analyze_loop(*h, nodes, sites, lifted, &claimed, &committed, &cand)?;
        let clash = claimed.contains(&rl.entry_block)
            || rl.skipped_blocks.iter().any(|b| claimed.contains(b))
            || rl.committed_meta_loads.iter().any(|(s, _)| committed.contains_key(s) || cand.contains(s))
            || matches!(&rl.kind, RayLoopKind::AnyHit(ah)
                if ah.body_blocks.iter().any(|b| claimed.contains(b))
                    || ah.cand_meta_loads.iter().any(|(s, _)| committed.contains_key(s) || cand.contains(s)));
        (!clash).then_some(rl)
    };
    let alone: Vec<Option<RayLoop>> = (0..candidates.len()).map(|k| look(k, &[])).collect();
    let mut first: Vec<RayLoop> = alone.iter().flatten().cloned().collect();
    for (g, rl) in first.iter_mut().enumerate() {
        rl.rq_group = g;
    }
    alone
        .into_iter()
        .enumerate()
        .filter_map(|(k, rl)| match rl {
            Some(rl) => Some((rl, false)),
            None if first.is_empty() => None,
            None => look(k, &first).map(|rl| (rl, true)),
        })
        .collect()
}

impl<'a> Analyzer<'a> {
    fn new(
        p: &'a Program,
        st: &'a Structured,
        res: &'a Resources,
        scalar: &'a HashMap<Site, Address>,
    ) -> Self {
        let n = p.blocks.len();
        let order = reverse_postorder(&p.blocks);
        let mut rpo = vec![usize::MAX; n];
        for (i, &b) in order.iter().enumerate() {
            rpo[b] = i;
        }
        let idom = idoms(&p.blocks, &order, &rpo);

        let mut max_val = 0usize;
        for &(_, v) in &p.inputs {
            max_val = max_val.max(v.0 as usize + 1);
        }
        for blk in &p.blocks {
            for phi in &blk.phis {
                max_val = max_val.max(phi.value.0 as usize + 1);
            }
            for inst in &blk.insts {
                for &(_, v) in &inst.writes {
                    max_val = max_val.max(v.0 as usize + 1);
                }
            }
        }
        let mut defs = vec![None; max_val];
        let mut uses: Vec<Vec<(usize, Option<usize>)>> = vec![Vec::new(); max_val];
        for &(r, v) in &p.inputs {
            defs[v.0 as usize] = Some(Def::Input(r));
        }
        for (b, blk) in p.blocks.iter().enumerate() {
            for (pi, phi) in blk.phis.iter().enumerate() {
                defs[phi.value.0 as usize] = Some(Def::Phi(b, pi));
                for &arg in &phi.args {
                    if let Some(u) = uses.get_mut(arg.0 as usize) {
                        u.push((b, None));
                    }
                }
            }
            for (i, inst) in blk.insts.iter().enumerate() {
                for &(_, v) in &inst.writes {
                    defs[v.0 as usize] = Some(Def::Inst(b, i));
                }
                for &(_, v) in &inst.reads {
                    if let Some(u) = uses.get_mut(v.0 as usize) {
                        u.push((b, Some(i)));
                    }
                }
            }
        }

        let bvh_nodes = res.bvh.iter().copied().collect();
        let descriptors = res
            .descriptors
            .iter()
            .map(|d| (d.site, &d.source))
            .collect();

        Analyzer {
            p,
            st,
            res,
            scalar,
            order,
            rpo,
            idom,
            defs,
            uses,
            bvh_nodes,
            descriptors,
            post_path: None,
            with_lifted: (Vec::new(), HashSet::new()),
            stack_stores_ok: false,
            stack_stores: std::cell::RefCell::new(Vec::new()),
            tlas_words: std::cell::RefCell::new(HashMap::new()),
            any_tlas: std::cell::Cell::new(false),
            post_roots: std::cell::RefCell::new(Vec::new()),
            foreign_nodes: std::cell::RefCell::new(Vec::new()),
            foreign_words: std::cell::RefCell::new(Vec::new()),
            own_words: std::cell::RefCell::new(Vec::new()),
            words_ok: std::cell::Cell::new(true),
            foreign_ok: std::cell::Cell::new(true),
            normals: super::native_rt_normals(),
            normal_flip: super::native_rt_normal_flip(),
        }
    }

    /// Fast, budget-safe conjunction satisfiability check: catches syntactic `(b, true) && (b, false)`
    /// contradictions and pairwise disjointness before calling full `st.bools.meet` (which returns
    /// `true` if its 64K split budget expires across many large BDDs).
    fn bools_meet(&self, all: &[(Bool, bool)]) -> bool {
        for (i, &(a, ha)) in all.iter().enumerate() {
            if a == Bool::FALSE && ha || a == Bool::TRUE && !ha {
                return false;
            }
            for &(b, hb) in &all[i + 1..] {
                if a == b && ha != hb {
                    return false;
                }
            }
        }
        if all.len() > 2 {
            for (i, &p1) in all.iter().enumerate() {
                for &p2 in &all[i + 1..] {
                    if !self.st.bools.meet(&[p1, p2]) {
                        return false;
                    }
                }
            }
        }
        self.st.bools.meet(all)
    }

    /// Returns `base` extended with the per-lane conditions holding on CFG edge `pred -> succ`.
    fn edge_facts(&self, pred: usize, succ: usize, base: &[(Bool, bool)]) -> Vec<(Bool, bool)> {
        let mut nf = base.to_vec();
        let pr = self.st.reach[pred];
        if pr != Bool::TRUE && !nf.contains(&(pr, true)) {
            nf.push((pr, true));
        }
        if !self.st.wide.contains(&pred)
            && let LaneExit::Branch {
                when,
                taken,
                not_taken,
            } = self.st.exits[pred]
        {
            if taken == succ && not_taken != succ {
                if when != Bool::TRUE && !nf.contains(&(when, true)) {
                    nf.push((when, true));
                }
            } else if not_taken == succ
                && taken != succ
                && when != Bool::FALSE
                && !nf.contains(&(when, false))
            {
                nf.push((when, false));
            }
        }
        nf
    }

    fn dominates(&self, a: usize, mut b: usize) -> bool {
        if self.idom[a] == usize::MAX || self.idom[b] == usize::MAX {
            return false;
        }
        let entry = self.order[0];
        while b != a {
            if b == entry {
                return false;
            }
            let d = self.idom[b];
            if d == usize::MAX || d == b {
                return false;
            }
            b = d;
        }
        true
    }

    fn def_block(&self, v: Value) -> Option<usize> {
        match self.defs.get(v.0 as usize).copied().flatten()? {
            Def::Input(_) => Some(self.order[0]),
            Def::Phi(b, _) | Def::Inst(b, _) => Some(b),
        }
    }

    fn def_inst(&self, v: Value) -> Option<(Site, &'a Inst)> {
        match self.defs.get(v.0 as usize).copied().flatten()? {
            Def::Inst(b, i) => Some(((b, i), &self.p.blocks[b].insts[i])),
            _ => None,
        }
    }

    /// `VICTORY_WAVE_WHY`: a value as `%<n> <reg> (<offset> <instruction>)`.
    fn describe(&self, v: Value) -> String {
        let reg = self.value_reg(v).map_or_else(|| "?".into(), |r| format!("{r:?}"));
        match self.defs.get(v.0 as usize).copied().flatten() {
            Some(Def::Inst(b, i)) => {
                let inst = &self.p.blocks[b].insts[i];
                format!("%{} {reg} ({:#x} {})", v.0, inst.machine.offset, inst.machine.text(self.p.wave64))
            }
            Some(Def::Phi(b, _)) => format!("%{} {reg} (phi in B{b}@{:#x})", v.0, self.p.blocks[b].offset),
            Some(Def::Input(_)) => format!("%{} {reg} (input)", v.0),
            None => format!("%{}", v.0),
        }
    }

    fn candidates(&self) -> Vec<(usize, HashSet<usize>, Vec<Site>)> {
        // 1. Collect natural loops keyed by header from dominator back-edges.
        let mut by_header: HashMap<usize, HashSet<usize>> = HashMap::new();
        for &u in &self.order {
            for h in self.p.blocks[u].exit.successors() {
                if self.dominates(h, u) {
                    let entry = by_header.entry(h).or_default();
                    entry.insert(h);
                    if entry.insert(u) {
                        let mut work = vec![u];
                        while let Some(x) = work.pop() {
                            if x == h {
                                continue;
                            }
                            for &pred in &self.p.blocks[x].preds {
                                if self.rpo[pred] != usize::MAX && entry.insert(pred) {
                                    work.push(pred);
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2. Find BVH sites inside each natural loop.
        let bvh_sites: Vec<Site> = self.res.bvh.iter().map(|&(s, _)| s).collect();
        let mut candidates: Vec<(usize, HashSet<usize>, Vec<Site>)> = Vec::new();
        for (h, nodes) in by_header {
            let bvhs: Vec<Site> = bvh_sites
                .iter()
                .copied()
                .filter(|&(b, _)| nodes.contains(&b))
                .collect();
            if bvhs.len() == 1 || bvhs.len() == 2 {
                candidates.push((h, nodes, bvhs));
            }
        }
        candidates.sort_by_key(|(h, _, _)| self.rpo[*h]);

        // Keep only outermost BVH loops (collapsing Template B's inner BLAS loop into its outer TLAS loop).
        let outer: Vec<(usize, HashSet<usize>, Vec<Site>)> = candidates
            .iter()
            .filter(|(h, nodes, _)| {
                !candidates
                    .iter()
                    .any(|(h2, n2, _)| h2 != h && nodes.is_subset(n2))
            })
            .cloned()
            .collect();

        outer
    }

    fn native_edge(&self, block: usize, pred: usize) -> bool {
        self.post_path
            .as_ref()
            .is_none_or(|(exit, kept, reachable)| {
                !reachable.contains(&block)
                    || (*exit == block && *kept == pred)
                    || reachable.contains(&pred)
            })
    }

    fn run(&self) -> Vec<RayLoop> {
        let outer = self.candidates();
        if std::env::var_os("VICTORY_WAVE_WHY").is_some() {
            let list: Vec<String> = outer
                .iter()
                .map(|(h, nodes, bvhs)| format!("B{h}@{:#x} ({} blocks, {} sites)", self.p.blocks[*h].offset, nodes.len(), bvhs.len()))
                .collect();
            eprintln!("RayQuery recognizer: candidates [{}] [{}]", list.join(", "), super::lower::rt_label());
        }
        let mut lifted: Vec<RayLoop> = Vec::new();
        let mut claimed: HashSet<usize> = HashSet::new();
        // Post-loop committed metadata load sites -> `(kind, rq_group)`.
        // Loops that feed the same post-loop VBuffer extraction block (e.g. Near + Far branches
        // of the same HLSL `RayQuery`) share one `rq_group` and one `AllocateRayQuery` handle.
        let mut claimed_committed_meta: HashMap<Site, (RayMetaKind, usize)> = HashMap::new();
        let mut claimed_cand_meta: HashSet<Site> = HashSet::new();
        let mut next_rq_group: usize = 0;
        // Fixed-point pass in reverse RPO order: lifting a later loop removes its internal
        // scratch VGPR uses from earlier loops' live-out sets (e.g. Near + Far shadow traces).
        let mut remaining: Vec<(usize, HashSet<usize>, Vec<Site>)> =
            outer.into_iter().rev().collect();
        loop {
            let mut progressed = false;
            let known = self.tlas_words.borrow().len();
            let mut next_remaining = Vec::new();
            for (header, nodes, bvhs) in remaining {
                if nodes.iter().any(|b| claimed.contains(b)) {
                    why(None::<()>, || format!("loop B{header}@{:#x}: has blocks of a lifted loop: dropped", self.p.blocks[header].offset));
                    continue;
                }
                if let Some(mut rl) = self.analyze_loop(
                    header,
                    &nodes,
                    &bvhs,
                    &lifted,
                    &claimed,
                    &claimed_committed_meta,
                    &claimed_cand_meta,
                ) {
                    if rl.skipped_blocks.iter().any(|b| claimed.contains(b))
                        || claimed.contains(&rl.entry_block)
                    {
                        why(None::<()>, || format!("loop B{header}@{:#x}: removes blocks of a lifted loop: dropped", self.p.blocks[header].offset));
                        continue;
                    }
                    // Reject if any candidate load collides, or if any committed load collides
                    // with a DIFFERENT `RayMetaKind` or with a candidate load.
                    let cand_clash = matches!(&rl.kind, RayLoopKind::AnyHit(ah) if ah
                        .cand_meta_loads
                        .iter()
                        .any(|&(s, _)| claimed_cand_meta.contains(&s) || claimed_committed_meta.contains_key(&s)));
                    if cand_clash {
                        why(None::<()>, || format!("loop B{header}@{:#x}: its AnyHit loads are another lifted loop's: dropped", self.p.blocks[header].offset));
                        continue;
                    }
                    let mut shared_groups: Vec<usize> = Vec::new();
                    let mut kind_clash = false;
                    for &(s, kind) in &rl.committed_meta_loads {
                        if claimed_cand_meta.contains(&s) {
                            kind_clash = true;
                            break;
                        }
                        if let Some(&(prev_kind, prev_grp)) = claimed_committed_meta.get(&s) {
                            if prev_kind != kind {
                                kind_clash = true;
                                break;
                            }
                            if !shared_groups.contains(&prev_grp) {
                                shared_groups.push(prev_grp);
                            }
                        }
                    }
                    if kind_clash {
                        why(None::<()>, || format!("loop B{header}@{:#x}: a hit load shared with a lifted loop reads another field: dropped", self.p.blocks[header].offset));
                        continue;
                    }
                    let grp = if let Some(&first_grp) = shared_groups.first() {
                        // Merge all colliding groups into `first_grp`.
                        for &other_grp in &shared_groups[1..] {
                            for prev_rl in &mut lifted {
                                if prev_rl.rq_group == other_grp {
                                    prev_rl.rq_group = first_grp;
                                }
                            }
                            for (_, g) in claimed_committed_meta.values_mut() {
                                if *g == other_grp {
                                    *g = first_grp;
                                }
                            }
                        }
                        first_grp
                    } else {
                        let g = next_rq_group;
                        next_rq_group += 1;
                        g
                    };
                    rl.rq_group = grp;
                    claimed.insert(rl.entry_block);
                    claimed.extend(rl.skipped_blocks.iter().copied());
                    if let RayLoopKind::AnyHit(ah) = &rl.kind {
                        claimed.extend(ah.body_blocks.iter().copied());
                        claimed_cand_meta.extend(ah.cand_meta_loads.iter().map(|&(s, _)| s));
                    }
                    for &(s, kind) in &rl.committed_meta_loads {
                        claimed_committed_meta.insert(s, (kind, grp));
                    }
                    why(None::<()>, || format!("loop B{header}@{:#x}: lifted", self.p.blocks[header].offset));
                    lifted.push(rl);
                    progressed = true;
                } else {
                    next_remaining.push((header, nodes, bvhs));
                }
            }
            remaining = next_remaining;
            // (A loop that reads its hit behind a later loop's needs that loop's
            // descriptor known: once more when this pass found new ones.)
            progressed |= self.tlas_words.borrow().len() != known;
            if !progressed || remaining.is_empty() {
                break;
            }
        }
        // An address word taken for another traversal's has to be one that a lifted loop of
        // the same query handle proved its own; else once more without those.
        if lifted.iter().any(|rl| {
            rl.foreign_words.iter().any(|edge| {
                !lifted.iter().any(|o| {
                    o.rq_group == rl.rq_group && o.entry_block != rl.entry_block && o.own_words.contains(edge)
                })
            })
        }) {
            if std::env::var_os("VICTORY_WAVE_WHY").is_some() {
                eprintln!(
                    "RayQuery recognizer: an address word joined behind a loop is not another lifted traversal's: once more without [{}]",
                    super::lower::rt_label()
                );
            }
            self.words_ok.set(false);
            let strict = self.run();
            self.words_ok.set(true);
            return strict;
        }
        // A node taken for another traversal's has to be one of a lifted loop that answers
        // the same loads (one query handle); else everything once more without such guesses.
        if lifted.iter().any(|rl| {
            rl.foreign_nodes.iter().any(|&f| {
                let roots: HashSet<Value> = lifted
                    .iter()
                    .filter(|o| o.rq_group == rl.rq_group && o.entry_block != rl.entry_block)
                    .flat_map(|o| o.post_roots.iter().copied())
                    .collect();
                !self.committed_elsewhere(f, &roots, &mut HashSet::new(), 0)
            })
        }) {
            if std::env::var_os("VICTORY_WAVE_WHY").is_some() {
                eprintln!(
                    "RayQuery recognizer: a node joined behind a loop is not another lifted traversal's: once more without [{}]",
                    super::lower::rt_label()
                );
            }
            self.foreign_ok.set(false);
            let strict = self.run();
            self.foreign_ok.set(true);
            return strict;
        }
        lifted.sort_by_key(|rl| self.rpo[rl.entry_block]);
        // Coalesce non-interfering `rq_group`s with identical constant ray flags onto a single
        // `AllocateRayQuery` handle so multi-loop shaders (`020`/`018` with 6 disjoint loops)
        // don't spill 6 concurrent traversal structs into VGPRs/scratch.
        self.coalesce_ray_query_groups(&mut lifted);
        // Renumber `rq_group` densely `0..num_groups`.
        let mut group_remap: HashMap<usize, usize> = HashMap::new();
        for rl in &mut lifted {
            let next_id = group_remap.len();
            rl.rq_group = *group_remap.entry(rl.rq_group).or_insert(next_id);
        }
        lifted
    }

    fn coalesce_ray_query_groups(&self, lifted: &mut [RayLoop]) {
        if lifted.len() <= 1 {
            return;
        }
        // Group loop indices by current `rq_group`, preserving RPO order.
        let mut group_ids: Vec<usize> = Vec::new();
        let mut group_loops: HashMap<usize, Vec<usize>> = HashMap::new();
        for (i, rl) in lifted.iter().enumerate() {
            if !group_loops.contains_key(&rl.rq_group) {
                group_ids.push(rl.rq_group);
            }
            group_loops.entry(rl.rq_group).or_default().push(i);
        }
        if group_ids.len() <= 1 {
            return;
        }

        // Exact per-group constant flag mask and CFG live/body block sets.
        struct GroupInfo {
            id: usize,
            const_flags: Option<u32>,
            two_pass: bool,
            defs: HashSet<usize>,
            live: HashSet<usize>,
        }
        let mut infos: Vec<GroupInfo> = Vec::with_capacity(group_ids.len());
        for &gid in &group_ids {
            let mut const_flags: Option<u32> = None;
            let mut mixed_flags = false;
            let mut two_pass = true;
            let mut defs: HashSet<usize> = HashSet::new();
            let mut live: HashSet<usize> = HashSet::new();
            let mut work: Vec<usize> = Vec::new();
            for &idx in &group_loops[&gid] {
                let rl = &lifted[idx];
                two_pass &= is_two_pass_eligible(rl);
                match effective_const_ray_flags(rl) {
                    Some(f) => match const_flags {
                        Some(prev) if prev != f => mixed_flags = true,
                        None => const_flags = Some(f),
                        _ => {}
                    },
                    None => mixed_flags = true,
                }
                defs.insert(rl.entry_block);
                live.insert(rl.entry_block);
                live.extend(rl.skipped_blocks.iter().copied());
                if let RayLoopKind::AnyHit(ah) = &rl.kind {
                    live.extend(ah.body_blocks.iter().copied());
                }
                for &(site, _) in &rl.committed_meta_loads {
                    if live.insert(site.0) {
                        work.push(site.0);
                    }
                }
            }
            // Forward-reachable blocks from `defs`: keeps backward liveness restricted to
            // paths that can execute after this group's trace, preventing spurious
            // interference via pre-loop bypass edges.
            let mut fwd_reach: HashSet<usize> = defs.clone();
            let mut fwd_work: Vec<usize> = defs.iter().copied().collect();
            while let Some(b) = fwd_work.pop() {
                for succ in self.p.blocks[b].exit.successors() {
                    if fwd_reach.insert(succ) {
                        fwd_work.push(succ);
                    }
                }
            }
            // Backward dataflow from post-loop committed metadata loads back to `defs`.
            while let Some(b) = work.pop() {
                for &pred in &self.p.blocks[b].preds {
                    if defs.contains(&pred) || !fwd_reach.contains(&pred) {
                        continue;
                    }
                    if live.insert(pred) {
                        work.push(pred);
                    }
                }
            }
            infos.push(GroupInfo {
                id: gid,
                const_flags: if mixed_flags { None } else { const_flags },
                two_pass,
                defs,
                live,
            });
        }

        // Greedy interference-free merging of groups sharing the exact same constant `ray_flags`
        // and two-pass eligibility.
        let mut merged: Vec<GroupInfo> = Vec::new();
        let mut remap: HashMap<usize, usize> = HashMap::new();
        for g in infos {
            let mut target_idx: Option<usize> = None;
            if let Some(cf) = g.const_flags {
                for (mi, m) in merged.iter().enumerate() {
                    if m.const_flags != Some(cf) || m.two_pass != g.two_pass {
                        continue;
                    }
                    let clash = g.defs.iter().any(|b| m.live.contains(b))
                        || m.defs.iter().any(|b| g.live.contains(b));
                    if !clash {
                        target_idx = Some(mi);
                        break;
                    }
                }
            }
            if let Some(mi) = target_idx {
                let target_id = merged[mi].id;
                merged[mi].defs.extend(g.defs);
                merged[mi].live.extend(g.live);
                remap.insert(g.id, target_id);
            } else {
                remap.insert(g.id, g.id);
                merged.push(g);
            }
        }
        for rl in lifted.iter_mut() {
            if let Some(&new_g) = remap.get(&rl.rq_group) {
                rl.rq_group = new_g;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn analyze_loop(
        &self,
        entry_block: usize,
        nodes: &HashSet<usize>,
        bvhs: &[Site],
        lifted: &[RayLoop],
        lifted_blocks: &HashSet<usize>,
        claimed_committed_meta: &HashMap<Site, (RayMetaKind, usize)>,
        claimed_cand_meta: &HashSet<Site>,
    ) -> Option<RayLoop> {
        self.stack_stores.borrow_mut().clear();
        self.post_roots.borrow_mut().clear();
        self.foreign_nodes.borrow_mut().clear();
        self.foreign_words.borrow_mut().clear();
        self.own_words.borrow_mut().clear();
        // 1. Determine template and primary (world-space) vs triangle-testing BVH site.
        let at = self.p.blocks[entry_block].offset;
        let w = |step: &'static str| move || format!("loop B{entry_block}@{at:#x}: {step}");
        let (template, primary_bvh, tri_bvh) =
            why(self.classify_template(nodes, bvhs), w("not a Bvh64 / shared-TLAS template"))?;
        if template == RayTemplate::Bvh64 {
            // Follow every path up to its *first* intersection. EXEC changes
            // after that point belong to traversal; an earlier gate additionally
            // masks the original rays, even across intermediate setup blocks.
            let mut seen = HashSet::new();
            let mut pending = vec![entry_block];
            while let Some(b) = pending.pop() {
                if !nodes.contains(&b) || !seen.insert(b) {
                    continue;
                }
                let bb = &self.p.blocks[b];
                let first = bb.insts.iter().position(|i| {
                    matches!(
                        i.name(),
                        "image_bvh64_intersect_ray" | "image_bvh_intersect_ray"
                    )
                });
                if bb.insts[..first.unwrap_or(bb.insts.len())]
                    .iter()
                    .any(|i| i.write(Reg::S(EXEC)).is_some() || i.write(Reg::S(EXEC + 1)).is_some())
                {
                    return why(None, || {
                        format!("loop B{entry_block}@{at:#x}: Bvh64 EXEC written before the first intersection in B{b}@{:#x}", bb.offset)
                    });
                }
                if first.is_none() {
                    pending.extend(bb.exit.successors());
                }
            }
        }

        // 2. Fold pure-jump exit trampolines to verify a single canonical exit block.
        let (exit_block, exit_pred, folded_tramps) =
            why(self.canonical_exit(nodes), w("no single canonical exit"))?;
        let mut loop_all = nodes.clone();
        loop_all.extend(folded_tramps.iter().copied());

        // 3. Reject forbidden side effects anywhere in `nodes`.
        why(self.has_no_forbidden_side_effects(nodes).then_some(()), w("store/atomic/barrier/end inside the loop"))?;

        // 4. Trace TLAS descriptor load (`s_load_dwordx4` from Table/ResourceHeap); keep guest root loads and all branches that observe them.
        let tlas_load = why(
            self.find_tlas_load(template, primary_bvh, nodes, entry_block),
            w("no unique TLAS descriptor load"),
        )?;
        let tlas_base = self.p.blocks[tlas_load.0].insts[tlas_load.1]
            .writes
            .first()?
            .1;
        {
            let mut words = self.tlas_words.borrow_mut();
            for (k, w) in self.p.blocks[tlas_load.0].insts[tlas_load.1].writes.iter().take(2).enumerate() {
                words.insert(w.1, k as u8);
            }
        }

        // 5. Extract world-space ray inputs (origin, dir, t_max) and optional per-lane active mask.
        let shared_entry = if template == RayTemplate::Bvh32SharedTlas
            && !self.p.wave64
            && self.p.blocks[entry_block]
                .insts
                .iter()
                .any(|i| i.name() == "s_and_saveexec_b32")
            && primary_bvh.0 != entry_block
        {
            Some(why(self.shared_entry(entry_block, nodes, primary_bvh), w("shared-TLAS entry guard not recognized"))?)
        } else {
            None
        };
        let (origin, dir, t_max, extent_val) = why(
            self.extract_ray_vectors(template, primary_bvh, nodes, entry_block),
            w("ray origin/direction/tmax not loop-invariant pre-loop values"),
        )?;
        let active_ray_mask = why(
            self.extract_active_ray_mask(template, nodes, entry_block),
            w("active-ray mask not resolved"),
        )?;

        // 6. Locate triangle-hit commit site (pure opaque, FrontBackTrack, or AnyHit sub-CFG).
        let tri_hit = why(
            self.find_triangle_hit(tlas_base, template, tri_bvh, extent_val, t_max, nodes, entry_block),
            w("triangle-hit commit not recognized"),
        )?;

        // Verify no buffer/image fetches occur outside preserved any-hit blocks.
        let anyhit_set: HashSet<usize> = match &tri_hit.mode {
            HitMode::AnyHit(ah) => ah.body_blocks.iter().copied().collect(),
            _ => HashSet::new(),
        };
        why(
            self.has_no_scaffolding_fetches(nodes, &anyhit_set).then_some(()),
            w("buffer/image fetch inside the traversal outside an AnyHit body"),
        )?;

        // 7. Extract `RayFlags` + `InstanceMask`.
        let ray_flags = why(
            self.extract_ray_flags(nodes, &tri_hit, entry_block, primary_bvh, tri_bvh),
            w("ray flags not recognized"),
        )?;
        let instance_mask = if let Some((guard, _, bit)) = shared_entry {
            why(self.shared_filter(entry_block, tri_bvh, nodes, guard, bit), w("shared-TLAS instance filter not recognized"))?
        } else {
            why(self.extract_instance_mask(template, nodes, entry_block), w("instance mask not recognized"))?
        };

        // Closest-hit `AnyHit` loops with `FORCE_NON_OPAQUE` (or dynamic flags) exit hardware
        // traversal on every opaque triangle (`020`/`018`/`024` L0..2), which trails the inline
        // BVH loop on RDNA 4; non-`FORCE_NON_OPAQUE` closest-hit `AnyHit` loops (`003`, `015`,
        // `062`, `024` L3) beat SW-RT by 2.8x-5.5x on native DXR. Both are lifted by default
        // (a loop left in software answers "nothing hit" under native RT: the title's own
        // BVH is not built); `VICTORY_NATIVE_RT_ANYHIT=0` keeps the first kind software.
        let is_force_non_opaque = !matches!(
            ray_flags,
            RayInput::Const(f) if (f & ray_flag::FORCE_NON_OPAQUE) == 0
        );
        if matches!(&tri_hit.mode, HitMode::AnyHit(ah) if !ah.accept_first_hit)
            && is_force_non_opaque
            && !super::native_rt_anyhit()
        {
            return why(None, w("AnyHit loop with FORCE_NON_OPAQUE/dynamic flags kept software (VICTORY_NATIVE_RT_ANYHIT=0)"));
        }

        // For FrontBackTrack, `RAY_FLAG_FORCE_NON_OPAQUE` must be set.
        if matches!(tri_hit.mode, HitMode::FrontBackTrack { .. })
            && !matches!(ray_flags, RayInput::Const(f) if (f & ray_flag::FORCE_NON_OPAQUE) != 0)
        {
            return why(None, w("front/back tracking without constant FORCE_NON_OPAQUE"));
        }

        // 8. Compute true live-outs outside `loop_all`, classify every single one, and collect
        //    any verified post-loop committed BVH metadata loads.
        let (outputs, committed_meta_loads, dead_exit_masks) = why(self.classify_live_outs(
            tlas_base,
            &loop_all,
            nodes,
            entry_block,
            exit_block,
            exit_pred,
            t_max,
            &tri_hit,
            lifted,
            lifted_blocks,
            claimed_committed_meta,
            claimed_cand_meta,
        ), w("a live-out of the loop not classified"))?;

        let mut completed_timeouts = Vec::new();
        for out in &outputs {
            if out.output == RayOutput::CompletedWatchdog
                && let Some(sites) =
                    self.completed_watchdog(out.value, nodes, &loop_all, entry_block)
            {
                completed_timeouts.extend(sites);
            }
        }
        completed_timeouts.sort_unstable();
        completed_timeouts.dedup();
        let mut skipped_blocks: Vec<usize> = loop_all
            .iter()
            .copied()
            .filter(|&b| b != entry_block && !anyhit_set.contains(&b))
            .collect();
        skipped_blocks.sort_by_key(|&b| self.rpo[b]);

        let kind = match tri_hit.mode {
            HitMode::Opaque => RayLoopKind::OpaqueOnly,
            HitMode::FrontBackTrack {
                init_min_front_t, ..
            } => RayLoopKind::FrontBackTrack { init_min_front_t },
            HitMode::AnyHit(ah) => RayLoopKind::AnyHit(ah),
        };

        Some(RayLoop {
            rq_group: 0,
            entry_block,
            exit_block,
            exit_pred,
            skipped_blocks,
            template,
            kind,
            tlas_load,
            active_ray_mask,
            origin,
            t_min: tri_hit.t_min,
            dir,
            t_max,
            instance_mask,
            ray_flags,
            outputs,
            completed_timeouts,
            committed_meta_loads,
            dead_exit_masks,
            shared_entry: shared_entry.map(|(guard, pre, _)| (guard, pre)),
            stack_stores: {
                let mut v = std::mem::take(&mut *self.stack_stores.borrow_mut());
                v.sort_unstable();
                v.dedup();
                v
            },
            post_roots: std::mem::take(&mut *self.post_roots.borrow_mut()),
            foreign_words: {
                let mut v = std::mem::take(&mut *self.foreign_words.borrow_mut());
                v.sort_unstable();
                v.dedup();
                v
            },
            own_words: {
                let mut v = std::mem::take(&mut *self.own_words.borrow_mut());
                v.sort_unstable();
                v.dedup();
                v
            },
            foreign_nodes: {
                let mut v = std::mem::take(&mut *self.foreign_nodes.borrow_mut());
                v.sort_unstable();
                v.dedup();
                v
            },
        })
    }

    fn classify_template(
        &self,
        nodes: &HashSet<usize>,
        bvhs: &[Site],
    ) -> Option<(RayTemplate, Site, Site)> {
        match *bvhs {
            [site] => {
                let name = self.p.blocks[site.0].insts[site.1].name();
                if name == "image_bvh64_intersect_ray" {
                    Some((RayTemplate::Bvh64, site, site))
                } else {
                    None
                }
            }
            [a, b] => {
                let na = self.p.blocks[a.0].insts[a.1].name();
                let nb = self.p.blocks[b.0].insts[b.1].name();
                if na != "image_bvh_intersect_ray" || nb != "image_bvh_intersect_ray" {
                    return None;
                }
                // In Template B, the outer TLAS BVH sits outside the inner BLAS loop
                // (higher in RPO, or dominates the inner loop). Verify by checking which
                // one has a descriptor derived from a table/root TLAS load vs BLAS instance.
                let (tlas_site, blas_site) = if self.rpo[a.0] <= self.rpo[b.0] {
                    (a, b)
                } else {
                    (b, a)
                };
                if !nodes.contains(&tlas_site.0) || !nodes.contains(&blas_site.0) {
                    return None;
                }
                Some((RayTemplate::Bvh32SharedTlas, tlas_site, blas_site))
            }
            _ => None,
        }
    }

    fn canonical_exit(&self, nodes: &HashSet<usize>) -> Option<(usize, usize, Vec<usize>)> {
        let mut raw_exits: Vec<usize> = Vec::new();
        for &u in nodes {
            for s in self.p.blocks[u].exit.successors() {
                if !nodes.contains(&s) && !raw_exits.contains(&s) {
                    raw_exits.push(s);
                }
            }
        }
        if raw_exits.is_empty() {
            return None;
        }
        raw_exits.sort_by_key(|&b| self.rpo[b]);

        let mut folded: Vec<usize> = Vec::new();
        let mut folded_set: HashSet<usize> = HashSet::new();
        let mut targets: HashSet<usize> = HashSet::new();

        for &ex in &raw_exits {
            let mut cur = ex;
            let mut chain: Vec<usize> = Vec::new();
            let mut hops = 0u32;
            while hops < 8 && self.is_pure_jump_trampoline(cur, nodes, &folded_set) {
                let Exit::Jump(next) = self.p.blocks[cur].exit else {
                    break;
                };
                if nodes.contains(&next) || chain.contains(&next) {
                    return None;
                }
                chain.push(cur);
                cur = next;
                hops += 1;
            }
            for t in chain {
                if folded_set.insert(t) {
                    folded.push(t);
                }
            }
            targets.insert(cur);
        }

        if targets.len() != 1 {
            return None;
        }
        let exit_block = *targets.iter().next()?;
        let mut loop_all = nodes.clone();
        loop_all.extend(folded.iter().copied());

        // Pick one canonical predecessor of `exit_block` that comes from `loop_all`.
        let exit_pred = self.p.blocks[exit_block]
            .preds
            .iter()
            .copied()
            .find(|p| loop_all.contains(p))?;

        Some((exit_block, exit_pred, folded))
    }

    fn is_pure_jump_trampoline(
        &self,
        b: usize,
        nodes: &HashSet<usize>,
        folded: &HashSet<usize>,
    ) -> bool {
        let blk = &self.p.blocks[b];
        if !matches!(blk.exit, Exit::Jump(_)) || !blk.phis.is_empty() {
            return false;
        }
        // Only fold if every predecessor comes from the loop (never steal a pre-loop edge).
        if blk.preds.is_empty()
            || !blk
                .preds
                .iter()
                .all(|p| nodes.contains(p) || folded.contains(p))
        {
            return false;
        }
        blk.insts.iter().all(|i| {
            matches!(
                i.name(),
                "s_branch" | "s_nop" | "s_waitcnt" | "s_waitcnt_vscnt"
            )
        })
    }

    fn has_no_forbidden_side_effects(&self, nodes: &HashSet<usize>) -> bool {
        for &b in nodes {
            if matches!(self.p.blocks[b].exit, Exit::End | Exit::Indirect) {
                return false;
            }
            for inst in &self.p.blocks[b].insts {
                let n = inst.name();
                if n.starts_with("buffer_store")
                    || n.starts_with("global_store")
                    || n.starts_with("flat_store")
                    || n.starts_with("scratch_store")
                    || n.starts_with("image_store")
                    || n.starts_with("s_store")
                    || n.contains("atomic")
                    || n.starts_with("exp")
                    || n == "s_endpgm"
                    || n == "s_barrier"
                {
                    return false;
                }
            }
        }
        true
    }

    fn has_no_scaffolding_fetches(
        &self,
        nodes: &HashSet<usize>,
        anyhit_set: &HashSet<usize>,
    ) -> bool {
        for &b in nodes {
            if anyhit_set.contains(&b) {
                continue;
            }
            for inst in &self.p.blocks[b].insts {
                let n = inst.name();
                if n.starts_with("image_sample")
                    || n.starts_with("image_load")
                    || n.starts_with("image_gather")
                    || n.starts_with("buffer_load")
                    || n.starts_with("s_buffer_load")
                    || n.starts_with("tbuffer_")
                {
                    return false;
                }
            }
        }
        true
    }

    /// Traces the TLAS descriptor `s_load_dwordx4` site from the traversal loop's TLAS BVH.
    fn find_tlas_load(
        &self,
        template: RayTemplate,
        primary_bvh: Site,
        nodes: &HashSet<usize>,
        entry_block: usize,
    ) -> Option<Site> {
        let inst = &self.p.blocks[primary_bvh.0].insts[primary_bvh.1];
        // Direct descriptor resource (when `resource::track` saw a table descriptor directly).
        if matches!(self.bvh_nodes.get(&primary_bvh), Some(BvhNodes::Resource))
            && let Some(Source::Loaded { load, first: 0 }) = self.descriptors.get(&primary_bvh)
            && self.is_table_scalar_load(*load)
            && self.dominates(load.0, entry_block)
        {
            return Some(*load);
        }

        let seed = match template {
            RayTemplate::Bvh32SharedTlas => {
                let Fields::Image {
                    rsrc: Operand::Scalar { code, .. },
                    ..
                } = &inst.fields
                else {
                    return None;
                };
                inst.read(Reg::S(*code))?
            }
            RayTemplate::Bvh64 => {
                // `vaddr[0]` is `v_add_co_u32(v_lshlrev_b64(5, bvh_base_shr8), node_ptr)`.
                let addrs = image_addr_values(inst)?;
                *addrs.first()?
            }
        };

        let mut visited = HashSet::new();
        let mut work = vec![(seed, 0u32)];
        let mut found: Option<Site> = None;
        while let Some((v, depth)) = work.pop() {
            if depth > 16 || !visited.insert(v) {
                continue;
            }
            let Some(def) = self.defs.get(v.0 as usize).copied().flatten() else {
                continue;
            };
            match def {
                Def::Input(_) => continue,
                Def::Phi(b, pi) => {
                    let phi = &self.p.blocks[b].phis[pi];
                    for (&pred, &arg) in self.p.blocks[b].preds.iter().zip(&phi.args) {
                        // Prefer pre-loop / non-back-edge incoming edges so we trace the TLAS, not BLAS!
                        if arg == v || self.dominates(b, pred) {
                            continue;
                        }
                        if b == entry_block && nodes.contains(&pred) {
                            continue;
                        }
                        work.push((arg, depth + 1));
                    }
                }
                Def::Inst(b, i) => {
                    let site = (b, i);
                    let di = &self.p.blocks[b].insts[i];
                    if di.name().starts_with("s_load_dword") && self.is_table_scalar_load(site) {
                        if !self.dominates(b, entry_block) {
                            continue;
                        }
                        if let Some(prev) = found {
                            if prev != site {
                                return None; // Ambiguous TLAS load.
                            }
                        } else {
                            found = Some(site);
                        }
                        continue;
                    }
                    // Follow select/cndmask data arms only (never the predicate/mask operand).
                    if di.name() == "v_cndmask_b32"
                        && let Fields::Valu(f) = &di.fields
                        && f.src.len() >= 2
                    {
                        for op in &f.src[..2] {
                            if let Some(src_v) = operand_val(di, op) {
                                work.push((src_v, depth + 1));
                            }
                        }
                        continue;
                    }
                    if matches!(di.name(), "s_cselect_b32" | "s_cselect_b64")
                        && let Fields::Sop { src, .. } = &di.fields
                        && src.len() >= 2
                    {
                        for op in &src[..2] {
                            if let Some(src_v) = operand_val(di, op) {
                                work.push((src_v, depth + 1));
                            }
                        }
                        continue;
                    }
                    // Follow address/copy/shift/mask/select ops backward (never across unrelated loads).
                    if matches!(
                        di.name(),
                        "s_mov_b32"
                            | "s_mov_b64"
                            | "v_mov_b32"
                            | "s_and_b32"
                            | "s_and_b64"
                            | "s_or_b32"
                            | "s_or_b64"
                            | "s_lshr_b32"
                            | "s_lshr_b64"
                            | "s_lshl_b32"
                            | "s_lshl_b64"
                            | "v_lshrrev_b32"
                            | "v_lshrrev_b64"
                            | "v_lshlrev_b32"
                            | "v_lshlrev_b64"
                            | "v_add_co_u32"
                            | "v_add_nc_u32"
                            | "v_or_b32"
                            | "v_and_b32"
                            | "v_readfirstlane_b32"
                            | "v_readlane_b32"
                            | "s_bfe_u32"
                            | "v_bfe_u32"
                            | "v_bfi_b32"
                    ) {
                        for &r in &operand_reads(self.p, di) {
                            if let Some(src_v) = di.read(r) {
                                work.push((src_v, depth + 1));
                            }
                        }
                    }
                }
            }
        }
        found
    }

    fn is_table_scalar_load(&self, site: Site) -> bool {
        self.scalar
            .get(&site)
            .is_some_and(|addr| addr.param != CODE && addr.param != MEMORY)
    }

    /// Extracts world-space `(origin, dir, t_max)` and the in-loop `extent` `Value`
    /// passed to the primary BVH intersection instruction.
    fn extract_ray_vectors(
        &self,
        template: RayTemplate,
        primary_bvh: Site,
        nodes: &HashSet<usize>,
        entry_block: usize,
    ) -> Option<([RayInput; 3], [RayInput; 3], RayInput, Value)> {
        let inst = &self.p.blocks[primary_bvh.0].insts[primary_bvh.1];
        let addrs = image_addr_values(inst)?;
        let (ext_idx, orig_idx, dir_idx) = match template {
            RayTemplate::Bvh32SharedTlas if addrs.len() >= 8 => (1, 2, 5),
            RayTemplate::Bvh64 if addrs.len() >= 9 => (2, 3, 6),
            _ => return None,
        };
        let extent_val = addrs[ext_idx];
        let t_max = self.pre_loop_input(extent_val, nodes, entry_block, 0)?;
        let origin = [
            self.pre_loop_input(addrs[orig_idx], nodes, entry_block, 0)?,
            self.pre_loop_input(addrs[orig_idx + 1], nodes, entry_block, 0)?,
            self.pre_loop_input(addrs[orig_idx + 2], nodes, entry_block, 0)?,
        ];
        let dir = [
            self.pre_loop_input(addrs[dir_idx], nodes, entry_block, 0)?,
            self.pre_loop_input(addrs[dir_idx + 1], nodes, entry_block, 0)?,
            self.pre_loop_input(addrs[dir_idx + 2], nodes, entry_block, 0)?,
        ];
        // Every dynamic ray input must dominate the loop header.
        for inp in [
            t_max, origin[0], origin[1], origin[2], dir[0], dir[1], dir[2],
        ] {
            if let RayInput::Val(v) = inp {
                let db = self.def_block(v)?;
                if nodes.contains(&db) || !self.dominates(db, entry_block) {
                    return None;
                }
            }
        }
        Some((origin, dir, t_max, extent_val))
    }

    /// Traces a value inside `nodes` back to a unique pre-loop `Value` or compile-time constant.
    fn pre_loop_input(
        &self,
        v: Value,
        nodes: &HashSet<usize>,
        entry_block: usize,
        depth: u32,
    ) -> Option<RayInput> {
        if depth > 12 {
            return None;
        }
        let def = self.defs.get(v.0 as usize).copied().flatten()?;
        match def {
            Def::Input(_) => Some(RayInput::Val(v)),
            Def::Phi(b, pi) => {
                if !nodes.contains(&b) {
                    return Some(RayInput::Val(v));
                }
                let phi = &self.p.blocks[b].phis[pi];
                let mut pre: Option<RayInput> = None;
                for (&pred, &arg) in self.p.blocks[b].preds.iter().zip(&phi.args) {
                    if arg == v || self.dominates(b, pred) {
                        continue;
                    }
                    if b == entry_block && nodes.contains(&pred) {
                        continue;
                    }
                    let p_inp = self.pre_loop_input(arg, nodes, entry_block, depth + 1)?;
                    if let Some(prev) = pre {
                        if prev != p_inp {
                            return None;
                        }
                    } else {
                        pre = Some(p_inp);
                    }
                }
                pre
            }
            Def::Inst(b, i) => {
                if !nodes.contains(&b) {
                    return Some(RayInput::Val(v));
                }
                let inst = &self.p.blocks[b].insts[i];
                if matches!(inst.name(), "v_mov_b32" | "s_mov_b32") {
                    let src_op = first_src_operand(inst)?;
                    if let Some(k) = const_operand(src_op) {
                        return Some(RayInput::Const(k));
                    }
                    let src = operand_val(inst, src_op)?;
                    return self.pre_loop_input(src, nodes, entry_block, depth + 1);
                }
                if inst.name() == "s_movk_i32"
                    && let Fields::Sop { imm: Some(imm), .. } = &inst.fields
                {
                    return Some(RayInput::Const(*imm as i16 as i32 as u32));
                }
                // Handle `v_cndmask_b32 dst, a, b, mask` when one arm is the pre-loop world ray
                // (or an inline constant world ray component like `0.0` / `1.0` in GatherAlphaVBuffer!).
                if inst.name() == "v_cndmask_b32"
                    && let Fields::Valu(f) = &inst.fields
                    && f.src.len() >= 2
                {
                    let a_val = operand_val(inst, &f.src[0]);
                    let b_val = operand_val(inst, &f.src[1]);
                    if let Some(va) = a_val
                        && self.def_block(va).is_some_and(|db| !nodes.contains(&db))
                    {
                        return Some(RayInput::Val(va));
                    }
                    if let Some(vb) = b_val
                        && self.def_block(vb).is_some_and(|db| !nodes.contains(&db))
                    {
                        return Some(RayInput::Val(vb));
                    }
                    if let Some(ka) = const_operand(&f.src[0])
                        && b_val.is_some()
                    {
                        return Some(RayInput::Const(ka));
                    }
                    if let Some(kb) = const_operand(&f.src[1])
                        && a_val.is_some()
                    {
                        return Some(RayInput::Const(kb));
                    }
                }
                None
            }
        }
    }

    /// Traces a value inside `nodes` back to its unique pre-loop incoming value at `entry_block`.
    fn pre_loop_value(
        &self,
        v: Value,
        nodes: &HashSet<usize>,
        entry_block: usize,
        depth: u32,
    ) -> Option<Value> {
        if depth > 12 {
            return None;
        }
        let def = self.defs.get(v.0 as usize).copied().flatten()?;
        match def {
            Def::Input(_) => Some(v),
            Def::Phi(b, pi) => {
                if !nodes.contains(&b) {
                    return Some(v);
                }
                let phi = &self.p.blocks[b].phis[pi];
                let mut pre: Option<Value> = None;
                for (&pred, &arg) in self.p.blocks[b].preds.iter().zip(&phi.args) {
                    if arg == v || self.dominates(b, pred) {
                        continue;
                    }
                    if b == entry_block && nodes.contains(&pred) {
                        continue;
                    }
                    let p_val = self.pre_loop_value(arg, nodes, entry_block, depth + 1)?;
                    if let Some(prev) = pre {
                        if prev != p_val {
                            return None;
                        }
                    } else {
                        pre = Some(p_val);
                    }
                }
                pre
            }
            Def::Inst(b, i) => {
                if !nodes.contains(&b) {
                    return Some(v);
                }
                let inst = &self.p.blocks[b].insts[i];
                if matches!(inst.name(), "v_mov_b32" | "s_mov_b32") {
                    let src = single_reg_src(inst)?;
                    return self.pre_loop_value(src, nodes, entry_block, depth + 1);
                }
                // Handle `v_cndmask_b32 dst, a, b, mask` when one arm is the pre-loop value
                // (e.g. Template A's world-ray restore on instance exit!).
                if inst.name() == "v_cndmask_b32"
                    && let Fields::Valu(f) = &inst.fields
                    && f.src.len() >= 2
                {
                    let a = operand_val(inst, &f.src[0]);
                    let b = operand_val(inst, &f.src[1]);
                    if let Some(va) = a
                        && self.def_block(va).is_some_and(|db| !nodes.contains(&db))
                    {
                        return Some(va);
                    }
                    if let Some(vb) = b
                        && self.def_block(vb).is_some_and(|db| !nodes.contains(&db))
                    {
                        return Some(vb);
                    }
                }
                None
            }
        }
    }

    /// In Template B, checks whether the outer shared-TLAS loop tracks an explicit per-lane
    /// active-ray mask (e.g. Checkerboard's `s84 & exec_lo`) stricter than `reach[entry_block]`.
    fn extract_active_ray_mask(
        &self,
        template: RayTemplate,
        nodes: &HashSet<usize>,
        entry_block: usize,
    ) -> Option<Option<Value>> {
        if template != RayTemplate::Bvh32SharedTlas {
            return Some(None);
        }
        // Look for an SGPR lane-mask `Value` defined outside `nodes` that is used inside
        // `nodes` as a mask operand (e.g. `s_and_b32 _, s_active, exec_lo` or `v_and_b32 _, s_active, lane_bit`).
        let mut best: Option<Value> = None;
        for &b in nodes {
            for inst in &self.p.blocks[b].insts {
                if !matches!(inst.name(), "s_and_b32" | "s_and_b64") {
                    continue;
                }
                let Fields::Sop { src, .. } = &inst.fields else {
                    continue;
                };
                if src.len() != 2 {
                    continue;
                }
                let is_exec = |op: &Operand| matches!(op, Operand::Scalar { code, .. } if *code == EXEC || *code == EXEC + 1);
                let other = if is_exec(&src[0]) {
                    &src[1]
                } else if is_exec(&src[1]) {
                    &src[0]
                } else {
                    continue;
                };
                let Some(mask_v) = operand_val(inst, other) else {
                    continue;
                };
                let Some(pre) = self.pre_loop_value(mask_v, nodes, entry_block, 0) else {
                    continue;
                };
                // A low dword paired with different high dwords has no unique
                // Wave64 mask; Structured deliberately omits it. Decline the
                // traversal rather than treating an unknown mask as all lanes.
                let Some(&bool_id) = self.st.masks.get(&pre) else {
                    if std::env::var_os("VICTORY_WAVE_WHY").is_some() {
                        eprintln!(
                            "Bvh32SharedTlas: unresolved sparse SGPR mask at {:#x}",
                            inst.machine.offset
                        );
                    }
                    return None;
                };
                if self.p.wave64 && inst.name() == "s_and_b32" && bool_id != Bool::TRUE {
                    return None;
                }
                if bool_id == Bool::TRUE || bool_id == self.st.reach[entry_block] {
                    continue;
                }
                // Check that `pre` is defined outside the loop and dominates `entry_block`.
                if let Some(db) = self.def_block(pre)
                    && !nodes.contains(&db)
                    && self.dominates(db, entry_block)
                {
                    if best.is_some_and(|v| v != pre && self.st.masks.get(&v) != Some(&bool_id)) {
                        return None;
                    }
                    best = Some(pre);
                }
            }
        }
        Some(best)
    }

    /// Collects `root` and all SSA values in `nodes` (skipping any block in `exclude`) reachable
    /// from it via PHIs or `v_mov_b32` (needed when a mutually-exclusive branch like the box-node
    /// branch clobbers the same VGPRs).
    fn forward_phi_closure(
        &self,
        root: Value,
        nodes: &HashSet<usize>,
        exclude: Option<&HashSet<usize>>,
    ) -> HashSet<Value> {
        let mut seen = HashSet::new();
        let mut work = vec![root];
        seen.insert(root);
        while let Some(v) = work.pop() {
            for &(b, idx_opt) in &self.uses[v.0 as usize] {
                if !nodes.contains(&b) || exclude.is_some_and(|ex| ex.contains(&b)) {
                    continue;
                }
                match idx_opt {
                    None => {
                        for phi in &self.p.blocks[b].phis {
                            if phi.args.contains(&v) && seen.insert(phi.value) {
                                work.push(phi.value);
                            }
                        }
                    }
                    Some(i) => {
                        let inst = &self.p.blocks[b].insts[i];
                        if inst.name() == "v_mov_b32"
                            && single_reg_src(inst) == Some(v)
                            && let Some(&(_, w)) = inst.writes.first()
                            && seen.insert(w)
                        {
                            work.push(w);
                        }
                    }
                }
            }
        }
        seen
    }

    /// Locates the triangle-hit commit site inside `nodes` and classifies the loop's
    /// hit handling (`Opaque`, `FrontBackTrack`, or `AnyHit` sub-CFG).
    #[allow(clippy::too_many_arguments)]
    fn find_triangle_hit(
        &self,
        tlas_base: Value,
        template: RayTemplate,
        tri_bvh: Site,
        extent_val: Value,
        t_max: RayInput,
        nodes: &HashSet<usize>,
        entry_block: usize,
    ) -> Option<TriangleHitInfo> {
        let bvh_inst = &self.p.blocks[tri_bvh.0].insts[tri_bvh.1];
        let bvh_res = image_data_values(bvh_inst)?;
        if bvh_res.len() < 4 {
            return None;
        }
        let (t_num, det, bary_u_num, bary_v_num) = (bvh_res[0], bvh_res[1], bvh_res[2], bvh_res[3]);
        let det_vals = self.forward_phi_closure(det, nodes, None);
        let t_num_vals = self.forward_phi_closure(t_num, nodes, None);
        let bary_u_vals = self.forward_phi_closure(bary_u_num, nodes, None);
        let bary_v_vals = self.forward_phi_closure(bary_v_num, nodes, None);

        // Find `v_rcp_f32 rcp_det, det` inside `nodes`.
        let mut rcp_det_site: Option<(Site, Value)> = None;
        'find_rcp: for &dv in &det_vals {
            for &(b, idx_opt) in &self.uses[dv.0 as usize] {
                if !nodes.contains(&b) {
                    continue;
                }
                let Some(i) = idx_opt else { continue };
                let inst = &self.p.blocks[b].insts[i];
                if inst.name() == "v_rcp_f32"
                    && let Some(&(_, w)) = inst.writes.first()
                {
                    rcp_det_site = Some(((b, i), w));
                    break 'find_rcp;
                }
            }
        }
        let ((hit_block, _), rcp_det) = why(rcp_det_site, || "hit: no v_rcp_f32 of the determinant".into())?;
        let hb = |what: &str| format!("hit B{hit_block}@{:#x}: {what}", self.p.blocks[hit_block].offset);

        // Find `t_hit = v_mul*_f32(rcp_det, t_num)` and optional barycentrics in `hit_block`.
        let mut t_hit_val: Option<Value> = None;
        let mut bary_u_val: Option<Value> = None;
        let mut bary_v_val: Option<Value> = None;
        for inst in &self.p.blocks[hit_block].insts {
            if !matches!(inst.name(), "v_mul_f32" | "v_mul_legacy_f32") {
                continue;
            }
            if !inst.reads.iter().any(|&(_, v)| v == rcp_det) {
                continue;
            }
            let Some(&(_, w)) = inst.writes.first() else {
                continue;
            };
            if inst.reads.iter().any(|&(_, v)| t_num_vals.contains(&v)) {
                t_hit_val = Some(w);
            } else if inst.reads.iter().any(|&(_, v)| bary_u_vals.contains(&v)) {
                bary_u_val = Some(w);
            } else if inst.reads.iter().any(|&(_, v)| bary_v_vals.contains(&v)) {
                bary_v_val = Some(w);
            }
        }
        let t_hit = why(t_hit_val, || hb("no t = rcp * t_num"))?;

        // --- Layout A: inline `v_cndmask_b32` commit in `hit_block` (pure opaque) ---
        let mut hit_mask: Option<Value> = None;
        let mut miss_is_true = false;
        let mut committed_t_write: Option<Value> = None;
        let mut committed_t_reg: Option<Reg> = None;
        let mut committed_t_old: Option<Value> = None;

        for inst in &self.p.blocks[hit_block].insts {
            if inst.name() != "v_cndmask_b32" {
                continue;
            }
            let Fields::Valu(f) = &inst.fields else {
                continue;
            };
            if f.src.len() < 3 {
                continue;
            }
            let s0 = operand_val(inst, &f.src[0]);
            let s1 = operand_val(inst, &f.src[1]);
            let Some(mask) = operand_val(inst, &f.src[2]) else {
                continue;
            };
            if s0 == Some(t_hit) && s1.is_some() {
                hit_mask = Some(mask);
                miss_is_true = true;
                committed_t_old = s1;
                if let Some(&(r, w)) = inst.writes.first() {
                    committed_t_reg = Some(r);
                    committed_t_write = Some(w);
                }
                break;
            } else if s1 == Some(t_hit) && s0.is_some() {
                hit_mask = Some(mask);
                miss_is_true = false;
                committed_t_old = s0;
                if let Some(&(r, w)) = inst.writes.first() {
                    committed_t_reg = Some(r);
                    committed_t_write = Some(w);
                }
                break;
            }
        }

        if let (
            Some(hit_mask),
            Some(committed_t_write),
            Some(committed_t_reg),
            Some(committed_t_old),
        ) = (
            hit_mask,
            committed_t_write,
            committed_t_reg,
            committed_t_old,
        ) {
            let pre_ext = why(self.pre_loop_input(extent_val, nodes, entry_block, 0), || hb("A: extent not pre-loop"))?;
            let pre_old = why(self.pre_loop_input(committed_t_old, nodes, entry_block, 0), || hb("A: committed t not pre-loop"))?;
            if pre_ext != pre_old || pre_ext != t_max {
                return why(None, || hb("A: extent / committed t / tmax differ"));
            }
            let t_min = self.extract_t_min_in_hit_block(
                hit_block,
                t_hit,
                committed_t_old,
                miss_is_true,
                nodes,
                entry_block,
            );
            let t_min = why(t_min, || hb("A: t_min not recognized"))?;

            let mut accept_first_hit = false;
            let mut committed_tri_reg: Option<Reg> = None;
            let mut committed_tri_write: Option<Value> = None;
            let mut committed_bary_u_reg: Option<Reg> = None;
            let mut committed_bary_v_reg: Option<Reg> = None;

            for inst in &self.p.blocks[hit_block].insts {
                if inst.name() != "v_cndmask_b32" {
                    continue;
                }
                let Fields::Valu(f) = &inst.fields else {
                    continue;
                };
                if f.src.len() < 3 || operand_val(inst, &f.src[2]) != Some(hit_mask) {
                    continue;
                }
                let Some(&(dst_reg, dst_val)) = inst.writes.first() else {
                    continue;
                };
                if dst_val == committed_t_write {
                    continue;
                }
                let c0 = const_operand(&f.src[0]);
                let c1 = const_operand(&f.src[1]);
                if (miss_is_true && c0 == Some(0) && c1 == Some(3))
                    || (!miss_is_true && c0 == Some(3) && c1 == Some(0))
                {
                    accept_first_hit = true;
                    continue;
                }
                let (new_op, old_op) = if miss_is_true {
                    (&f.src[0], &f.src[1])
                } else {
                    (&f.src[1], &f.src[0])
                };
                let new_v = operand_val(inst, new_op);
                let old_v = operand_val(inst, old_op);

                if new_v.is_some() && new_v == bary_u_val {
                    committed_bary_u_reg = Some(dst_reg);
                } else if new_v.is_some() && new_v == bary_v_val {
                    committed_bary_v_reg = Some(dst_reg);
                } else if let Some(ov) = old_v
                    && self.pre_loop_const(ov, nodes, entry_block) == Some(0)
                    && committed_tri_write.is_none()
                {
                    committed_tri_reg = Some(dst_reg);
                    committed_tri_write = Some(dst_val);
                }
            }

            return Some(TriangleHitInfo {
                hit_block,
                opacity_block: None,
                accept_first_hit,
                t_min,
                committed_t_reg,
                committed_tri_reg,
                committed_inst_reg: None,
                committed_bary_u_reg,
                committed_bary_v_reg,
                committed_front_face_reg: None,
                mode: HitMode::Opaque,
            });
        }

        // --- Layouts B, C, D: `s_and_saveexec_b32/b64` gated hit block ---
        let saveexec_idx = self.p.blocks[hit_block]
            .insts
            .iter()
            .position(|i| matches!(i.name(), "s_and_saveexec_b32" | "s_and_saveexec_b64"));
        let saveexec_idx = why(saveexec_idx, || hb("no inline commit and no s_and_saveexec"))?;

        // Extract `committed_t_old` and `t_min` from `t_hit` range compares before `saveexec_idx`.
        let range = self.extract_range_bounds_in_hit_block(
            hit_block,
            saveexec_idx,
            t_hit,
            t_max,
            nodes,
            entry_block,
        );
        let (committed_t_old, t_min) =
            why(range, || hb("t range compares before the saveexec not recognized"))?;
        let committed_t_reg = why(self.value_reg(committed_t_old), || hb("committed t has no register"))?;

        // Check whether `hit_block` has straight-line commit after `saveexec_idx` (Layout B)
        // or branches via `s_cbranch_execz` to an `opacity_block` (Layouts C & D).
        let branches_after_saveexec = self.p.blocks[hit_block].insts[saveexec_idx + 1..]
            .iter()
            .any(|i| i.name() == "s_cbranch_execz");

        if !branches_after_saveexec {
            // --- Layout B: Straight-line `s_and_saveexec` opaque commit (`004..007`) ---
            let mut saw_t_commit = false;
            let mut committed_bary_u_reg = None;
            let mut committed_bary_v_reg = None;
            let mut committed_front_face_reg = None;
            let mut node_commits: Vec<(Reg, Value)> = Vec::new();
            let mut ff_cndmask_vals: HashSet<Value> = HashSet::new();

            for inst in &self.p.blocks[hit_block].insts[saveexec_idx + 1..] {
                match inst.name() {
                    "v_mov_b32" => {
                        let Some(&(dst_reg, _)) = inst.writes.first() else {
                            continue;
                        };
                        let Some(src_v) = single_reg_src(inst) else {
                            continue;
                        };
                        if src_v == t_hit && dst_reg == committed_t_reg {
                            saw_t_commit = true;
                        } else if self.reg_pre_loop_const(dst_reg, nodes, entry_block) == Some(0) {
                            node_commits.push((dst_reg, src_v));
                        }
                    }
                    "v_mul_f32" | "v_mul_legacy_f32" => {
                        if inst.reads.iter().any(|&(_, v)| v == rcp_det)
                            && let Some(&(dst_reg, _)) = inst.writes.first()
                        {
                            if inst.reads.iter().any(|&(_, v)| bary_u_vals.contains(&v)) {
                                committed_bary_u_reg = Some(dst_reg);
                            } else if inst.reads.iter().any(|&(_, v)| bary_v_vals.contains(&v)) {
                                committed_bary_v_reg = Some(dst_reg);
                            }
                        }
                    }
                    "v_cndmask_b32" => {
                        if self.is_front_face_cndmask(inst)
                            && let Some(&(_, w)) = inst.writes.first()
                        {
                            ff_cndmask_vals.insert(w);
                        }
                    }
                    "v_xor_b32" => {
                        if inst
                            .reads
                            .iter()
                            .any(|&(_, v)| ff_cndmask_vals.contains(&v))
                            && let Some(&(dst_reg, _)) = inst.writes.first()
                        {
                            committed_front_face_reg = Some(dst_reg);
                        }
                    }
                    _ => {}
                }
            }
            if !saw_t_commit {
                return why(None, || hb("B: no committed t move after the saveexec"));
            }
            let (committed_tri_reg, committed_inst_reg) =
                self.disambiguate_tri_and_inst_regs(template, tri_bvh, nodes, &node_commits);

            return Some(TriangleHitInfo {
                hit_block,
                opacity_block: None,
                accept_first_hit: false,
                t_min,
                committed_t_reg,
                committed_tri_reg,
                committed_inst_reg,
                committed_bary_u_reg,
                committed_bary_v_reg,
                committed_front_face_reg,
                mode: HitMode::Opaque,
            });
        }

        // --- Layouts C & D: `hit_block` falls through to `opacity_block` ---
        let Exit::Branch {
            not_taken: opacity_block,
            ..
        } = self.p.blocks[hit_block].exit
        else {
            return why(None, || hb("C/D: no branch to an opacity block"));
        };
        if !nodes.contains(&opacity_block) {
            return why(None, || hb("C/D: opacity block outside the loop"));
        }

        // Locate `v_bfe_u32 _, _, 4, 2` -> `v_and_or_b32 op, _, 1, bfe` -> `v_cmpx_ne_u32 exec, 1, op`.
        let cmpx_idx = self.find_opacity_cmpx_in_block(opacity_block).or_else(|| {
            self.hoisted_opacity_gate(hit_block, opacity_block)
                .map(|(idx, _)| idx)
        });
        let cmpx_idx = why(cmpx_idx, || hb("C/D: no opacity compare"))?;

        let opacity_branches = self.p.blocks[opacity_block].insts[cmpx_idx + 1..]
            .iter()
            .any(|i| i.name() == "s_cbranch_execz");

        if !opacity_branches {
            // --- Layout C: `FrontBackTrack` (straight-line masked front/back tracking) ---
            return why(self.match_front_back_track(
                template,
                tri_bvh,
                hit_block,
                opacity_block,
                cmpx_idx,
                t_hit,
                t_min,
                committed_t_old,
                committed_t_reg,
                nodes,
                entry_block,
            ), || hb("C: front/back tracking not recognized"));
        }

        // --- Layout D: General `AnyHit` sub-CFG (`opacity_block` -> `anyhit_entry` .. `anyhit_tail` -> `commit_block`) ---
        let Exit::Branch {
            taken: commit_block,
            not_taken: anyhit_entry,
        } = self.p.blocks[opacity_block].exit
        else {
            return why(None, || hb("D: opacity block does not branch"));
        };
        if !nodes.contains(&anyhit_entry)
            || !nodes.contains(&commit_block)
            || anyhit_entry == commit_block
        {
            return why(None, || hb("D: AnyHit entry / commit block not in the loop"));
        }

        why(self.analyze_anyhit_region(
            tlas_base,
            template,
            tri_bvh,
            hit_block,
            opacity_block,
            anyhit_entry,
            commit_block,
            rcp_det,
            t_hit,
            t_min,
            t_max,
            committed_t_old,
            committed_t_reg,
            &bary_u_vals,
            &bary_v_vals,
            bary_u_val,
            bary_v_val,
            nodes,
            entry_block,
        ), || hb("D: AnyHit region not recognized"))
    }

    fn extract_t_min_in_hit_block(
        &self,
        hit_block: usize,
        t_hit: Value,
        committed_t_old: Value,
        miss_is_true: bool,
        nodes: &HashSet<usize>,
        entry_block: usize,
    ) -> Option<Option<RayInput>> {
        let mut t_min: Option<RayInput> = None;
        for inst in &self.p.blocks[hit_block].insts {
            let n = inst.name();
            let Some((lhs, rhs)) = two_src_operands(inst) else {
                continue;
            };
            let lhs_is_t = operand_val(inst, lhs) == Some(t_hit);
            let rhs_is_t = operand_val(inst, rhs) == Some(t_hit);
            if !lhs_is_t && !rhs_is_t {
                continue;
            }
            let is_lower_bound = if !miss_is_true {
                (lhs_is_t && matches!(n, "v_cmp_ge_f32" | "v_cmp_gt_f32"))
                    || (rhs_is_t && matches!(n, "v_cmp_le_f32" | "v_cmp_lt_f32"))
            } else {
                (lhs_is_t && matches!(n, "v_cmp_lt_f32" | "v_cmp_le_f32"))
                    || (rhs_is_t && matches!(n, "v_cmp_gt_f32" | "v_cmp_ge_f32"))
            };
            if !is_lower_bound {
                continue;
            }
            let bound_op = if lhs_is_t { rhs } else { lhs };
            if let Some(k) = const_operand(bound_op) {
                if k == 0 || k == 0x8000_0000 {
                    continue;
                }
                t_min = Some(RayInput::Const(k));
                continue;
            }
            let bound_v = operand_val(inst, bound_op)?;
            if bound_v == committed_t_old {
                continue;
            }
            let pre_min = self.pre_loop_input(bound_v, nodes, entry_block, 0)?;
            match pre_min {
                RayInput::Const(0) | RayInput::Const(0x8000_0000) => continue,
                RayInput::Const(k) => t_min = Some(RayInput::Const(k)),
                RayInput::Val(pv) => {
                    let db = self.def_block(pv)?;
                    if nodes.contains(&db) || !self.dominates(db, entry_block) {
                        return None;
                    }
                    if self
                        .eval_const(pv, 0)
                        .is_some_and(|k| k == 0 || k == 0x8000_0000)
                    {
                        continue;
                    }
                    t_min = Some(RayInput::Val(pv));
                }
                RayInput::ShiftedMask(_) => return None,
            }
        }
        Some(t_min)
    }

    fn extract_range_bounds_in_hit_block(
        &self,
        hit_block: usize,
        saveexec_idx: usize,
        t_hit: Value,
        t_max: RayInput,
        nodes: &HashSet<usize>,
        entry_block: usize,
    ) -> Option<(Value, Option<RayInput>)> {
        let mut committed_t_old: Option<Value> = None;
        let mut t_min: Option<RayInput> = None;
        for inst in &self.p.blocks[hit_block].insts[..saveexec_idx] {
            let n = inst.name();
            if !matches!(
                n,
                "v_cmp_ge_f32" | "v_cmp_gt_f32" | "v_cmp_lt_f32" | "v_cmp_le_f32"
            ) {
                continue;
            }
            let Some((lhs, rhs)) = two_src_operands(inst) else {
                continue;
            };
            let lhs_is_t = operand_val(inst, lhs) == Some(t_hit);
            let rhs_is_t = operand_val(inst, rhs) == Some(t_hit);
            if !lhs_is_t && !rhs_is_t {
                continue;
            }
            let other_op = if lhs_is_t { rhs } else { lhs };
            if let Some(k) = const_operand(other_op) {
                if k == 0 || k == 0x8000_0000 {
                    continue;
                }
                t_min = Some(RayInput::Const(k));
                continue;
            }
            let other_v = operand_val(inst, other_op)?;
            if self.pre_loop_input(other_v, nodes, entry_block, 0) == Some(t_max) {
                committed_t_old = Some(other_v);
                continue;
            }
            // Otherwise must be dynamic `t_min` dominating `entry_block`.
            let pre_min = self.pre_loop_input(other_v, nodes, entry_block, 0)?;
            match pre_min {
                RayInput::Const(0) | RayInput::Const(0x8000_0000) => continue,
                RayInput::Const(k) => t_min = Some(RayInput::Const(k)),
                RayInput::Val(pv) => {
                    let db = self.def_block(pv)?;
                    if nodes.contains(&db) || !self.dominates(db, entry_block) {
                        return None;
                    }
                    if self
                        .eval_const(pv, 0)
                        .is_some_and(|k| k == 0 || k == 0x8000_0000)
                    {
                        continue;
                    }
                    t_min = Some(RayInput::Val(pv));
                }
                RayInput::ShiftedMask(_) => return None,
            }
        }
        Some((committed_t_old?, t_min))
    }

    fn find_opacity_cmpx_in_block(&self, b: usize) -> Option<usize> {
        let mut bfe_vals: HashSet<Value> = HashSet::new();
        let mut op_vals: HashSet<Value> = HashSet::new();
        for (idx, inst) in self.p.blocks[b].insts.iter().enumerate() {
            match inst.name() {
                "v_bfe_u32" => {
                    if let Fields::Valu(f) = &inst.fields
                        && f.src.len() >= 3
                        && const_operand(&f.src[1]) == Some(4)
                        && const_operand(&f.src[2]) == Some(2)
                        && let Some(&(_, w)) = inst.writes.first()
                    {
                        bfe_vals.insert(w);
                    }
                }
                "v_and_or_b32" => {
                    if let Fields::Valu(f) = &inst.fields
                        && f.src.len() >= 3
                        && const_operand(&f.src[1]) == Some(1)
                        && operand_val(inst, &f.src[2]).is_some_and(|v| bfe_vals.contains(&v))
                        && let Some(&(_, w)) = inst.writes.first()
                    {
                        op_vals.insert(w);
                    }
                }
                "v_cmpx_ne_u32" => {
                    if has_const_operand(inst, 1)
                        && inst.reads.iter().any(|&(_, v)| op_vals.contains(&v))
                    {
                        return Some(idx);
                    }
                }
                _ => {}
            }
        }
        None
    }

    /// Some shadow shaders compute the opacity mask before the distance
    /// test and reuse its complement when branching to the AnyHit program.
    fn hoisted_opacity_gate(&self, hit: usize, opacity: usize) -> Option<(usize, Value)> {
        if self.p.wave64 {
            return None;
        }
        let block = &self.p.blocks[opacity];
        if block.preds != [hit] || self.p.blocks[hit].preds.len() != 1 {
            return None;
        }
        let before = self.p.blocks[hit].preds[0];
        let gate_idx = block.insts.len().checked_sub(2)?;
        let gate = &block.insts[gate_idx];
        if gate.name() != "s_and_saveexec_b32"
            || block.insts.last()?.name() != "s_cbranch_execz"
            || gate.write(Reg::S(EXEC)) != block.insts.last()?.read(Reg::S(EXEC))
        {
            return None;
        }
        let mask = operand_val(gate, first_src_operand(gate)?)?;
        let ((bb, _), invert) = self.def_inst(mask)?;
        if bb != opacity || invert.name() != "s_xor_b32" {
            return None;
        }
        let opaque = other_val_from_const_op(invert, u32::MAX)?;
        let ((b, _), cmp) = self.def_inst(opaque)?;
        if b != before || cmp.name() != "v_cmp_eq_u32" || !address::plain(cmp) {
            return None;
        }
        let combined = other_val_from_const_op(cmp, 1)?;
        let ((b, _), combine) = self.def_inst(combined)?;
        let Fields::Valu(f) = &combine.fields else {
            return None;
        };
        let [tri, one, inst] = f.src.as_slice() else {
            return None;
        };
        let ((b2, _), extract) = self.def_inst(operand_val(combine, inst)?)?;
        let Fields::Valu(e) = &extract.fields else {
            return None;
        };
        let [_word, four, two] = e.src.as_slice() else {
            return None;
        };
        if b != before
            || b2 != before
            || combine.name() != "v_and_or_b32"
            || extract.name() != "v_bfe_u32"
            || !address::plain(combine)
            || !address::plain(extract)
            || const_operand(one) != Some(1)
            || const_operand(four) != Some(4)
            || const_operand(two) != Some(2)
            || operand_val(combine, tri).is_none()
        {
            return None;
        }
        Some((gate_idx, opaque))
    }

    fn is_front_face_cndmask(&self, inst: &Inst) -> bool {
        if inst.name() != "v_cndmask_b32" {
            return false;
        }
        let Fields::Valu(f) = &inst.fields else {
            return false;
        };
        if f.src.len() < 2 {
            return false;
        }
        let Some(((b, i), _)) = inst.writes.first().and_then(|&(_, v)| self.def_inst(v)) else {
            return false;
        };
        // The face byte is consumed only by lanes executing this select.
        let lanes = self.st.guards[b][i].unwrap_or(self.st.reach[b]);
        let byte = |op: &Operand| {
            const_operand(op)
                .or_else(|| operand_val(inst, op).and_then(|v| self.const_under(v, 0, lanes)))
        };
        let (c0, c1) = (byte(&f.src[0]), byte(&f.src[1]));
        matches!(
            (c0, c1),
            (Some(0xFF), Some(0xFE)) | (Some(0xFE), Some(0xFF))
        )
    }

    fn reg_pre_loop_const(
        &self,
        reg: Reg,
        nodes: &HashSet<usize>,
        entry_block: usize,
    ) -> Option<u32> {
        let phi = self.p.blocks[entry_block]
            .phis
            .iter()
            .find(|p| p.reg == reg)?;
        self.pre_loop_const(phi.value, nodes, entry_block)
    }

    /// Distinguishes `committed_tri_reg` vs `committed_inst_reg` among 0-initialized node commits.
    fn disambiguate_tri_and_inst_regs(
        &self,
        template: RayTemplate,
        tri_bvh: Site,
        nodes: &HashSet<usize>,
        commits: &[(Reg, Value)],
    ) -> (Option<Reg>, Option<Reg>) {
        if commits.is_empty() {
            return (None, None);
        }
        // Identify the register carrying `cur_tri` from `tri_bvh` or triangle-branch `v_cmpx_gt_u32 4, cur_node`.
        let cur_tri_regs = self.find_cur_tri_regs(template, tri_bvh, nodes);
        let cur_inst_regs = self.find_cur_inst_regs(template, nodes);

        let mut tri_reg = None;
        let mut inst_reg = None;
        let mut unknown = Vec::new();
        // Check `cur_inst_regs` FIRST (unambiguous: feeds instance-node `+48` load!),
        // then `cur_tri_regs` (excluding any reg also in `cur_inst_regs`).
        for &(dst_reg, src_val) in commits {
            let src_reg = self.value_reg(src_val);
            if src_reg.is_some_and(|r| cur_inst_regs.contains(&r)) && inst_reg.is_none() {
                inst_reg = Some(dst_reg);
            } else if src_reg.is_some_and(|r| cur_tri_regs.contains(&r)) && tri_reg.is_none() {
                tri_reg = Some(dst_reg);
            } else {
                unknown.push(dst_reg);
            }
        }
        for r in unknown {
            if tri_reg.is_none() {
                tri_reg = Some(r);
            } else if inst_reg.is_none() {
                inst_reg = Some(r);
            }
        }
        (tri_reg, inst_reg)
    }

    fn find_cur_tri_regs(
        &self,
        template: RayTemplate,
        tri_bvh: Site,
        nodes: &HashSet<usize>,
    ) -> HashSet<Reg> {
        let mut regs = HashSet::new();
        let bvh_inst = &self.p.blocks[tri_bvh.0].insts[tri_bvh.1];
        if let Some(addrs) = image_addr_values(bvh_inst)
            && template == RayTemplate::Bvh32SharedTlas
            && let Some(&node_v) = addrs.first()
            && let Some(r) = self.value_reg(node_v)
        {
            regs.insert(r);
        }
        // Only collect registers directly copied from `cur_node` in a block containing
        // `v_cmpx_gt_u32 exec, 4, cur_node` (triangle-node test), NOT general box/inst copies.
        for &b in nodes {
            for inst in &self.p.blocks[b].insts {
                if inst.name() == "v_cmpx_gt_u32"
                    && has_const_operand(inst, 4)
                    && let Some(node_v) = other_val_from_const_op(inst, 4)
                {
                    if let Some(r) = self.value_reg(node_v) {
                        regs.insert(r);
                    }
                    for &(ub, uidx) in &self.uses[node_v.0 as usize] {
                        if ub == b
                            && let Some(ui) = uidx
                            && self.p.blocks[ub].insts[ui].name() == "v_mov_b32"
                            && let Some(&(wr, _)) = self.p.blocks[ub].insts[ui].writes.first()
                        {
                            regs.insert(wr);
                        }
                    }
                }
            }
        }
        regs
    }

    fn find_cur_inst_regs(&self, template: RayTemplate, nodes: &HashSet<usize>) -> HashSet<Reg> {
        let mut regs = HashSet::new();
        for &b in nodes {
            for inst in &self.p.blocks[b].insts {
                // In Template B, the outer TLAS loop checks `(cur_inst & 7) == 6` (`s_and_b32 _, s_inst, 7`).
                if template == RayTemplate::Bvh32SharedTlas
                    && inst.name() == "s_and_b32"
                    && has_const_operand(inst, 7)
                    && let Some(cand_v) = other_val_from_const_op(inst, 7)
                    && let Some(&(_, dst_v)) = inst.writes.first()
                {
                    let is_inst_test = self.uses[dst_v.0 as usize].iter().any(|&(ub, uidx)| {
                        nodes.contains(&ub)
                            && uidx.is_some_and(|ui| {
                                let uinst = &self.p.blocks[ub].insts[ui];
                                matches!(uinst.name(), "s_cmp_eq_u32" | "s_cmp_lg_u32")
                                    && has_const_operand(uinst, 6)
                            })
                    });
                    if is_inst_test && let Some(r) = self.value_reg(cand_v) {
                        regs.insert(r);
                    }
                }
                let is_inst_load = match template {
                    RayTemplate::Bvh64 => inst.name() == "global_load_dwordx4",
                    RayTemplate::Bvh32SharedTlas => inst.name() == "s_load_dwordx4",
                };
                if !is_inst_load {
                    continue;
                }
                let addr_lo = match &inst.fields {
                    Fields::Flat {
                        addr: Some(Operand::Vector { reg, .. }),
                        offset,
                        ..
                    } if *offset == 48
                        || inst
                            .read(Reg::V(*reg))
                            .is_some_and(|v| self.addr_has_offset_48(v, 0)) =>
                    {
                        inst.read(Reg::V(*reg))
                    }
                    Fields::Smem {
                        base: Operand::Scalar { code, .. },
                        offset,
                        soffset,
                        ..
                    } if (*offset + const_operand(soffset).unwrap_or(0) as i32) == 48
                        || inst
                            .read(Reg::S(*code))
                            .is_some_and(|v| self.addr_has_offset_48(v, 0)) =>
                    {
                        inst.read(Reg::S(*code))
                    }
                    _ => None,
                };
                let Some(seed) = addr_lo else { continue };
                let mut seen = HashSet::new();
                let mut work = vec![(seed, 0u32)];
                while let Some((v, depth)) = work.pop() {
                    if depth > 10 || !seen.insert(v) {
                        continue;
                    }
                    let Some(def) = self.defs.get(v.0 as usize).copied().flatten() else {
                        continue;
                    };
                    match def {
                        Def::Input(_) => continue,
                        Def::Phi(pb, pi) if nodes.contains(&pb) => {
                            for &arg in &self.p.blocks[pb].phis[pi].args {
                                if arg != v {
                                    work.push((arg, depth + 1));
                                }
                            }
                            continue;
                        }
                        Def::Phi(_, _) => continue,
                        Def::Inst(_, _) => {}
                    }
                    let Some((_, di)) = self.def_inst(v) else {
                        continue;
                    };
                    if matches!(di.name(), "v_lshrrev_b32" | "s_lshr_b32")
                        && has_const_operand(di, 3)
                        && let Some(inst_node_v) = other_val_from_const_op(di, 3)
                    {
                        if let Some(r) = self.value_reg(inst_node_v) {
                            regs.insert(r);
                        }
                        for &(ub, uidx) in &self.uses[inst_node_v.0 as usize] {
                            if nodes.contains(&ub)
                                && let Some(ui) = uidx
                                && matches!(
                                    self.p.blocks[ub].insts[ui].name(),
                                    "v_mov_b32" | "s_mov_b32"
                                )
                                && let Some(&(wr, _)) = self.p.blocks[ub].insts[ui].writes.first()
                            {
                                regs.insert(wr);
                            }
                        }
                        continue;
                    }
                    if matches!(
                        di.name(),
                        "v_or_b32"
                            | "s_or_b32"
                            | "v_add_co_u32"
                            | "v_add_nc_u32"
                            | "s_add_u32"
                            | "v_lshlrev_b64"
                            | "s_lshl_b64"
                            | "v_mov_b32"
                            | "s_mov_b32"
                    ) {
                        for &r in &operand_reads(self.p, di) {
                            if let Some(sv) = di.read(r) {
                                work.push((sv, depth + 1));
                            }
                        }
                    }
                }
            }
        }
        regs
    }

    #[allow(clippy::too_many_arguments)]
    fn match_front_back_track(
        &self,
        template: RayTemplate,
        tri_bvh: Site,
        hit_block: usize,
        opacity_block: usize,
        cmpx_idx: usize,
        t_hit: Value,
        t_min: Option<RayInput>,
        committed_t_old: Value,
        committed_t_reg: Reg,
        nodes: &HashSet<usize>,
        entry_block: usize,
    ) -> Option<TriangleHitInfo> {
        let insts = &self.p.blocks[opacity_block].insts[cmpx_idx + 1..];
        let mut ff_cndmasks: HashSet<Value> = HashSet::new();
        let mut ff_vals: HashSet<Value> = HashSet::new();
        let mut ff_mask: Option<Value> = None;
        let mut ff_mask_is_front = true;
        let mut min_v: Option<Value> = None;
        let mut min_old: Option<Value> = None;
        let mut min_front_t_reg: Option<Reg> = None;
        let mut t_sel_val: Option<Value> = None;
        let mut node_sels: Vec<(Value, Value, Reg)> = Vec::new(); // (sel_val, cur_node_val, old_reg)
        let mut saw_t_commit = false;
        let mut committed_nodes: Vec<(Reg, Value)> = Vec::new();

        for inst in insts {
            match inst.name() {
                "v_cndmask_b32" if self.is_front_face_cndmask(inst) => {
                    if let Some(&(_, w)) = inst.writes.first() {
                        ff_cndmasks.insert(w);
                    }
                }
                "v_xor_b32" => {
                    if inst.reads.iter().any(|&(_, v)| ff_cndmasks.contains(&v))
                        && let Some(&(_, w)) = inst.writes.first()
                    {
                        ff_vals.insert(w);
                    }
                }
                "v_cmp_eq_u32" | "v_cmp_ne_u32" => {
                    if inst.reads.iter().any(|&(_, v)| ff_vals.contains(&v))
                        && let Some(&(_, w)) = inst.writes.first()
                    {
                        if (inst.name() == "v_cmp_eq_u32" && has_const_operand(inst, 0xFE))
                            || (inst.name() == "v_cmp_ne_u32" && has_const_operand(inst, 0xFF))
                        {
                            ff_mask = Some(w);
                            ff_mask_is_front = true;
                        } else if (inst.name() == "v_cmp_eq_u32" && has_const_operand(inst, 0xFF))
                            || (inst.name() == "v_cmp_ne_u32" && has_const_operand(inst, 0xFE))
                        {
                            ff_mask = Some(w);
                            ff_mask_is_front = false;
                        }
                    }
                }
                "v_min_f32" => {
                    if let Some((a, b)) = two_src_operands(inst) {
                        let va = operand_val(inst, a);
                        let vb = operand_val(inst, b);
                        if va == Some(t_hit)
                            && let Some(o) = vb
                        {
                            min_old = Some(o);
                            min_v = inst.writes.first().map(|&(_, w)| w);
                        } else if vb == Some(t_hit)
                            && let Some(o) = va
                        {
                            min_old = Some(o);
                            min_v = inst.writes.first().map(|&(_, w)| w);
                        }
                    }
                }
                "v_cndmask_b32" => {
                    let Fields::Valu(f) = &inst.fields else {
                        continue;
                    };
                    if f.src.len() < 3 || operand_val(inst, &f.src[2]) != ff_mask {
                        continue;
                    }
                    let s0 = operand_val(inst, &f.src[0]);
                    let s1 = operand_val(inst, &f.src[1]);
                    let Some(&(dst_reg, dst_val)) = inst.writes.first() else {
                        continue;
                    };
                    // `minFrontFaceT = select(is_front, min_v, min_old)`
                    let (back, front) = if ff_mask_is_front { (s0, s1) } else { (s1, s0) };
                    if back == min_old && front == min_v && min_v.is_some() {
                        min_front_t_reg = Some(dst_reg);
                    } else if back == Some(t_hit) && front == Some(committed_t_old) {
                        t_sel_val = Some(dst_val);
                    } else {
                        let (new_v, old_v) = if ff_mask_is_front { (s0, s1) } else { (s1, s0) };
                        if let (Some(nv), Some(ov)) = (new_v, old_v)
                            && self.pre_loop_const(ov, nodes, entry_block) == Some(0)
                            && let Some(old_reg) = self.value_reg(ov)
                        {
                            node_sels.push((dst_val, nv, old_reg));
                        }
                    }
                }
                "v_mov_b32" => {
                    let Some(&(dst_reg, _)) = inst.writes.first() else {
                        continue;
                    };
                    let Some(src_v) = single_reg_src(inst) else {
                        continue;
                    };
                    if Some(src_v) == t_sel_val && dst_reg == committed_t_reg {
                        saw_t_commit = true;
                    } else if let Some(&(_, cur_v, _)) =
                        node_sels.iter().find(|&&(sv, _, _)| sv == src_v)
                    {
                        committed_nodes.push((dst_reg, cur_v));
                    }
                }
                _ => {}
            }
        }

        let min_front_t_reg = min_front_t_reg?;
        let min_old = min_old?;
        if !saw_t_commit {
            return None;
        }
        let init_min_front_t = self.pre_loop_input(min_old, nodes, entry_block, 0)?;
        if let RayInput::Val(iv) = init_min_front_t {
            let db = self.def_block(iv)?;
            if nodes.contains(&db) || !self.dominates(db, entry_block) {
                return None;
            }
        }
        let (committed_tri_reg, committed_inst_reg) =
            self.disambiguate_tri_and_inst_regs(template, tri_bvh, nodes, &committed_nodes);

        Some(TriangleHitInfo {
            hit_block,
            opacity_block: Some(opacity_block),
            accept_first_hit: false,
            t_min,
            committed_t_reg,
            committed_tri_reg,
            committed_inst_reg,
            committed_bary_u_reg: None,
            committed_bary_v_reg: None,
            committed_front_face_reg: None,
            mode: HitMode::FrontBackTrack {
                init_min_front_t,
                min_front_t_reg,
            },
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn analyze_anyhit_region(
        &self,
        tlas_base: Value,
        template: RayTemplate,
        tri_bvh: Site,
        hit_block: usize,
        opacity_block: usize,
        anyhit_entry: usize,
        commit_block: usize,
        rcp_det: Value,
        t_hit: Value,
        t_min: Option<RayInput>,
        t_max: RayInput,
        committed_t_old: Value,
        committed_t_reg: Reg,
        bary_u_vals: &HashSet<Value>,
        bary_v_vals: &HashSet<Value>,
        hit_bary_u: Option<Value>,
        hit_bary_v: Option<Value>,
        nodes: &HashSet<usize>,
        entry_block: usize,
    ) -> Option<TriangleHitInfo> {
        macro_rules! fail_ah {
            ($($arg:tt)*) => {{
                return None;
            }};
        }
        // 1. Collect all blocks reachable from `anyhit_entry` without passing through `commit_block`.
        let mut anyhit_set: HashSet<usize> = HashSet::new();
        let mut work = vec![anyhit_entry];
        anyhit_set.insert(anyhit_entry);
        while let Some(b) = work.pop() {
            for s in self.p.blocks[b].exit.successors() {
                if s == commit_block {
                    continue;
                }
                if !nodes.contains(&s) || s == entry_block || s == hit_block || s == opacity_block {
                    fail_ah!("step1 bad succ B{s} from B{b}");
                }
                if anyhit_set.insert(s) {
                    work.push(s);
                }
            }
        }
        if anyhit_set.contains(&commit_block) || anyhit_set.is_empty() {
            fail_ah!("step1 empty or contains commit");
        }

        // 2. Verify single-entry (no pred outside `anyhit_set` except `opacity_block -> anyhit_entry`,
        //    and no back-edge to `anyhit_entry`!) and single-exit (`tail_block` jumps to `commit_block`).
        let mut tail_candidates: Vec<usize> = Vec::new();
        for &b in &anyhit_set {
            for &pred in &self.p.blocks[b].preds {
                if b == anyhit_entry {
                    if pred != opacity_block {
                        fail_ah!("step2 entry B{b} has pred B{pred} != opacity B{opacity_block}");
                    }
                } else if !anyhit_set.contains(&pred) {
                    fail_ah!("step2 body B{b} has outside pred B{pred}");
                }
            }
            for s in self.p.blocks[b].exit.successors() {
                if s == commit_block {
                    tail_candidates.push(b);
                } else if !anyhit_set.contains(&s) {
                    fail_ah!("step2 body B{b} exits to non-commit B{s}");
                }
            }
            // Reject BVH/LDS/side-effect instructions inside any-hit body.
            for inst in &self.p.blocks[b].insts {
                let n = inst.name();
                if n.contains("bvh") || n.starts_with("ds_") {
                    fail_ah!("step2 forbidden inst {n} in B{b}");
                }
            }
        }
        if tail_candidates.len() != 1 {
            fail_ah!("step2 tail_candidates={tail_candidates:?}");
        }
        let tail_block = tail_candidates[0];
        if !matches!(self.p.blocks[tail_block].exit, Exit::Jump(t) if t == commit_block) {
            fail_ah!(
                "step2 tail exit={:?} != Jump(B{commit_block})",
                self.p.blocks[tail_block].exit
            );
        }

        // Verify `commit_block` only copies committed state and restores EXEC.
        for inst in &self.p.blocks[commit_block].insts {
            if !matches!(
                inst.name(),
                "s_mov_b32" | "s_mov_b64" | "v_mov_b32" | "s_nop" | "s_branch"
            ) {
                fail_ah!(
                    "step2 commit_block B{commit_block} has inst {}",
                    inst.name()
                );
            }
        }

        // 3. Collect candidate values computed in `hit_block` and `opacity_block`.
        let mut cand_t_vals: HashSet<Value> = HashSet::new();
        cand_t_vals.insert(t_hit);
        let mut cand_bary_u_vals: HashSet<Value> = HashSet::new();
        if let Some(u) = hit_bary_u {
            cand_bary_u_vals.insert(u);
        }
        let mut cand_bary_v_vals: HashSet<Value> = HashSet::new();
        if let Some(v) = hit_bary_v {
            cand_bary_v_vals.insert(v);
        }
        let mut cand_ff_vals: HashSet<Value> = HashSet::new();
        let mut ff_cndmasks: HashSet<Value> = HashSet::new();
        // Track `v_mov_b32 dst, src` in `opacity_block` (opaque path initialisers for `commit_block`).
        let mut opacity_copies: HashMap<Value, Value> = HashMap::new();

        for inst in &self.p.blocks[opacity_block].insts {
            match inst.name() {
                "v_mul_f32" | "v_mul_legacy_f32" => {
                    if inst.reads.iter().any(|&(_, v)| v == rcp_det)
                        && let Some(&(_, w)) = inst.writes.first()
                    {
                        if inst.reads.iter().any(|&(_, v)| bary_u_vals.contains(&v)) {
                            cand_bary_u_vals.insert(w);
                        } else if inst.reads.iter().any(|&(_, v)| bary_v_vals.contains(&v)) {
                            cand_bary_v_vals.insert(w);
                        }
                    }
                }
                "v_cndmask_b32" if self.is_front_face_cndmask(inst) => {
                    if let Some(&(_, w)) = inst.writes.first() {
                        ff_cndmasks.insert(w);
                    }
                }
                "v_xor_b32" => {
                    if inst.reads.iter().any(|&(_, v)| ff_cndmasks.contains(&v))
                        && let Some(&(_, w)) = inst.writes.first()
                    {
                        cand_ff_vals.insert(w);
                    }
                }
                "v_mov_b32" => {
                    if let (Some(&(_, w)), Some(src_v)) =
                        (inst.writes.first(), single_reg_src(inst))
                    {
                        opacity_copies.insert(w, src_v);
                        if cand_t_vals.contains(&src_v) {
                            cand_t_vals.insert(w);
                        }
                    }
                }
                _ => {}
            }
        }

        // 4. Find the trailing commit-select `v_cndmask_b32` cluster in `tail_block`.
        let mut accept_mask: Option<Value> = None;
        let mut accept_invert = false;
        let mut t_sel_val: Option<Value> = None;

        for inst in &self.p.blocks[tail_block].insts {
            if inst.name() != "v_cndmask_b32" {
                continue;
            }
            let Fields::Valu(f) = &inst.fields else {
                continue;
            };
            if f.src.len() < 3 {
                continue;
            }
            let s0 = operand_val(inst, &f.src[0]);
            let s1 = operand_val(inst, &f.src[1]);
            let Some(mask) = operand_val(inst, &f.src[2]) else {
                continue;
            };
            let is_old_t = |ov: Option<Value>| {
                ov.is_some_and(|v| {
                    v == committed_t_old
                        || self.pre_loop_input(v, nodes, entry_block, 0) == Some(t_max)
                })
            };
            if s1.is_some_and(|v| cand_t_vals.contains(&v)) && is_old_t(s0) {
                accept_mask = Some(mask);
                accept_invert = false;
                t_sel_val = inst.writes.first().map(|&(_, w)| w);
            } else if s0.is_some_and(|v| cand_t_vals.contains(&v)) && is_old_t(s1) {
                accept_mask = Some(mask);
                accept_invert = true;
                t_sel_val = inst.writes.first().map(|&(_, w)| w);
            }
        }
        let Some(accept_mask) = accept_mask else {
            fail_ah!(
                "step4 no accept_mask in tail B{tail_block}@{:#x} cand_t={cand_t_vals:?}",
                self.p.blocks[tail_block].offset
            );
        };
        let Some(t_sel_val) = t_sel_val else {
            fail_ah!("step4 no t_sel_val");
        };

        // Collect ALL `v_cndmask_b32` instructions in `tail_block` using `accept_mask`.
        let mut skipped_tail_insts: Vec<usize> = Vec::new();
        let mut accept_first_hit = false;
        // Map `sel_val` -> `(new_cand_val, old_committed_val)` for commit_block classification.
        let mut tail_sels: HashMap<Value, (Option<Value>, Option<Value>)> = HashMap::new();
        let mut cand_node_vals: Vec<(Value, Value)> = Vec::new(); // (sel_val, cur_node_val)

        for (idx, inst) in self.p.blocks[tail_block].insts.iter().enumerate() {
            if inst.name() != "v_cndmask_b32" {
                continue;
            }
            let Fields::Valu(f) = &inst.fields else {
                continue;
            };
            if f.src.len() < 3 || operand_val(inst, &f.src[2]) != Some(accept_mask) {
                continue;
            }
            let Some(&(_, dst_val)) = inst.writes.first() else {
                continue;
            };
            skipped_tail_insts.push(idx);
            let c0 = const_operand(&f.src[0]);
            let c1 = const_operand(&f.src[1]);
            if (!accept_invert && c0 == Some(3) && c1 == Some(0))
                || (accept_invert && c0 == Some(0) && c1 == Some(3))
            {
                accept_first_hit = true;
                continue;
            }
            let (new_op, old_op) = if accept_invert {
                (&f.src[0], &f.src[1])
            } else {
                (&f.src[1], &f.src[0])
            };
            let new_v = operand_val(inst, new_op);
            let old_v = operand_val(inst, old_op);
            tail_sels.insert(dst_val, (new_v, old_v));
            if let (Some(nv), Some(ov)) = (new_v, old_v)
                && dst_val != t_sel_val
                && !cand_bary_u_vals.contains(&nv)
                && !cand_bary_v_vals.contains(&nv)
                && !cand_ff_vals.contains(&nv)
                && self.pre_loop_const(ov, nodes, entry_block) == Some(0)
            {
                cand_node_vals.push((dst_val, nv));
            }
        }
        let skipped_tail_set: HashSet<usize> = skipped_tail_insts.iter().copied().collect();

        // 5. Inspect `commit_block` to map every committed register to its field.
        //    Each `v_mov_b32 committed_reg, phi_val` reads a PHI joining `(opacity_val, tail_sel_val)`.
        let mut committed_bary_u_reg = None;
        let mut committed_bary_v_reg = None;
        let mut committed_front_face_reg = None;
        let mut node_commits: Vec<(Reg, Value)> = Vec::new();
        let mut cur_node_candidates: Vec<(Reg, Value)> = Vec::new();

        for inst in &self.p.blocks[commit_block].insts {
            if inst.name() != "v_mov_b32" {
                continue;
            }
            let Some(&(dst_reg, _)) = inst.writes.first() else {
                continue;
            };
            let Some(src_v) = single_reg_src(inst) else {
                continue;
            };
            // Resolve through `commit_block`'s PHI to find the `tail_block` incoming value.
            let tail_v = if let Some(Def::Phi(pb, pi)) =
                self.defs.get(src_v.0 as usize).copied().flatten()
                && pb == commit_block
            {
                let phi = &self.p.blocks[pb].phis[pi];
                self.p.blocks[pb]
                    .preds
                    .iter()
                    .zip(&phi.args)
                    .find(|&(&q, _)| q == tail_block)
                    .map(|(_, &a)| a)
                    .unwrap_or(src_v)
            } else {
                src_v
            };
            if tail_v == t_sel_val {
                continue;
            }
            if let Some(&(Some(new_v), _)) = tail_sels.get(&tail_v) {
                if cand_bary_u_vals.contains(&new_v) {
                    committed_bary_u_reg = Some(dst_reg);
                } else if cand_bary_v_vals.contains(&new_v) {
                    committed_bary_v_reg = Some(dst_reg);
                } else if cand_ff_vals.contains(&new_v) {
                    committed_front_face_reg = Some(dst_reg);
                } else if cand_node_vals.iter().any(|&(sv, _)| sv == tail_v) {
                    node_commits.push((dst_reg, new_v));
                    cur_node_candidates.push((dst_reg, new_v));
                }
            }
        }
        let (mut committed_tri_reg, mut committed_inst_reg) =
            self.disambiguate_tri_and_inst_regs(template, tri_bvh, nodes, &node_commits);

        // Helper to build `(cur_tri_vals, cur_inst_vals, boff_roots, hi_roots)` for a given
        // `(committed_tri_reg, committed_inst_reg)` assignment and run candidate metadata analysis.
        let scaffolding_reads = self.collect_anyhit_scaffolding_reads(
            &anyhit_set,
            tail_block,
            &skipped_tail_set,
            nodes,
        );
        let try_meta = |tri_r: Option<Reg>, inst_r: Option<Reg>| {
            let mut cur_tri_vals: HashSet<Value> = HashSet::new();
            let mut cur_inst_vals: HashSet<Value> = HashSet::new();
            for &(dst_reg, new_v) in &cur_node_candidates {
                if Some(dst_reg) == tri_r {
                    cur_tri_vals.insert(new_v);
                    if let Some(&orig) = opacity_copies.get(&new_v) {
                        cur_tri_vals.insert(orig);
                    }
                } else if Some(dst_reg) == inst_r {
                    cur_inst_vals.insert(new_v);
                    if let Some(&orig) = opacity_copies.get(&new_v) {
                        cur_inst_vals.insert(orig);
                    }
                }
            }
            let mut cur_tri_reg_set: HashSet<Reg> = cur_tri_vals
                .iter()
                .filter_map(|&v| self.value_reg(v))
                .collect();
            let mut cur_inst_reg_set: HashSet<Reg> = cur_inst_vals
                .iter()
                .filter_map(|&v| self.value_reg(v))
                .collect();
            if cur_tri_reg_set.is_empty() {
                cur_tri_reg_set.extend(self.find_cur_tri_regs(template, tri_bvh, nodes));
            }
            if cur_inst_reg_set.is_empty() {
                cur_inst_reg_set.extend(self.find_cur_inst_regs(template, nodes));
            }
            // Fallback: if no `scaffolding_reads` matched `cur_inst_reg_set` (e.g. `024` L3 where
            // `cur_inst` was copied to `v12` across the BLAS loop), detect a scaffolding value
            // inside `anyhit_set` shifted `>> 3` into `(v >> 3) << 6 + base` (not `cur_tri`).
            let has_scaff_inst = scaffolding_reads.iter().any(|v| {
                self.value_reg(*v)
                    .is_some_and(|r| cur_inst_reg_set.contains(&r))
            });
            if !has_scaff_inst {
                for &v in &scaffolding_reads {
                    if cur_tri_vals.contains(&v)
                        || self
                            .value_reg(v)
                            .is_some_and(|r| cur_tri_reg_set.contains(&r))
                    {
                        continue;
                    }
                    let used_as_shr3 = self.uses[v.0 as usize].iter().any(|&(ub, uidx)| {
                        anyhit_set.contains(&ub)
                            && uidx.is_some_and(|ui| {
                                let uinst = &self.p.blocks[ub].insts[ui];
                                matches!(uinst.name(), "v_lshrrev_b32" | "s_lshr_b32")
                                    && other_const_arg(uinst, v) == Some(3)
                            })
                    });
                    if used_as_shr3 && let Some(r) = self.value_reg(v) {
                        cur_inst_reg_set.insert(r);
                    }
                }
            }
            for &v in &scaffolding_reads {
                if let Some(r) = self.value_reg(v) {
                    if cur_inst_reg_set.contains(&r) {
                        cur_inst_vals.insert(v);
                    } else if cur_tri_reg_set.contains(&r) {
                        cur_tri_vals.insert(v);
                    }
                }
            }
            let mut inst_byte_off_lo_roots: Vec<Value> = Vec::new();
            let mut inst_addr_hi_roots: Vec<Value> = Vec::new();
            for &v in &scaffolding_reads {
                if cur_tri_vals.contains(&v)
                    || cur_inst_vals.contains(&v)
                    || cand_t_vals.contains(&v)
                    || cand_bary_u_vals.contains(&v)
                    || cand_bary_v_vals.contains(&v)
                    || cand_ff_vals.contains(&v)
                {
                    continue;
                }
                if let Some(tag) =
                    self.classify_scaffolding_inst_addr_val(v, &cur_inst_reg_set, nodes)
                {
                    match tag {
                        BvhTag::InstByteOff(_) => inst_byte_off_lo_roots.push(v),
                        BvhTag::AddrHi => inst_addr_hi_roots.push(v),
                        _ => {}
                    }
                }
            }
            let tri_roots_vec: Vec<Value> = cur_tri_vals.iter().copied().collect();
            let inst_roots_vec: Vec<Value> = cur_inst_vals.iter().copied().collect();
            let meta = self.analyze_meta_uses(
                tlas_base,
                &anyhit_set,
                &inst_roots_vec,
                &tri_roots_vec,
                &inst_byte_off_lo_roots,
                &inst_addr_hi_roots,
                Some((tail_block, &skipped_tail_set)),
                None,
                &[],
                &HashSet::new(),
            )?;
            Some((
                cur_tri_vals,
                cur_inst_vals,
                inst_byte_off_lo_roots,
                inst_addr_hi_roots,
                meta,
            ))
        };

        let meta_attempt = try_meta(committed_tri_reg, committed_inst_reg).or_else(|| {
            if committed_tri_reg.is_some()
                && committed_inst_reg.is_some()
                && committed_tri_reg != committed_inst_reg
            {
                let res = try_meta(committed_inst_reg, committed_tri_reg)?;
                std::mem::swap(&mut committed_tri_reg, &mut committed_inst_reg);
                Some(res)
            } else {
                None
            }
        });
        let Some((
            cur_tri_vals,
            cur_inst_vals,
            inst_byte_off_lo_roots,
            inst_addr_hi_roots,
            meta_res,
        )) = meta_attempt
        else {
            fail_ah!(
                "step6 cand analyze_meta_uses failed tri_reg={committed_tri_reg:?} inst_reg={committed_inst_reg:?}"
            );
        };
        let cand_meta_loads = meta_res.loads;

        let mut dead_addr_inputs: HashSet<Value> = HashSet::new();
        dead_addr_inputs.extend(inst_byte_off_lo_roots.iter().copied());
        dead_addr_inputs.extend(inst_addr_hi_roots.iter().copied());

        // 7. Discover loop-carried user state variables (read/written inside `anyhit_set`,
        //    untouched by BVH scaffolding outside `anyhit_set`).
        let mut committed_regs: HashSet<Reg> = HashSet::new();
        committed_regs.insert(committed_t_reg);
        if let Some(r) = committed_tri_reg {
            committed_regs.insert(r);
        }
        if let Some(r) = committed_inst_reg {
            committed_regs.insert(r);
        }
        if let Some(r) = committed_bary_u_reg {
            committed_regs.insert(r);
        }
        if let Some(r) = committed_bary_v_reg {
            committed_regs.insert(r);
        }
        if let Some(r) = committed_front_face_reg {
            committed_regs.insert(r);
        }

        let mut state_vars: Vec<AnyHitStateVar> = Vec::new();
        let mut state_val_to_idx: HashMap<Value, usize> = HashMap::new();

        for phi in &self.p.blocks[entry_block].phis {
            if !matches!(phi.reg, Reg::V(_)) || committed_regs.contains(&phi.reg) {
                continue;
            }
            if let Some((init, next, scaff_vals)) =
                self.match_anyhit_state_var(phi, nodes, entry_block, &anyhit_set, tail_block)
            {
                // Only treat `phi` as a real loop-carried state variable if `anyhit_set` actually
                // reads it (not just a dead implicit guarded overwrite) OR if `phi.reg` is read
                // as an operand after the loop. Dead local any-hit scratch temps (like `v63`/`v64`)
                // must NOT become fake `state_vars` that pull in earlier loops' dead VGPRs!
                let read_in_anyhit = scaff_vals.iter().any(|sv| {
                    scaffolding_reads.contains(sv)
                        && !self.is_dead_implicit_guarded_read(
                            *sv,
                            anyhit_entry,
                            &anyhit_set,
                            tail_block,
                            &skipped_tail_set,
                        )
                });
                let read_post_loop = scaff_vals.iter().any(|sv| {
                    self.uses[sv.0 as usize].iter().any(|&(ub, uidx)| {
                        !nodes.contains(&ub)
                            && uidx.is_some_and(|ui| {
                                let uinst = &self.p.blocks[ub].insts[ui];
                                let ops = operand_reads(self.p, uinst);
                                uinst
                                    .reads
                                    .iter()
                                    .any(|&(r, rv)| rv == *sv && ops.contains(&r))
                            })
                    })
                });
                // Or read after the loop through joins only (a word the AnyHit code writes and
                // never reads itself: the id of the nearest hit of some kind, kept for later).
                let read_post_loop = read_post_loop || self.joins_to_read_outside(&scaff_vals.iter().copied().collect::<Vec<_>>(), nodes);
                if !read_in_anyhit && !read_post_loop {
                    continue;
                }
                let idx = state_vars.len();
                state_vars.push(AnyHitStateVar {
                    init,
                    next,
                    reg: phi.reg,
                });
                for sv in scaff_vals {
                    state_val_to_idx.insert(sv, idx);
                }
            }
        }

        // 8. Classify every scaffolding SSA value read inside `anyhit_set`.
        let mut inputs: Vec<(Value, CandidateInput)> = Vec::new();
        let mut sorted_reads: Vec<Value> = scaffolding_reads.into_iter().collect();
        sorted_reads.sort_unstable();
        for v in sorted_reads {
            if cand_t_vals.contains(&v) {
                inputs.push((v, CandidateInput::RayT));
            } else if cand_bary_u_vals.contains(&v) {
                inputs.push((v, CandidateInput::Bary(0)));
            } else if cand_bary_v_vals.contains(&v) {
                inputs.push((v, CandidateInput::Bary(1)));
            } else if cand_ff_vals.contains(&v) {
                inputs.push((v, CandidateInput::FrontFace));
            } else if cur_tri_vals.contains(&v) || cur_inst_vals.contains(&v) {
                inputs.push((v, CandidateInput::Constant(1)));
            } else if dead_addr_inputs.contains(&v) {
                inputs.push((v, CandidateInput::Constant(0)));
            } else if let Word::Imm(k) = self.copy_word(Word::Ssa(v)) {
                inputs.push((v, CandidateInput::Constant(k)));
            } else if let Some(&sidx) = state_val_to_idx.get(&v) {
                inputs.push((v, CandidateInput::StateVar(sidx)));
            } else if self.is_dead_implicit_guarded_read(
                v,
                anyhit_entry,
                &anyhit_set,
                tail_block,
                &skipped_tail_set,
            ) {
                // Scratch VGPR only touched as the implicit old-value of a guarded overwrite
                // whose result is never operand-read in lanes where the guard was false!
                // Check this BEFORE `is_unchanged_copy` so dead guarded reads don't create
                // spurious cross-loop dependencies on earlier loops' dead scratch VGPRs!
                inputs.push((v, CandidateInput::Constant(0)));
            } else {
                let input = self.is_unchanged_copy(v, nodes).and_then(|w| match w {
                    Word::Imm(k) => Some(CandidateInput::Constant(k)),
                    Word::Ssa(pre)
                        if self.def_block(pre).is_some_and(|b| {
                            !nodes.contains(&b) && self.dominates(b, entry_block)
                        }) =>
                    {
                        Some(CandidateInput::CopyOf(pre))
                    }
                    _ => None,
                })?;
                inputs.push((v, input));
            }
        }

        // 9. Verify every `Atom` referenced inside `anyhit_set` (guards, exits, phi_masks, masks)
        //    defined in `nodes \ anyhit_set` is provably constant on `reach[anyhit_entry]`.
        let Some(const_lane_atoms) = self.check_anyhit_atoms(
            &anyhit_set,
            anyhit_entry,
            tail_block,
            &skipped_tail_set,
            accept_mask,
            nodes,
        ) else {
            fail_ah!("step9 check_anyhit_atoms failed");
        };

        let mut body_blocks: Vec<usize> = anyhit_set.into_iter().collect();
        body_blocks.sort_by_key(|&b| self.rpo[b]);

        Some(TriangleHitInfo {
            hit_block,
            opacity_block: Some(opacity_block),
            accept_first_hit,
            t_min,
            committed_t_reg,
            committed_tri_reg,
            committed_inst_reg,
            committed_bary_u_reg,
            committed_bary_v_reg,
            committed_front_face_reg,
            mode: HitMode::AnyHit(AnyHitInfo {
                opacity_block,
                entry_block: anyhit_entry,
                tail_block,
                body_blocks,
                skipped_tail_insts,
                accept_mask,
                accept_invert,
                accept_first_hit,
                inputs,
                const_lane_atoms,
                state_vars,
                cand_meta_loads,
            }),
        })
    }

    /// Returns `true` if `root` is NEVER directly operand-read in `scope`, and for every
    /// guarded VGPR overwrite where `root` is an implicit old-value read, the surviving
    /// `!guard` lanes never reach any operand read inside `scope`.
    fn is_dead_implicit_guarded_read(
        &self,
        root: Value,
        anyhit_entry: usize,
        scope: &HashSet<usize>,
        tail_block: usize,
        skipped_tail_set: &HashSet<usize>,
    ) -> bool {
        let entry_reach = self.st.reach[anyhit_entry];
        let init_facts = if entry_reach == Bool::TRUE {
            Vec::new()
        } else {
            vec![(entry_reach, true)]
        };
        let mut seen: HashSet<(Value, Vec<(Bool, bool)>)> = HashSet::new();
        let mut work: Vec<(Value, Vec<(Bool, bool)>)> = vec![(root, init_facts)];
        let mut steps = 0usize;
        while let Some((v, facts)) = work.pop() {
            steps += 1;
            if steps > 128 {
                return false;
            }
            if !seen.insert((v, facts.clone())) {
                continue;
            }
            for &(b, idx_opt) in &self.uses[v.0 as usize] {
                if !scope.contains(&b) {
                    continue;
                }
                let Some(i) = idx_opt else {
                    for phi in &self.p.blocks[b].phis {
                        if !phi.args.contains(&v) {
                            continue;
                        }
                        if let Some(margs) = self.st.phi_masks.get(&phi.value) {
                            for (&arg, &mb) in phi.args.iter().zip(margs) {
                                if arg != v {
                                    continue;
                                }
                                let mut next_facts = facts.clone();
                                if mb != Bool::TRUE && !next_facts.contains(&(mb, true)) {
                                    next_facts.push((mb, true));
                                }
                                if self.bools_meet(&next_facts) {
                                    work.push((phi.value, next_facts));
                                }
                            }
                        } else {
                            for (&pred, &arg) in self.p.blocks[b].preds.iter().zip(&phi.args) {
                                if arg != v {
                                    continue;
                                }
                                let next_facts = self.edge_facts(pred, b, &facts);
                                if self.bools_meet(&next_facts) {
                                    work.push((phi.value, next_facts));
                                }
                            }
                        }
                    }
                    continue;
                };
                if b == tail_block && skipped_tail_set.contains(&i) {
                    continue;
                }
                let inst = &self.p.blocks[b].insts[i];
                let ops = operand_reads(self.p, inst);
                let is_op_read = inst
                    .reads
                    .iter()
                    .any(|&(r, rv)| rv == v && ops.contains(&r));
                if is_op_read {
                    let mut check = facts.clone();
                    check.push((self.st.reach[b], true));
                    if let Some(g) = self.st.guards[b][i] {
                        check.push((g, true));
                    } else if inst.name().starts_with("v_cmp_")
                        && let Some(eg) = self.same_exec_scope_guard(b, i)
                    {
                        check.push((eg, true));
                    }
                    if self.bools_meet(&check) {
                        return false;
                    }
                    continue;
                }
                if let Some(g) = self.st.guards[b][i] {
                    let mut next_facts = facts.clone();
                    if !next_facts.contains(&(g, false)) {
                        next_facts.push((g, false));
                    }
                    if self.bools_meet(&next_facts) {
                        for &(r, rv) in &inst.reads {
                            if rv == v
                                && let Some(w) = inst.write(r)
                            {
                                work.push((w, next_facts.clone()));
                            }
                        }
                    }
                }
            }
        }
        true
    }

    fn collect_anyhit_scaffolding_reads(
        &self,
        anyhit_set: &HashSet<usize>,
        tail_block: usize,
        skipped_tail_set: &HashSet<usize>,
        nodes: &HashSet<usize>,
    ) -> HashSet<Value> {
        let mut out = HashSet::new();
        for &b in anyhit_set {
            for phi in &self.p.blocks[b].phis {
                for &arg in &phi.args {
                    if self
                        .def_block(arg)
                        .is_some_and(|db| nodes.contains(&db) && !anyhit_set.contains(&db))
                    {
                        out.insert(arg);
                    }
                }
            }
            for (i, inst) in self.p.blocks[b].insts.iter().enumerate() {
                if b == tail_block && skipped_tail_set.contains(&i) {
                    continue;
                }
                let ops = operand_reads(self.p, inst);
                let guarded = self.st.guards[b][i].is_some();
                for &(r, v) in &inst.reads {
                    let needed = match r {
                        Reg::S(c) if c == EXEC || c == EXEC + 1 => false,
                        Reg::V(_) => ops.contains(&r) || guarded,
                        _ => true,
                    };
                    if needed
                        && self
                            .def_block(v)
                            .is_some_and(|db| nodes.contains(&db) && !anyhit_set.contains(&db))
                    {
                        out.insert(v);
                    }
                }
            }
        }
        out
    }

    /// Recognises Template B's pre-computed `(cur_inst >> 3) << 6` lo/hi address words
    /// passed from the outer TLAS loop into the any-hit body (e.g. `s40:s41` in `035`).
    fn classify_scaffolding_inst_addr_val(
        &self,
        v: Value,
        cur_inst_regs: &HashSet<Reg>,
        nodes: &HashSet<usize>,
    ) -> Option<BvhTag> {
        let mut cur = v;
        for _ in 0..6 {
            let def = self.defs.get(cur.0 as usize).copied().flatten()?;
            match def {
                Def::Phi(b, pi) if nodes.contains(&b) => {
                    let phi = &self.p.blocks[b].phis[pi];
                    let next = phi.args.iter().copied().find(|&a| a != cur)?;
                    cur = next;
                }
                Def::Inst(b, i) if nodes.contains(&b) => {
                    let inst = &self.p.blocks[b].insts[i];
                    match inst.name() {
                        "s_mov_b32" | "v_mov_b32" => cur = single_reg_src(inst)?,
                        "s_lshl_b64" | "v_lshlrev_b64" => {
                            let is_shl6 = has_const_operand(inst, 6);
                            if !is_shl6 {
                                return None;
                            }
                            let is_hi = inst.writes.get(1).is_some_and(|&(_, w)| w == cur);
                            // Verify low input comes from `inst_node >> 3`.
                            let lo_in = inst.reads.first().map(|&(_, rv)| rv)?;
                            if let Some((_, ldi)) = self.def_inst(lo_in)
                                && matches!(ldi.name(), "s_lshr_b32" | "v_lshrrev_b32")
                                && has_const_operand(ldi, 3)
                                && other_val_from_const_op(ldi, 3).is_some_and(|nv| {
                                    self.value_reg(nv)
                                        .is_some_and(|r| cur_inst_regs.contains(&r))
                                })
                            {
                                return Some(if is_hi {
                                    BvhTag::AddrHi
                                } else {
                                    BvhTag::InstByteOff(0)
                                });
                            }
                            return None;
                        }
                        _ => return None,
                    }
                }
                _ => return None,
            }
        }
        None
    }

    /// Checks whether `phi` at `entry_block` is a loop-carried user state variable updated
    /// ONLY inside `anyhit_set` (untouched by BVH scaffolding).
    fn match_anyhit_state_var(
        &self,
        phi: &crate::ir::Phi,
        nodes: &HashSet<usize>,
        entry_block: usize,
        anyhit_set: &HashSet<usize>,
        tail_block: usize,
    ) -> Option<(RayInput, Value, HashSet<Value>)> {
        // Must have a unique pre-loop init dominating `entry_block`.
        let init = self.pre_loop_input(phi.value, nodes, entry_block, 0)?;
        if let RayInput::Val(iv) = init {
            let db = self.def_block(iv)?;
            if nodes.contains(&db) || !self.dominates(db, entry_block) {
                return None;
            }
        }

        // Trace backward from back-edges of `phi` through `nodes \ anyhit_set` (PHIs and `v_mov_b32`
        // copies only). Every path must end at EITHER `phi.value` OR a SINGLE `next` inside `anyhit_set`.
        let mut scaff_vals: HashSet<Value> = HashSet::new();
        scaff_vals.insert(phi.value);
        let mut visited: HashSet<Value> = HashSet::new();
        visited.insert(phi.value);
        let mut work: Vec<Value> = Vec::new();
        for (&pred, &arg) in self.p.blocks[entry_block].preds.iter().zip(&phi.args) {
            if nodes.contains(&pred) && arg != phi.value {
                work.push(arg);
            }
        }

        let mut next_val: Option<Value> = None;
        while let Some(v) = work.pop() {
            if !visited.insert(v) {
                continue;
            }
            let def = self.defs.get(v.0 as usize).copied().flatten()?;
            match def {
                Def::Input(_) => return None,
                Def::Phi(b, pi) => {
                    if anyhit_set.contains(&b) {
                        if let Some(prev) = next_val {
                            if prev != v {
                                return None;
                            }
                        } else {
                            next_val = Some(v);
                        }
                        continue;
                    }
                    if !nodes.contains(&b) {
                        return None;
                    }
                    scaff_vals.insert(v);
                    for &arg in &self.p.blocks[b].phis[pi].args {
                        if !visited.contains(&arg) {
                            work.push(arg);
                        }
                    }
                }
                Def::Inst(b, i) => {
                    if anyhit_set.contains(&b) {
                        if let Some(prev) = next_val {
                            if prev != v {
                                return None;
                            }
                        } else {
                            next_val = Some(v);
                        }
                        continue;
                    }
                    if !nodes.contains(&b) {
                        return None;
                    }
                    let inst = &self.p.blocks[b].insts[i];
                    if inst.name() == "v_mov_b32"
                        && let Some(src) = single_reg_src(inst)
                    {
                        scaff_vals.insert(v);
                        if !visited.contains(&src) {
                            work.push(src);
                        }
                        continue;
                    }
                    return None;
                }
            }
        }

        let next = next_val?;
        // `next` must dominate `tail_block` so we can read it at the end of `tail_block`.
        let next_blk = self.def_block(next)?;
        if !anyhit_set.contains(&next_blk) || !self.dominates(next_blk, tail_block) {
            return None;
        }
        // Also collect any forward PHI/copy of `phi.value` in `nodes \ anyhit_set` before `anyhit_set`.
        let fwd = self.forward_phi_closure(phi.value, nodes, Some(anyhit_set));
        for v in fwd {
            if self
                .def_block(v)
                .is_some_and(|db| nodes.contains(&db) && !anyhit_set.contains(&db))
            {
                scaff_vals.insert(v);
            }
        }
        Some((init, next, scaff_vals))
    }

    fn check_anyhit_atoms(
        &self,
        anyhit_set: &HashSet<usize>,
        anyhit_entry: usize,
        tail_block: usize,
        skipped_tail_set: &HashSet<usize>,
        accept_mask: Value,
        nodes: &HashSet<usize>,
    ) -> Option<Vec<(Value, bool)>> {
        let mut bools_to_check: Vec<Bool> = Vec::new();
        if let Some(&bm) = self.st.masks.get(&accept_mask) {
            bools_to_check.push(bm);
        }
        for &b in anyhit_set {
            if b != tail_block
                && let LaneExit::Branch { when, .. } = self.st.exits[b]
            {
                bools_to_check.push(when);
            }
            for phi in &self.p.blocks[b].phis {
                if let Some(margs) = self.st.phi_masks.get(&phi.value) {
                    bools_to_check.extend(margs.iter().copied());
                }
            }
            for (i, inst) in self.p.blocks[b].insts.iter().enumerate() {
                if b == tail_block && skipped_tail_set.contains(&i) {
                    continue;
                }
                if let Some(g) = self.st.guards[b][i] {
                    bools_to_check.push(g);
                }
                for &(_, v) in &inst.reads {
                    if let Some(&bm) = self.st.masks.get(&v) {
                        bools_to_check.push(bm);
                    }
                }
            }
        }

        let entry_reach = self.st.reach[anyhit_entry];
        // Find every atom (scaffolding or pre-loop) forced constant by `entry_reach` alone.
        let mut fixed_atoms: HashMap<Atom, bool> = HashMap::new();
        for atom in self.st.bools.support(entry_reach) {
            let can_f = bdd_can_reach_true_with(&self.st.bools, entry_reach, atom, false);
            let can_t = bdd_can_reach_true_with(&self.st.bools, entry_reach, atom, true);
            match (can_t, can_f) {
                (true, false) => {
                    fixed_atoms.insert(atom, true);
                }
                (false, true) => {
                    fixed_atoms.insert(atom, false);
                }
                _ => {}
            }
        }
        // Also collect every scaffolding `Atom::Lane(av)` forced constant via `st.masks` under `entry_reach`.
        let mut resolved: HashMap<Value, bool> = HashMap::new();
        let mut pending_scaff_lane: Vec<(Bool, Value)> = Vec::new();

        for &bm in &bools_to_check {
            for atom in self.st.bools.support(bm) {
                let Some(av) = atom_value(atom) else {
                    continue;
                };
                if !self
                    .def_block(av)
                    .is_some_and(|db| nodes.contains(&db) && !anyhit_set.contains(&db))
                {
                    continue;
                }
                let Atom::Lane(_) = atom else {
                    return None;
                };
                if let Some(&val) = fixed_atoms.get(&atom) {
                    resolved.insert(av, val);
                    continue;
                }
                if resolved.contains_key(&av) {
                    continue;
                }
                let &atom_bool = self.st.masks.get(&av)?;
                let can_be_false = self.bools_meet(&[(entry_reach, true), (atom_bool, false)]);
                let can_be_true = self.bools_meet(&[(entry_reach, true), (atom_bool, true)]);
                match (can_be_true, can_be_false) {
                    (true, false) => {
                        fixed_atoms.insert(atom, true);
                        resolved.insert(av, true);
                    }
                    (false, true) => {
                        fixed_atoms.insert(atom, false);
                        resolved.insert(av, false);
                    }
                    _ => {
                        pending_scaff_lane.push((bm, av));
                    }
                }
            }
        }
        // Any remaining scaffolding `Atom::Lane(av)` is allowed ONLY if it is unreachable in `bm`
        // once `fixed_atoms` are substituted (e.g. old `vcc_lo` preserved in `!reach[tail]` lanes).
        for (bm, av) in pending_scaff_lane {
            if resolved.contains_key(&av) {
                continue;
            }
            let live_support = bdd_support_under_fixed(&self.st.bools, bm, &fixed_atoms);
            if !live_support.contains(&Atom::Lane(av)) {
                resolved.insert(av, false);
                continue;
            }
            return None;
        }
        let mut out: Vec<(Value, bool)> = resolved.into_iter().collect();
        out.sort_unstable_by_key(|&(v, _)| v);
        Some(out)
    }

    fn pre_loop_const(&self, v: Value, nodes: &HashSet<usize>, entry_block: usize) -> Option<u32> {
        let pre = self.pre_loop_value(v, nodes, entry_block, 0)?;
        self.const_under(pre, 0, self.st.reach[entry_block])
    }

    /// Evaluates compile-time constant integer values (including `s_brev_b32`, `s_movk_i32`, etc.).
    fn eval_const(&self, v: Value, depth: u32) -> Option<u32> {
        self.const_under(v, depth, Bool::TRUE)
    }

    fn const_under(&self, v: Value, depth: u32, lanes: Bool) -> Option<u32> {
        if depth > 8 {
            return None;
        }
        if let Some(Def::Phi(b, i)) = self.defs[v.0 as usize] {
            let mut common = None;
            for &arg in &self.p.blocks[b].phis[i].args {
                if arg == v {
                    continue;
                }
                let k = self.const_under(arg, depth + 1, lanes)?;
                if common.replace(k).is_some_and(|other| other != k) {
                    return None;
                }
            }
            return common;
        }
        let ((b, i), inst) = self.def_inst(v)?;
        let &(reg, result) = inst.writes.first()?;
        if result != v || !address::plain(inst) {
            return None;
        }
        let result = match inst.name() {
            "s_mov_b32" | "v_mov_b32" => {
                let src = first_src_operand(inst)?;
                if let Some(k) = const_operand(src) {
                    Some(k)
                } else {
                    operand_val(inst, src).and_then(|x| self.const_under(x, depth + 1, lanes))
                }
            }
            "s_movk_i32" => {
                let Fields::Sop { imm: Some(imm), .. } = &inst.fields else {
                    return None;
                };
                Some(*imm as i16 as i32 as u32)
            }
            "s_brev_b32" => {
                let src = first_src_operand(inst)?;
                let k = const_operand(src).or_else(|| {
                    operand_val(inst, src).and_then(|x| self.const_under(x, depth + 1, lanes))
                })?;
                Some(k.reverse_bits())
            }
            "s_not_b32" | "v_not_b32" => {
                let src = first_src_operand(inst)?;
                let k = const_operand(src).or_else(|| {
                    operand_val(inst, src).and_then(|x| self.const_under(x, depth + 1, lanes))
                })?;
                Some(!k)
            }
            _ => None,
        }?;
        // A predicated write proves a constant only if the preserved value agrees.
        if let Some(guard) = self.st.guards[b][i]
            && self.bools_meet(&[(lanes, true), (guard, false)])
            && inst
                .read(reg)
                .and_then(|old| self.const_under(old, depth + 1, lanes))
                != Some(result)
        {
            return None;
        }
        Some(result)
    }

    /// Extracts `RAY_FLAG_*` from the loop's opacity, face-culling, accept-first-hit, and procedural checks.
    fn extract_ray_flags(
        &self,
        nodes: &HashSet<usize>,
        tri_hit: &TriangleHitInfo,
        header: usize,
        primary_bvh: Site,
        tri_bvh: Site,
    ) -> Option<RayInput> {
        if tri_hit
            .opacity_block
            .is_some_and(|b| self.hoisted_opacity_gate(tri_hit.hit_block, b).is_some())
        {
            return why(
                self.shadow_flags(nodes, tri_hit, header, primary_bvh, tri_bvh),
                || "flags: the shadow form's flag word (hoisted opacity gate) not traced".into(),
            )
            .map(RayInput::Val);
        }
        let anyhit_set: HashSet<usize> = match &tri_hit.mode {
            HitMode::AnyHit(ah) => ah.body_blocks.iter().copied().collect(),
            _ => HashSet::new(),
        };

        let mut flags = ray_flag::FORCE_OPAQUE;
        if tri_hit.accept_first_hit {
            flags |= ray_flag::ACCEPT_FIRST_HIT_AND_END_SEARCH;
        }

        // Opacity mode:
        // - No `v_bfe_u32 _, flags, 4, 2` in scaffolding -> `RAY_FLAG_FORCE_OPAQUE`.
        // - In a block strictly dominating `hit_block` gating `hit_block` -> `RAY_FLAG_CULL_NON_OPAQUE`.
        // - In `tri_hit.opacity_block` (FrontBackTrack / AnyHit) -> decode bits 5:4 from instance-entry
        //   `v_bfi_b32 flags, 60, (packed << 2), _`:
        //     - `packed` ORs constant `8` -> `RAY_FLAG_FORCE_NON_OPAQUE`
        //     - `packed` ORs constant `4` -> `RAY_FLAG_FORCE_OPAQUE`
        //     - `packed` ORs `(inst_word1 & 12)` -> `RAY_FLAG_NONE`
        let mut opacity_flag_override: Option<u32> = None;
        for &b in nodes {
            if anyhit_set.contains(&b) {
                continue;
            }
            for inst in &self.p.blocks[b].insts {
                if inst.name() != "v_bfe_u32" {
                    continue;
                }
                let Fields::Valu(f) = &inst.fields else {
                    continue;
                };
                if f.src.len() < 3
                    || const_operand(&f.src[1]) != Some(4)
                    || const_operand(&f.src[2]) != Some(2)
                {
                    continue;
                }
                let &(_, bfe_val) = inst.writes.first()?;
                if Some(b) == tri_hit.opacity_block {
                    let op_flag = why(self.decode_instance_opacity_flag(nodes, &anyhit_set), || {
                        "flags: instance opacity bits not decoded".into()
                    })?;
                    if let Some(prev) = opacity_flag_override
                        && prev != op_flag
                    {
                        return None;
                    }
                    opacity_flag_override = Some(op_flag);
                    continue;
                }
                // Must dominate `hit_block` (strictly) and gate `hit_block` on `((tri_w0 & 1) | inst_op) == 1`.
                if b == tri_hit.hit_block || !self.dominates(b, tri_hit.hit_block) {
                    return why(None, || format!("flags: opacity bits read in B{b}, not a gate before the hit block"));
                }
                let mut op_val = None;
                for &(ub, ui) in &self.uses[bfe_val.0 as usize] {
                    if ub != b {
                        continue;
                    }
                    let Some(idx) = ui else { continue };
                    let uinst = &self.p.blocks[ub].insts[idx];
                    if uinst.name() == "v_and_or_b32"
                        && let Fields::Valu(uf) = &uinst.fields
                        && uf.src.len() >= 3
                        && const_operand(&uf.src[1]) == Some(1)
                        && operand_val(uinst, &uf.src[2]) == Some(bfe_val)
                    {
                        op_val = uinst.writes.first().map(|&(_, w)| w);
                    }
                }
                let op_val = why(op_val, || format!("flags: opacity bits in B{b} not ((w0 & 1) | bits)"))?;
                let mut gated_opaque = false;
                for &(ub, ui) in &self.uses[op_val.0 as usize] {
                    if ub != b {
                        continue;
                    }
                    let Some(idx) = ui else { continue };
                    let uinst = &self.p.blocks[ub].insts[idx];
                    if uinst.name() == "v_cmp_eq_u32"
                        && has_const_operand(uinst, 1)
                        && let Some(&(_, mask_val)) = uinst.writes.first()
                    {
                        for &(mb, mi) in &self.uses[mask_val.0 as usize] {
                            if mb != b {
                                continue;
                            }
                            let Some(midx) = mi else { continue };
                            let minst = &self.p.blocks[mb].insts[midx];
                            if matches!(minst.name(), "s_and_saveexec_b32" | "s_and_saveexec_b64") {
                                gated_opaque = true;
                            }
                        }
                    }
                }
                if !gated_opaque {
                    return why(None, || format!("flags: opacity test in B{b} gates no saveexec"));
                }
                opacity_flag_override = Some(ray_flag::CULL_NON_OPAQUE);
            }
        }
        if let Some(op_flag) = opacity_flag_override {
            flags = (flags & !ray_flag::FORCE_OPAQUE) | op_flag;
        }

        // Face culling: scan only BVH scaffolding blocks (never inside preserved any-hit body).
        let mut cull_flag: Option<u32> = None;
        let mut skip_procedural = false;

        for &b in nodes {
            if anyhit_set.contains(&b) {
                continue;
            }
            for inst in &self.p.blocks[b].insts {
                if matches!(inst.name(), "v_cmp_ne_u32" | "v_cmpx_ne_u32")
                    && let Fields::Valu(f) = &inst.fields
                    && f.src.len() >= 2
                    && (const_operand(&f.src[0]) == Some(7) || const_operand(&f.src[1]) == Some(7))
                {
                    skip_procedural = true;
                }
                if inst.name() != "v_mul_i32_i24" || b == tri_hit.hit_block {
                    continue;
                }
                let Fields::Valu(f) = &inst.fields else {
                    continue;
                };
                if f.sdwa.is_some() || f.src.len() < 2 {
                    continue;
                }
                let k = const_operand(&f.src[0]).or_else(|| const_operand(&f.src[1]));
                let Some(k) = k else {
                    let is_sign_norm = f.src[..2].iter().any(|op| {
                        operand_val(inst, op)
                            .and_then(|v| self.def_inst(v))
                            .is_some_and(|(_, di)| {
                                matches!(di.name(), "v_and_b32" | "s_and_b32")
                                    && has_const_operand(di, 1)
                            })
                    });
                    if !is_sign_norm {
                        return why(None, || format!("flags: face test at {:#x} not by a constant", inst.machine.offset));
                    }
                    continue;
                };
                let mapped = match k {
                    0 => 0,
                    1 => ray_flag::CULL_BACK_FACING_TRIANGLES,
                    0xFFFF_FFFF => ray_flag::CULL_FRONT_FACING_TRIANGLES,
                    _ => return why(None, || format!("flags: face test at {:#x} by {k:#x}", inst.machine.offset)),
                };
                if let Some(prev) = cull_flag
                    && prev != mapped
                {
                    return why(None, || "flags: two face tests that differ".into());
                }
                cull_flag = Some(mapped);
            }
        }

        flags |= cull_flag.unwrap_or(0);
        if skip_procedural {
            flags |= ray_flag::SKIP_PROCEDURAL_PRIMITIVES;
        }
        Some(RayInput::Const(flags))
    }

    /// Decodes the opacity flag written into bits `5:4` via `v_bfi_b32 flags, 60, (packed << 2), _`.
    fn decode_instance_opacity_flag(
        &self,
        nodes: &HashSet<usize>,
        anyhit_set: &HashSet<usize>,
    ) -> Option<u32> {
        let mut found: Option<u32> = None;
        for &b in nodes {
            if anyhit_set.contains(&b) {
                continue;
            }
            for inst in &self.p.blocks[b].insts {
                if inst.name() != "v_bfi_b32" {
                    continue;
                }
                let Fields::Valu(f) = &inst.fields else {
                    continue;
                };
                if f.src.len() < 3 || const_operand(&f.src[0]) != Some(60) {
                    continue;
                }
                let shifted_v = operand_val(inst, &f.src[1])?;
                let (_, sh_inst) = self.def_inst(shifted_v)?;
                if sh_inst.name() != "v_lshlrev_b32" || !has_const_operand(sh_inst, 2) {
                    return None;
                }
                let packed_v = other_val_from_const_op(sh_inst, 2)?;
                let (_, pk_inst) = self.def_inst(packed_v)?;
                let op_flag = match pk_inst.name() {
                    "v_and_or_b32" => {
                        let Fields::Valu(pf) = &pk_inst.fields else {
                            return None;
                        };
                        if pf.src.len() < 3 || const_operand(&pf.src[1]) != Some(3) {
                            return None;
                        }
                        if let Some(k) = const_operand(&pf.src[2]) {
                            match k {
                                8 => ray_flag::FORCE_NON_OPAQUE,
                                4 => ray_flag::FORCE_OPAQUE,
                                _ => return None,
                            }
                        } else if let Some(ov) = operand_val(pk_inst, &pf.src[2])
                            && self.is_inst_opacity_mask_12(ov)
                        {
                            ray_flag::NONE
                        } else {
                            return None;
                        }
                    }
                    "v_or_b32" => {
                        if let Some(k) = other_const_arg_any(pk_inst) {
                            match k {
                                8 => ray_flag::FORCE_NON_OPAQUE,
                                4 => ray_flag::FORCE_OPAQUE,
                                _ => return None,
                            }
                        } else if pk_inst
                            .reads
                            .iter()
                            .any(|&(_, rv)| self.is_inst_opacity_mask_12(rv))
                        {
                            ray_flag::NONE
                        } else {
                            return None;
                        }
                    }
                    _ => return None,
                };
                if let Some(prev) = found
                    && prev != op_flag
                {
                    return None;
                }
                found = Some(op_flag);
            }
        }
        found
    }

    fn is_inst_opacity_mask_12(&self, v: Value) -> bool {
        let Some((_, di)) = self.def_inst(v) else {
            return false;
        };
        if !matches!(di.name(), "v_and_b32" | "s_and_b32") {
            return false;
        }
        if has_const_operand(di, 12) {
            return true;
        }
        let Some((a, b)) = two_src_operands(di) else {
            return false;
        };
        operand_val(di, a).and_then(|x| self.eval_const(x, 0)) == Some(12)
            || operand_val(di, b).and_then(|x| self.eval_const(x, 0)) == Some(12)
    }

    /// Extracts the 8-bit `InstanceInclusionMask` tested against `inst_word0` (bits `31:24`).
    fn extract_instance_mask(
        &self,
        template: RayTemplate,
        nodes: &HashSet<usize>,
        entry_block: usize,
    ) -> Option<RayInput> {
        let mut word0_candidates: Vec<Value> = Vec::new();
        for &b in nodes {
            for inst in &self.p.blocks[b].insts {
                let n = inst.name();
                match template {
                    RayTemplate::Bvh64 if n == "global_load_dwordx4" => {
                        let Fields::Flat {
                            addr: Some(Operand::Vector { reg, .. }),
                            offset,
                            ..
                        } = &inst.fields
                        else {
                            continue;
                        };
                        let is_off48 = *offset == 48
                            || inst
                                .read(Reg::V(*reg))
                                .is_some_and(|addr_lo| self.addr_has_offset_48(addr_lo, 0));
                        if is_off48 && let Some(&(_, w0)) = inst.writes.first() {
                            word0_candidates.push(w0);
                        }
                    }
                    RayTemplate::Bvh32SharedTlas if n == "s_load_dwordx4" => {
                        let Fields::Smem {
                            base: Operand::Scalar { code, .. },
                            offset,
                            soffset,
                            ..
                        } = &inst.fields
                        else {
                            continue;
                        };
                        let off = *offset + const_operand(soffset).unwrap_or(0) as i32;
                        let is_off48 = off == 48
                            || (off == 0
                                && inst
                                    .read(Reg::S(*code))
                                    .is_some_and(|base_lo| self.addr_has_offset_48(base_lo, 0)));
                        if is_off48 && let Some(&(_, w0)) = inst.writes.first() {
                            word0_candidates.push(w0);
                        }
                    }
                    _ => {}
                }
            }
        }

        let mut found: Option<RayInput> = None;
        for w0 in word0_candidates {
            if let Some(mask) = self.decode_instance_mask_from_word0(w0, nodes, entry_block) {
                if let Some(prev) = found {
                    if prev != mask {
                        return None;
                    }
                } else {
                    found = Some(mask);
                }
            }
        }
        found
    }

    fn addr_has_offset_48(&self, v: Value, depth: u32) -> bool {
        if depth > 8 {
            return false;
        }
        let Some((_, inst)) = self.def_inst(v) else {
            return false;
        };
        if matches!(
            inst.name(),
            "s_mov_b32" | "v_mov_b32" | "v_readfirstlane_b32" | "v_readlane_b32"
        ) {
            return single_reg_src(inst).is_some_and(|s| self.addr_has_offset_48(s, depth + 1));
        }
        if inst.name() == "v_cndmask_b32"
            && let Fields::Valu(f) = &inst.fields
            && f.src.len() >= 2
        {
            return f.src[..2].iter().any(|op| {
                operand_val(inst, op).is_some_and(|s| self.addr_has_offset_48(s, depth + 1))
            });
        }
        if matches!(inst.name(), "s_cselect_b32" | "s_cselect_b64")
            && let Fields::Sop { src, .. } = &inst.fields
            && src.len() >= 2
        {
            return src[..2].iter().any(|op| {
                operand_val(inst, op).is_some_and(|s| self.addr_has_offset_48(s, depth + 1))
            });
        }
        matches!(
            inst.name(),
            "v_or_b32" | "v_add_nc_u32" | "v_add_co_u32" | "s_or_b32" | "s_add_u32"
        ) && has_const_operand(inst, 48)
    }

    fn decode_instance_mask_from_word0(
        &self,
        w0: Value,
        nodes: &HashSet<usize>,
        entry_block: usize,
    ) -> Option<RayInput> {
        // BFS through simple copies and join PHIs of `w0` within `nodes`.
        let mut seen = HashSet::new();
        let mut work = vec![w0];
        while let Some(cur) = work.pop() {
            if !seen.insert(cur) {
                continue;
            }
            for &(b, idx_opt) in &self.uses[cur.0 as usize] {
                if !nodes.contains(&b) {
                    continue;
                }
                let Some(i) = idx_opt else {
                    for phi in &self.p.blocks[b].phis {
                        if phi.args.contains(&cur) {
                            work.push(phi.value);
                        }
                    }
                    continue;
                };
                let inst = &self.p.blocks[b].insts[i];
                let n = inst.name();
                if matches!(n, "s_mov_b32" | "v_mov_b32") {
                    if let Some(&(_, dst)) = inst.writes.first() {
                        work.push(dst);
                    }
                    continue;
                }
                if let Some(mask) = self.match_mask_op(inst, cur, nodes, entry_block) {
                    return Some(mask);
                }
            }
        }
        None
    }

    fn match_mask_op(
        &self,
        inst: &Inst,
        w0: Value,
        nodes: &HashSet<usize>,
        entry_block: usize,
    ) -> Option<RayInput> {
        let n = inst.name();
        match n {
            // 1. `and(w0, mask_shifted)`
            "v_and_b32" | "s_and_b32" => {
                if let Some(k) = other_const_arg(inst, w0) {
                    let m = k >> 24;
                    return (m != 0).then_some(RayInput::Const(m));
                }
                let other_v = other_val_arg(inst, w0)?;
                if let Some(k) = self.eval_const(other_v, 0) {
                    let m = k >> 24;
                    return (m != 0).then_some(RayInput::Const(m));
                }
                // Check if `other_v` is `shl(raw_mask, 24)` defined outside the loop.
                if let Some(raw) = self.unshifted_mask_24(other_v, nodes, entry_block) {
                    return Some(RayInput::Val(raw));
                }
                let pre = self.pre_loop_value(other_v, nodes, entry_block, 0)?;
                let db = self.def_block(pre)?;
                (!nodes.contains(&db) && self.dominates(db, entry_block))
                    .then_some(RayInput::ShiftedMask(pre))
            }
            // 2. `lshr(w0, shift)` with `shift in 24..=31`
            "v_lshrrev_b32" | "s_lshr_b32" => {
                let shift = other_const_arg(inst, w0)?;
                if !(24..=31).contains(&shift) {
                    return None;
                }
                let dst = inst.writes.first()?.1;
                // Check whether `dst` is ANDed with 1 / (kind!=7 ? 1 : 0) or a constant mask!
                for &(ub, uidx) in &self.uses[dst.0 as usize] {
                    if !nodes.contains(&ub) {
                        continue;
                    }
                    let Some(ui) = uidx else { continue };
                    let uinst = &self.p.blocks[ub].insts[ui];
                    if matches!(uinst.name(), "v_and_b32" | "s_and_b32") {
                        if let Some(k) = other_const_arg(uinst, dst) {
                            let m = (k << (shift - 24)) & 0xFF;
                            return (m != 0).then_some(RayInput::Const(m));
                        }
                        if let Some(ov) = other_val_arg(uinst, dst)
                            && self.is_bool_0_or_1(ov)
                        {
                            // `(w0 >> shift) & bool01 != 0` tests ONLY bit `shift`!
                            return Some(RayInput::Const(1u32 << (shift - 24)));
                        }
                    }
                }
                // Direct `(w0 >> shift) != 0` tests bits `31..=shift`.
                let bits = 0xFFu32 & !((1u32 << (shift - 24)) - 1);
                (bits != 0).then_some(RayInput::Const(bits))
            }
            // 3. `bfe_u32(w0, shift, width)`
            "v_bfe_u32" => {
                let Fields::Valu(f) = &inst.fields else {
                    return None;
                };
                if f.src.len() < 3 || operand_val(inst, &f.src[0]) != Some(w0) {
                    return None;
                }
                let shift = const_operand(&f.src[1])?;
                let width = const_operand(&f.src[2])?;
                if !(24..=31).contains(&shift) || width == 0 {
                    return None;
                }
                let m = (((1u32 << width.min(8)) - 1) << (shift - 24)) & 0xFF;
                (m != 0).then_some(RayInput::Const(m))
            }
            "s_bfe_u32" => {
                let Fields::Sop { src, .. } = &inst.fields else {
                    return None;
                };
                if src.len() < 2 || operand_val(inst, &src[0]) != Some(w0) {
                    return None;
                }
                let packed = const_operand(&src[1])
                    .or_else(|| operand_val(inst, &src[1]).and_then(|x| self.eval_const(x, 0)))?;
                let shift = packed & 0x1F;
                let width = (packed >> 16) & 0x7F;
                if !(24..=31).contains(&shift) || width == 0 {
                    return None;
                }
                let m = (((1u32 << width.min(8)) - 1) << (shift - 24)) & 0xFF;
                (m != 0).then_some(RayInput::Const(m))
            }
            // 4. Unsigned threshold compares: `w0 > ((1 << k) - 1)` or `w0 >= (1 << k)`
            "v_cmp_lt_u32" | "v_cmpx_lt_u32" | "s_cmp_lt_u32" | "v_cmp_gt_u32"
            | "v_cmpx_gt_u32" | "s_cmp_gt_u32" => {
                let (lhs, rhs) = two_src_operands(inst)?;
                let is_gt = n.contains("_gt_");
                // We want `w0 > K`, which is `gt(w0, K)` or `lt(K, w0)`.
                let k_op = if is_gt && operand_val(inst, lhs) == Some(w0) {
                    rhs
                } else if !is_gt && operand_val(inst, rhs) == Some(w0) {
                    lhs
                } else {
                    return None;
                };
                let k = const_operand(k_op)
                    .or_else(|| operand_val(inst, k_op).and_then(|x| self.eval_const(x, 0)))?;
                decode_gt_threshold_mask(k).map(RayInput::Const)
            }
            "v_cmp_ge_u32" | "v_cmpx_ge_u32" | "s_cmp_ge_u32" | "v_cmp_le_u32"
            | "v_cmpx_le_u32" | "s_cmp_le_u32" => {
                let (lhs, rhs) = two_src_operands(inst)?;
                let is_ge = n.contains("_ge_");
                // We want `w0 >= K`, which is `ge(w0, K)` or `le(K, w0)`.
                let k_op = if is_ge && operand_val(inst, lhs) == Some(w0) {
                    rhs
                } else if !is_ge && operand_val(inst, rhs) == Some(w0) {
                    lhs
                } else {
                    return None;
                };
                let k = const_operand(k_op)
                    .or_else(|| operand_val(inst, k_op).and_then(|x| self.eval_const(x, 0)))?;
                if k == 0 {
                    return None;
                }
                decode_gt_threshold_mask(k - 1).map(RayInput::Const)
            }
            // 5. Signed sign-bit compare: `w0 < 0` -> bit 31 (`0x80`)
            "v_cmp_lt_i32" | "v_cmpx_lt_i32" | "s_cmp_lt_i32" | "v_cmp_gt_i32"
            | "v_cmpx_gt_i32" | "s_cmp_gt_i32" => {
                let (lhs, rhs) = two_src_operands(inst)?;
                let is_lt = n.contains("_lt_");
                let zero_op = if is_lt && operand_val(inst, lhs) == Some(w0) {
                    rhs
                } else if !is_lt && operand_val(inst, rhs) == Some(w0) {
                    lhs
                } else {
                    return None;
                };
                (const_operand(zero_op) == Some(0)).then_some(RayInput::Const(0x80))
            }
            // 6. Scalar bit test: `s_bitcmp1_b32 w0, k`
            "s_bitcmp1_b32" => {
                let (lhs, rhs) = two_src_operands(inst)?;
                if operand_val(inst, lhs) != Some(w0) {
                    return None;
                }
                let k = const_operand(rhs)?;
                (24..=31)
                    .contains(&k)
                    .then(|| RayInput::Const(1u32 << (k - 24)))
            }
            _ => None,
        }
    }

    fn unshifted_mask_24(
        &self,
        v: Value,
        nodes: &HashSet<usize>,
        entry_block: usize,
    ) -> Option<Value> {
        let mut cur = v;
        for _ in 0..4 {
            if let Some((_, inst)) = self.def_inst(cur) {
                if matches!(inst.name(), "v_mov_b32" | "s_mov_b32")
                    && let Some(src) = single_reg_src(inst)
                {
                    cur = src;
                    continue;
                }
                if matches!(inst.name(), "v_lshlrev_b32" | "s_lshl_b32") {
                    let (lhs, rhs) = two_src_operands(inst)?;
                    let raw = if inst.name() == "v_lshlrev_b32" && const_operand(lhs) == Some(24) {
                        operand_val(inst, rhs)?
                    } else if inst.name() == "s_lshl_b32" && const_operand(rhs) == Some(24) {
                        operand_val(inst, lhs)?
                    } else {
                        return None;
                    };
                    let pre_raw = self.pre_loop_value(raw, nodes, entry_block, 0)?;
                    let db = self.def_block(pre_raw)?;
                    if !nodes.contains(&db) && self.dominates(db, entry_block) {
                        return Some(pre_raw);
                    }
                    return None;
                }
            }
            break;
        }
        let pre = self.pre_loop_value(v, nodes, entry_block, 0)?;
        let (_, inst) = self.def_inst(pre)?;
        if matches!(inst.name(), "v_lshlrev_b32" | "s_lshl_b32") {
            let (lhs, rhs) = two_src_operands(inst)?;
            let raw = if inst.name() == "v_lshlrev_b32" && const_operand(lhs) == Some(24) {
                operand_val(inst, rhs)?
            } else if inst.name() == "s_lshl_b32" && const_operand(rhs) == Some(24) {
                operand_val(inst, lhs)?
            } else {
                return None;
            };
            let db = self.def_block(raw)?;
            if !nodes.contains(&db) && self.dominates(db, entry_block) {
                return Some(raw);
            }
        }
        None
    }

    fn is_bool_0_or_1(&self, v: Value) -> bool {
        let Some((_, inst)) = self.def_inst(v) else {
            return false;
        };
        if inst.name() == "v_cndmask_b32"
            && let Fields::Valu(f) = &inst.fields
            && f.src.len() >= 2
        {
            let c0 = const_operand(&f.src[0]);
            let c1 = const_operand(&f.src[1]);
            return matches!((c0, c1), (Some(0), Some(1)) | (Some(1), Some(0)));
        }
        false
    }

    /// Computes every SSA `Value` defined inside `loop_all` that is truly live after the
    /// loop (ignoring EXEC masks and unguarded VGPR overwrite old-values), maps each
    /// unambiguously to a [`RayOutput`], and collects verified post-loop BVH metadata loads.
    /// Returns `None` if ANY live-out is unclassified or any BVH pointer escapes.
    #[allow(clippy::too_many_arguments)]
    fn classify_live_outs(
        &self,
        tlas_base: Value,
        loop_all: &HashSet<usize>,
        nodes: &HashSet<usize>,
        entry_block: usize,
        exit_block: usize,
        exit_pred: usize,
        t_max: RayInput,
        tri_hit: &TriangleHitInfo,
        lifted: &[RayLoop],
        lifted_blocks: &HashSet<usize>,
        claimed_committed_meta: &HashMap<Site, (RayMetaKind, usize)>,
        claimed_cand_meta: &HashSet<Site>,
    ) -> Option<(Vec<RayOutputBinding>, Vec<(Site, RayMetaKind)>, Vec<Value>)> {
        // 1. Seed true live values from all instructions & structured conditions outside `loop_all`
        //    and outside other already-lifted ray loops (whose real inputs are seeded explicitly).
        let mut live: HashSet<Value> = HashSet::new();
        let mut work: Vec<Value> = Vec::new();
        let mut mark = |v: Value| {
            if live.insert(v) {
                work.push(v);
            }
        };
        let mark_input = |inp: RayInput, mark: &mut dyn FnMut(Value)| {
            if let RayInput::Val(v) | RayInput::ShiftedMask(v) = inp {
                mark(v);
            }
        };
        let mark_bool = |b: Bool, mark: &mut dyn FnMut(Value)| {
            for atom in self.st.bools.support(b) {
                if let Some(v) = atom_value(atom) {
                    mark(v);
                }
            }
        };

        for other in lifted {
            for inp in other.origin {
                mark_input(inp, &mut mark);
            }
            if let Some(inp) = other.t_min {
                mark_input(inp, &mut mark);
            }
            for inp in other.dir {
                mark_input(inp, &mut mark);
            }
            mark_input(other.t_max, &mut mark);
            mark_input(other.instance_mask, &mut mark);
            mark_input(other.ray_flags, &mut mark);
            if let RayLoopKind::FrontBackTrack { init_min_front_t } = other.kind {
                mark_input(init_min_front_t, &mut mark);
            }
            if let RayLoopKind::AnyHit(ah) = &other.kind {
                for sv in &ah.state_vars {
                    mark_input(sv.init, &mut mark);
                }
                for &(_, ci) in &ah.inputs {
                    if let CandidateInput::CopyOf(pre) = ci {
                        mark(pre);
                    }
                }
            }
            if let Some(mv) = other.active_ray_mask {
                mark(mv);
                if let Some(&bm) = self.st.masks.get(&mv) {
                    mark_bool(bm, &mut mark);
                }
            }
            for out in &other.outputs {
                if let Some(fb) = out.fallback {
                    mark(fb);
                }
                if let RayOutput::CopyOf(pre) = out.output {
                    mark(pre);
                }
            }
        }

        // Also include preserved `AnyHit::body_blocks` of other lifted loops when scanning live reads!
        let mut other_skipped_blocks: HashSet<usize> = HashSet::new();
        for other in lifted {
            other_skipped_blocks.insert(other.entry_block);
            other_skipped_blocks.extend(other.skipped_blocks.iter().copied());
        }
        other_skipped_blocks.extend(self.with_lifted.1.iter().copied());

        for &b in &self.order {
            if loop_all.contains(&b) || other_skipped_blocks.contains(&b) {
                continue;
            }
            if let LaneExit::Branch { when, .. } = self.st.exits[b] {
                mark_bool(when, &mut mark);
            }
            for (i, inst) in self.p.blocks[b].insts.iter().enumerate() {
                if let Some(g) = self.st.guards[b][i] {
                    mark_bool(g, &mut mark);
                }
                let ops = operand_reads(self.p, inst);
                let guarded = self.st.guards[b][i].is_some();
                for &(r, v) in &inst.reads {
                    let needed = match r {
                        Reg::S(c) if c == EXEC || c == EXEC + 1 => false,
                        Reg::V(_) => ops.contains(&r) || guarded,
                        _ => true,
                    };
                    if needed {
                        mark(v);
                    }
                }
            }
        }

        let mut dead_exit_masks = Vec::new();
        // Propagate liveness backward through PHIs outside `loop_all` and `other_skipped_blocks`.
        while let Some(v) = work.pop() {
            if let Some(Def::Phi(b, pi)) = self.defs.get(v.0 as usize).copied().flatten()
                && !loop_all.contains(&b)
                && !other_skipped_blocks.contains(&b)
            {
                let phi = &self.p.blocks[b].phis[pi];
                if b == exit_block
                    && self.st.phi_masks.contains_key(&v)
                    && !self.p.wave64
                    && self.st.wide.is_empty()
                    && self.only_lane_selects(v)
                    && self.post_uses_match(
                        v,
                        loop_all,
                        entry_block,
                        lifted,
                        &other_skipped_blocks,
                        |_, _| false,
                    )
                {
                    dead_exit_masks.push(v);
                    // Guest bypass edges keep their original masks.
                    for (&pred, &arg) in self.p.blocks[b].preds.iter().zip(&phi.args) {
                        if !loop_all.contains(&pred) && live.insert(arg) {
                            work.push(arg);
                        }
                    }
                    continue;
                }
                for &arg in &phi.args {
                    if live.insert(arg) {
                        work.push(arg);
                    }
                }
                if let Some(mask_args) = self.st.phi_masks.get(&phi.value) {
                    for &mb in mask_args {
                        for atom in self.st.bools.support(mb) {
                            if let Some(av) = atom_value(atom)
                                && live.insert(av)
                            {
                                work.push(av);
                            }
                        }
                    }
                }
            }
        }

        // 2. Check all live PHIs at `exit_block` with multiple loop-exit edges: every
        //    loop-exit incoming edge must classify identically!
        let exit_pred_pos = self.p.blocks[exit_block]
            .preds
            .iter()
            .position(|&q| q == exit_pred)?;
        let mut required: HashSet<Value> = HashSet::new();

        for phi in &self.p.blocks[exit_block].phis {
            if !live.contains(&phi.value) || dead_exit_masks.contains(&phi.value) {
                continue;
            }
            if let Some(mask_args) = self.st.phi_masks.get(&phi.value) {
                for (&q, &mb) in self.p.blocks[exit_block].preds.iter().zip(mask_args) {
                    if !loop_all.contains(&q) {
                        continue;
                    }
                    for atom in self.st.bools.support(mb) {
                        if let Some(av) = atom_value(atom)
                            && self.def_block(av).is_some_and(|db| loop_all.contains(&db))
                        {
                            return why(None, || format!("exit phi mask reads {} from the loop", self.describe(av)));
                        }
                    }
                }
            }
            let canonical_arg = phi.args[exit_pred_pos];
            let canonical_cls = if self
                .def_block(canonical_arg)
                .is_some_and(|db| loop_all.contains(&db))
            {
                required.insert(canonical_arg);
                Some(why(self.classify_value(
                    canonical_arg,
                    nodes,
                    loop_all,
                    entry_block,
                    t_max,
                    tri_hit,
                    lifted,
                    &other_skipped_blocks,
                ), || format!("exit phi value {} not classified", self.describe(canonical_arg)))?)
            } else {
                None
            };
            for (&q, &arg) in self.p.blocks[exit_block].preds.iter().zip(&phi.args) {
                if !loop_all.contains(&q) || q == exit_pred {
                    continue;
                }
                if self.def_block(arg).is_some_and(|db| loop_all.contains(&db)) {
                    let other_cls = why(self.classify_value(
                        arg,
                        nodes,
                        loop_all,
                        entry_block,
                        t_max,
                        tri_hit,
                        lifted,
                        &other_skipped_blocks,
                    ), || format!("exit phi value {} (other exit) not classified", self.describe(arg)))?;
                    let canon = canonical_cls?;
                    if other_cls.output != canon.output || other_cls.fallback != canon.fallback {
                        return why(None, || format!("exit phi {} classified differently on two exits", self.describe(phi.value)));
                    }
                } else if canonical_cls.is_some() && canonical_arg != arg {
                    return why(None, || format!("exit phi {} takes a pre-loop value on another exit", self.describe(phi.value)));
                }
            }
        }

        // 3. Also include every direct non-PHI live value defined inside `loop_all`.
        for &v in &live {
            if !self.def_block(v).is_some_and(|db| loop_all.contains(&db)) {
                continue;
            }
            let used_by_other_lifted = lifted.iter().any(|other| ray_loop_reads_value(other, v));
            let used_directly_or_on_exit = used_by_other_lifted
                || self.uses[v.0 as usize].iter().any(|&(ub, uidx)| {
                    if loop_all.contains(&ub) || other_skipped_blocks.contains(&ub) {
                        return false;
                    }
                    if uidx.is_some() {
                        return true;
                    }
                    if ub == exit_block {
                        return self.p.blocks[ub]
                            .phis
                            .iter()
                            .any(|phi| live.contains(&phi.value) && phi.args[exit_pred_pos] == v);
                    }
                    true
                });
            if used_directly_or_on_exit {
                required.insert(v);
            }
        }

        // 4. Classify every required live-out value and collect committed tri/inst pointer roots
        //    for post-loop BVH metadata analysis.
        let mut sorted: Vec<Value> = required.into_iter().collect();
        sorted.sort_unstable();
        let mut bindings = Vec::with_capacity(sorted.len());
        let mut post_tri_roots: Vec<Value> = Vec::new();
        let mut post_inst_roots: Vec<Value> = Vec::new();

        for v in sorted {
            if self.st.masks.contains_key(&v) || self.st.highs.contains_key(&v) {
                let pre = why(self.pre_loop_value(v, nodes, entry_block, 0), || {
                    format!("live-out mask {} has no pre-loop value", self.describe(v))
                })?;
                bindings.push(RayOutputBinding {
                    value: v,
                    output: RayOutput::CopyOf(pre),
                    fallback: Some(pre),
                });
                continue;
            }
            let binding = why(self.classify_value(
                v,
                nodes,
                loop_all,
                entry_block,
                t_max,
                tri_hit,
                lifted,
                &other_skipped_blocks,
            ), || format!("live-out {} not classified", self.describe(v)))?;
            if binding.output == RayOutput::CommittedStatusTriNode {
                let reg = self.value_reg(v);
                if reg == tri_hit.committed_inst_reg
                    && tri_hit.committed_inst_reg != tri_hit.committed_tri_reg
                {
                    post_inst_roots.push(v);
                } else {
                    post_tri_roots.push(v);
                }
            }
            bindings.push(binding);
        }

        // 5. Verify ALL post-loop uses of `committed_tri_node` and `committed_inst_node` are either
        //    status tests or verified BVH metadata loads (`committed_meta_loads`).
        let mut post_scope: HashSet<usize> = HashSet::new();
        for &b in &self.order {
            if !loop_all.contains(&b)
                && !other_skipped_blocks.contains(&b)
                && self
                    .post_path
                    .as_ref()
                    .is_none_or(|(_, _, reach)| reach.contains(&b))
            {
                post_scope.insert(b);
            }
        }
        {
            let mut roots = self.post_roots.borrow_mut();
            roots.extend(&post_tri_roots);
            roots.extend(&post_inst_roots);
        }
        let committed_meta_loads = if !post_tri_roots.is_empty() || !post_inst_roots.is_empty() {
            let meta = self.analyze_meta_uses(
                tlas_base,
                &post_scope,
                &post_inst_roots,
                &post_tri_roots,
                &[],
                &[],
                None,
                Some((exit_block, exit_pred, loop_all)),
                lifted,
                lifted_blocks,
            );
            let meta = why(meta, || "post-loop uses of the committed node not verified metadata loads".into())?;
            if meta.loads.iter().any(|&(s, kind)| {
                claimed_cand_meta.contains(&s)
                    || claimed_committed_meta
                        .get(&s)
                        .is_some_and(|&(prev_kind, _)| prev_kind != kind)
            }) {
                return None;
            }
            meta.loads
        } else {
            Vec::new()
        };

        Some((bindings, committed_meta_loads, dead_exit_masks))
    }

    #[allow(clippy::too_many_arguments)]
    fn classify_value(
        &self,
        v: Value,
        nodes: &HashSet<usize>,
        loop_all: &HashSet<usize>,
        entry_block: usize,
        t_max: RayInput,
        tri_hit: &TriangleHitInfo,
        lifted: &[RayLoop],
        lifted_blocks: &HashSet<usize>,
    ) -> Option<RayOutputBinding> {
        // 1. Copy of an unmodified pre-loop value?
        match self.is_unchanged_copy(v, nodes) {
            Some(Word::Ssa(pre))
                if self
                    .def_block(pre)
                    .is_some_and(|b| self.dominates(b, entry_block)) =>
            {
                return Some(RayOutputBinding {
                    value: v,
                    output: RayOutput::CopyOf(pre),
                    fallback: Some(pre),
                });
            }
            Some(Word::Imm(0)) => {
                return Some(RayOutputBinding {
                    value: v,
                    output: RayOutput::Zero,
                    fallback: None,
                });
            }
            _ => {}
        }

        // 2. Which register carries `v`?
        let reg = self.value_reg(v)?;

        // 3. CommittedRayT (`extent` / `committed_t` register).
        if reg == tri_hit.committed_t_reg {
            let fallback = match t_max {
                RayInput::Val(tv) => Some(tv),
                _ => None,
            };
            return Some(RayOutputBinding {
                value: v,
                output: RayOutput::CommittedRayT,
                fallback,
            });
        }

        // 4. CommittedStatusTriNode (`committed_tri_node` or `committed_inst_node` register).
        //    Post-loop pointer dereferences are validated as a group by `analyze_meta_uses`!
        if Some(reg) == tri_hit.committed_tri_reg || Some(reg) == tri_hit.committed_inst_reg {
            let fallback = self.pre_loop_value(v, nodes, entry_block, 0);
            return Some(RayOutputBinding {
                value: v,
                output: RayOutput::CommittedStatusTriNode,
                fallback,
            });
        }

        // 5. Committed barycentrics & front-face.
        if Some(reg) == tri_hit.committed_bary_u_reg {
            let fallback = self.pre_loop_value(v, nodes, entry_block, 0);
            return Some(RayOutputBinding {
                value: v,
                output: RayOutput::CommittedBary(0),
                fallback,
            });
        }
        if Some(reg) == tri_hit.committed_bary_v_reg {
            let fallback = self.pre_loop_value(v, nodes, entry_block, 0);
            return Some(RayOutputBinding {
                value: v,
                output: RayOutput::CommittedBary(1),
                fallback,
            });
        }
        if Some(reg) == tri_hit.committed_front_face_reg {
            let fallback = self.pre_loop_value(v, nodes, entry_block, 0);
            return Some(RayOutputBinding {
                value: v,
                output: RayOutput::CommittedFrontFace,
                fallback,
            });
        }

        // 6. FrontBackTrack `minFrontFaceT` output or AnyHit loop-carried user state output.
        if let HitMode::FrontBackTrack {
            init_min_front_t,
            min_front_t_reg,
        } = tri_hit.mode
            && reg == min_front_t_reg
        {
            let fallback = match init_min_front_t {
                RayInput::Val(iv) => Some(iv),
                _ => None,
            };
            return Some(RayOutputBinding {
                value: v,
                output: RayOutput::FrontBackMinFrontT,
                fallback,
            });
        }
        if let HitMode::AnyHit(ref ah) = tri_hit.mode
            && let Some(idx) = ah.state_vars.iter().position(|sv| sv.reg == reg)
        {
            let fallback = match ah.state_vars[idx].init {
                RayInput::Val(iv) => Some(iv),
                _ => None,
            };
            return Some(RayOutputBinding {
                value: v,
                output: RayOutput::AnyHitState(idx),
                fallback,
            });
        }

        // A live iteration count or an arbitrary comparison of that count
        // is observable guest data. Only discard it under the dead-use proof.
        if self.completed_flag(v, nodes, entry_block)
            || self
                .completed_watchdog(v, nodes, loop_all, entry_block)
                .is_some()
            || self.step_count_copy(v, nodes, loop_all, entry_block)
        {
            return Some(RayOutputBinding {
                value: v,
                output: RayOutput::CompletedWatchdog,
                fallback: None,
            });
        }
        // A merge PHI can carry scratch to a real post-loop use on any of
        // its incoming edges. Follow the value through PHIs and predicated writes.
        if matches!(reg, Reg::V(_))
            && self.post_uses_match(v, loop_all, entry_block, lifted, lifted_blocks, |_, _| {
                false
            })
        {
            return Some(RayOutputBinding {
                value: v,
                output: RayOutput::Zero,
                fallback: None,
            });
        }

        // Traversal scratch (the per-lane LDS stack pointer) that after the loop only builds
        // the address or data of LDS stores (the next traversal's -1 sentinel): any value
        // will do once those stores are removed, which the plan has to prove (`stack_stores`).
        if matches!(reg, Reg::V(_)) && self.stack_stores_ok {
            let mut stores = Vec::new();
            if self.post_uses_match(v, loop_all, entry_block, lifted, lifted_blocks, |site, val| {
                self.stack_store_use(site, val, loop_all, lifted_blocks, &mut stores, &mut HashSet::new())
            }) && !stores.is_empty()
            {
                self.stack_stores.borrow_mut().extend(stores);
                return Some(RayOutputBinding {
                    value: v,
                    output: RayOutput::Zero,
                    fallback: None,
                });
            }
        }

        // Unclassified live-out: fail-safe reject!

        None
    }

    /// The use of `v` at `site` builds only the address or data of LDS stores outside the
    /// lifted traversals (`ds_write*`, no return value), directly or through plain per-lane
    /// arithmetic whose results are used the same way (also through PHIs). The stores are
    /// collected; they must all be removed for `v`'s value not to matter.
    fn stack_store_use(
        &self,
        (b, i): Site,
        _v: Value,
        loop_all: &HashSet<usize>,
        lifted_blocks: &HashSet<usize>,
        stores: &mut Vec<Site>,
        seen: &mut HashSet<Value>,
    ) -> bool {
        let inst = &self.p.blocks[b].insts[i];
        if let Fields::Ds { gds: false, .. } = inst.fields
            && inst.name().starts_with("ds_write")
            && inst.writes.is_empty()
        {
            stores.push((b, i));
            return true;
        }
        const ARITH: &[&str] = &[
            "v_mov_b32",
            "v_add_nc_u32",
            "v_sub_nc_u32",
            "v_subrev_nc_u32",
            "v_and_b32",
            "v_or_b32",
            "v_xor_b32",
            "v_lshlrev_b32",
            "v_lshrrev_b32",
            "v_bfe_u32",
            "v_and_or_b32",
            "v_lshl_add_u32",
            "v_add_lshl_u32",
            "v_lshl_or_b32",
            "v_mad_u32_u24",
            "v_mul_u32_u24",
        ];
        if !matches!(inst.fields, Fields::Valu(_))
            || !ARITH.contains(&inst.name())
            || !address::plain(inst)
            || reads_across_lanes(inst)
        {
            return false;
        }
        let [(Reg::V(_), w)] = inst.writes[..] else {
            return false;
        };
        self.stack_value_dead(w, loop_all, lifted_blocks, stores, seen)
    }

    /// Every use of `w` outside the lifted traversals is a [`Self::stack_store_use`] (PHIs
    /// followed).
    fn stack_value_dead(
        &self,
        w: Value,
        loop_all: &HashSet<usize>,
        lifted_blocks: &HashSet<usize>,
        stores: &mut Vec<Site>,
        seen: &mut HashSet<Value>,
    ) -> bool {
        if !seen.insert(w) {
            return true;
        }
        if seen.len() > 256 {
            return false;
        }
        for &(ub, at) in &self.uses[w.0 as usize] {
            if loop_all.contains(&ub) || lifted_blocks.contains(&ub) {
                continue;
            }
            match at {
                Some(j) => {
                    let inst = &self.p.blocks[ub].insts[j];
                    let ops = operand_reads(self.p, inst);
                    let operand = inst.reads.iter().any(|&(r, rv)| rv == w && ops.contains(&r));
                    if !operand {
                        // (a masked write keeps `w` in its other lanes: that result too)
                        let kept: Vec<Value> = inst
                            .reads
                            .iter()
                            .filter(|&&(_, rv)| rv == w)
                            .filter_map(|&(r, _)| inst.write(r))
                            .collect();
                        for k in kept {
                            if !self.stack_value_dead(k, loop_all, lifted_blocks, stores, seen) {
                                return false;
                            }
                        }
                        continue;
                    }
                    if !self.stack_store_use((ub, j), w, loop_all, lifted_blocks, stores, seen) {
                        return false;
                    }
                    if let Some(k) = inst
                        .reads
                        .iter()
                        .filter(|&&(_, rv)| rv == w)
                        .find_map(|&(r, _)| inst.write(r))
                        && self.st.guards[ub][j].is_some()
                        && !self.stack_value_dead(k, loop_all, lifted_blocks, stores, seen)
                    {
                        return false;
                    }
                }
                None => {
                    for phi in &self.p.blocks[ub].phis {
                        if phi.args.contains(&w)
                            && !self.stack_value_dead(phi.value, loop_all, lifted_blocks, stores, seen)
                        {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    /// A scalar mask can be dead per lane only when all its uses consume
    /// that lane's bit, including mask words forwarded by post-loop PHIs.
    fn only_lane_selects(&self, root: Value) -> bool {
        let mut work = vec![root];
        let mut seen = HashSet::new();
        while let Some(v) = work.pop() {
            if !seen.insert(v) {
                continue;
            }
            for &(b, site) in &self.uses[v.0 as usize] {
                if let Some(j) = site {
                    let i = &self.p.blocks[b].insts[j];
                    let Fields::Valu(f) = &i.fields else {
                        return false;
                    };
                    if i.name() != "v_cndmask_b32"
                        || !address::plain(i)
                        || !matches!(f.src.as_slice(),[a,c,m] if operand_val(i,m)==Some(v) && operand_val(i,a)!=Some(v) && operand_val(i,c)!=Some(v))
                    {
                        return false;
                    }
                } else {
                    work.extend(
                        self.p.blocks[b]
                            .phis
                            .iter()
                            .filter(|p| p.args.contains(&v))
                            .map(|p| p.value),
                    );
                }
            }
        }
        true
    }

    /// Track incoming values through copies, guarded overwrites and feasible
    /// PHI edges. The caller identifies the operand uses it can reproduce.
    /// Whether one of `vals` is read as an operand outside `nodes`, directly or through
    /// PHIs (in or out of `nodes`) and plain copies outside.
    fn joins_to_read_outside(&self, vals: &[Value], nodes: &HashSet<usize>) -> bool {
        let mut seen: HashSet<Value> = HashSet::new();
        let mut work: Vec<Value> = vals.to_vec();
        while let Some(v) = work.pop() {
            if !seen.insert(v) || seen.len() > 512 {
                continue;
            }
            for &(b, idx) in &self.uses[v.0 as usize] {
                match idx {
                    None => work.extend(
                        self.p.blocks[b].phis.iter().filter(|phi| phi.args.contains(&v)).map(|phi| phi.value),
                    ),
                    Some(i) if !nodes.contains(&b) => {
                        let inst = &self.p.blocks[b].insts[i];
                        let ops = operand_reads(self.p, inst);
                        if inst.reads.iter().any(|&(r, rv)| rv == v && ops.contains(&r)) {
                            return true;
                        }
                        // A predicated write keeps the word in the lanes it leaves (one every
                        // lane that gets to it runs leaves none).
                        if self.st.guards[b][i].is_some() {
                            work.extend(inst.reads.iter().filter(|&&(_, rv)| rv == v).filter_map(|&(r, _)| inst.write(r)));
                        }
                    }
                    Some(_) => {}
                }
            }
        }
        false
    }

    fn post_uses_match(
        &self,
        root: Value,
        loop_all: &HashSet<usize>,
        entry_block: usize,
        lifted: &[RayLoop],
        lifted_blocks: &HashSet<usize>,
        accept: impl FnMut(Site, Value) -> bool,
    ) -> bool {
        let entry_reach = self.st.reach[entry_block];
        self.post_uses_from(root, entry_reach, vec![(entry_reach, true)], loop_all, lifted, lifted_blocks, accept)
    }

    /// [`Self::post_uses_match`] for the lanes `start` holds in.
    #[allow(clippy::too_many_arguments)]
    fn post_uses_from(
        &self,
        root: Value,
        entry_reach: Bool,
        start: Vec<(Bool, bool)>,
        loop_all: &HashSet<usize>,
        lifted: &[RayLoop],
        lifted_blocks: &HashSet<usize>,
        mut accept: impl FnMut(Site, Value) -> bool,
    ) -> bool {
        let mut seen: HashMap<Value, Vec<(Bool, bool)>> = HashMap::new();
        let mut work: Vec<(Value, Vec<(Bool, bool)>)> = vec![(root, start)];
        let mut steps = 0usize;
        while let Some((v, mut facts)) = work.pop() {
            steps += 1;
            if steps > 4096 {
                return why(None::<()>, || format!("post uses of {}: too many steps", self.describe(root))).is_some();
            }
            // At joins keep facts true on every reaching path. Dropping a fact
            // can only make an observable use more likely. Revisit a value
            // only when its previous set of possible lanes has grown.
            if let Some(prior) = seen.get_mut(&v) {
                let n = prior.len();
                prior.retain(|f| facts.contains(f));
                if n == prior.len() {
                    continue;
                }
                facts.clone_from(prior);
            } else {
                seen.insert(v, facts.clone());
            }
            if lifted.iter().any(|other| {
                ray_loop_reads_value(other, v)
                    && self.bools_meet(&[
                        (entry_reach, true),
                        (self.st.reach[other.entry_block], true),
                    ])
            }) {
                return why(None::<()>, || {
                    let role: Vec<String> = lifted
                        .iter()
                        .filter(|o| ray_loop_reads_value(o, v))
                        .map(|o| {
                            format!(
                                "B{} input={} state={} candidate={} outputs={:?}",
                                o.entry_block,
                                ray_loop_reads_real_input(o, v),
                                matches!(&o.kind, RayLoopKind::AnyHit(ah) if ah.state_vars.iter().any(|sv| matches!(sv.init, RayInput::Val(x) if x == v))),
                                matches!(&o.kind, RayLoopKind::AnyHit(ah) if ah.inputs.iter().any(|&(_, ci)| ci == CandidateInput::CopyOf(v))),
                                o.outputs
                                    .iter()
                                    .filter(|b| b.fallback == Some(v) || b.output == RayOutput::CopyOf(v))
                                    .map(|b| (self.describe(b.value), b.output))
                                    .collect::<Vec<_>>()
                            )
                        })
                        .collect();
                    format!("post uses of {}: {} is read by a lifted loop ({})", self.describe(root), self.describe(v), role.join("; "))
                })
                .is_some();
            }
            for &(b, idx_opt) in &self.uses[v.0 as usize] {
                if loop_all.contains(&b)
                    || lifted_blocks.contains(&b)
                    || self
                        .post_path
                        .as_ref()
                        .is_some_and(|(_, _, after)| !after.contains(&b))
                {
                    continue;
                }
                let Some(i) = idx_opt else {
                    for phi in &self.p.blocks[b].phis {
                        if !phi.args.contains(&v) {
                            continue;
                        }
                        for (&pred, &arg) in self.p.blocks[b].preds.iter().zip(&phi.args) {
                            if arg != v {
                                continue;
                            }
                            // A guest-only predecessor cannot have executed this
                            // non-reentrant region. Keep *every* original exit
                            // edge while comparing its live-outs with the canonical one.
                            if self.post_path.as_ref().is_some_and(|(exit, _, after)| {
                                !after.contains(&pred) && !(*exit == b && loop_all.contains(&pred))
                            }) {
                                continue;
                            }
                            let mut next = self.edge_facts(pred, b, &facts);
                            if !self.bools_meet(&next) {
                                continue;
                            }
                            if !self.dominates(b, pred) && self.entry_kill(b, pred, phi.value, &next) {
                                // (overwritten in every lane that enters on this edge)
                                continue;
                            }
                            if self.dominates(b, pred) {
                                // SSA mask atoms defined within this loop
                                // can change at its next dynamic iteration.
                                next.retain(|&(mask, _)| {
                                    self.st
                                        .bools
                                        .support(mask)
                                        .into_iter()
                                        .filter_map(atom_value)
                                        .all(|v| {
                                            self.def_block(v)
                                                .is_some_and(|db| !self.dominates(b, db))
                                        })
                                });
                            }
                            work.push((phi.value, next));
                        }
                    }
                    continue;
                };
                let inst = &self.p.blocks[b].insts[i];
                let ops = operand_reads(self.p, inst);
                let is_op_read = inst
                    .reads
                    .iter()
                    .any(|&(r, rv)| rv == v && ops.contains(&r));
                if is_op_read {
                    // A destination lane's reach/EXEC says nothing about the source
                    // lane selected by a permutation or an indexed lane read.
                    if reads_across_lanes(inst) {
                        return why(None::<()>, || format!("post uses of {}: {} read across lanes at B{b}:{i}", self.describe(root), self.describe(v))).is_some();
                    }
                    let mut check = facts.clone();
                    check.push((self.st.reach[b], true));
                    if let Some(g) = self.st.guards[b][i] {
                        check.push((g, true));
                    }
                    if self.bools_meet(&check) {
                        if inst.name() == "v_mov_b32"
                            && address::plain(inst)
                            && single_reg_src(inst) == Some(v)
                        {
                            work.push((inst.writes[0].1, check));
                        } else if !accept((b, i), v) {
                            return why(None::<()>, || format!(
                                "post uses of {}: {} read at B{b}:{i}@{:#x} {}",
                                self.describe(root),
                                self.describe(v),
                                self.p.blocks[b].offset,
                                inst.name()
                            ))
                            .is_some();
                        }
                    }
                }
                if let Some(g) = self.st.guards[b][i] {
                    // A guarded VGPR write lowers to `select(g, new, old)`, so `old` (`v`)
                    // survives into `w` only in lanes where `g == false`.
                    // Inside a 1-block GFX10 waterfall loop (`v_readfirstlane` + `s_andn2_wrexec`),
                    // every lane active on entry (`reach[b]`) executes the body once, so a full
                    // write to a register never operand-read in `b` kills `old` on all `reach[b]` lanes!
                    let kill_cond = if self.is_waterfall_kill_block(b, v) {
                        self.st.reach[b]
                    } else {
                        g
                    };
                    let mut next_facts = facts.clone();
                    if !next_facts.contains(&(kill_cond, false)) {
                        next_facts.push((kill_cond, false));
                    }
                    if self.bools_meet(&next_facts) {
                        for &(r, rv) in &inst.reads {
                            if rv == v
                                && let Some(w) = inst.write(r)
                            {
                                work.push((w, next_facts.clone()));
                            }
                        }
                    }
                }
            }
        }
        true
    }

    /// The block-entry value `pv` (a PHI of `b`) is overwritten, before anything reads it,
    /// in every lane that enters `b` from `pred` under `facts`: its only use is a full VGPR
    /// write of its register in `b` with no EXEC change before it, and the write's lane
    /// condition (`reach[b]` and its guard), evaluated on that edge, holds wherever `facts`
    /// do. On the edge a lane-mask PHI of `b` is its incoming mask (`phi_masks`); a condition
    /// is taken otherwise only when nothing in it is defined at or after `b`'s entry.
    /// Used where a value enters a loop that rewrites the register on its first iteration
    /// (a host-wave loop's guarded write keeps the old value only for lanes that left it).
    fn entry_kill(&self, b: usize, pred: usize, pv: Value, facts: &[(Bool, bool)]) -> bool {
        let Some(reg @ Reg::V(_)) = self.value_reg(pv) else {
            return false;
        };
        let [(ub, Some(i))] = self.uses[pv.0 as usize][..] else {
            return false;
        };
        let blk = &self.p.blocks[b];
        let Some(pos) = blk.preds.iter().position(|&q| q == pred) else {
            return false;
        };
        if ub != b
            || blk.preds.iter().filter(|&&q| q == pred).count() != 1
            || blk.insts[..i]
                .iter()
                .any(|x| x.write(Reg::S(EXEC)).is_some() || x.write(Reg::S(EXEC + 1)).is_some())
        {
            return false;
        }
        let inst = &blk.insts[i];
        if !matches!(inst.fields, Fields::Valu(_))
            || !address::plain(inst)
            || reads_across_lanes(inst)
            || inst.write(reg).is_none()
            || inst.read(reg) != Some(pv)
            || operand_reads(self.p, inst).contains(&reg)
        {
            return false;
        }
        let on_edge = |cond: Bool| -> Option<Bool> {
            if cond == Bool::TRUE {
                return Some(cond);
            }
            if let Some((Atom::Phi(x), lo, hi)) = self.st.bools.node(cond)
                && lo == Bool::FALSE
                && hi == Bool::TRUE
                && blk.phis.iter().any(|ph| ph.value == x)
            {
                return self.st.phi_masks.get(&x).and_then(|m| m.get(pos).copied());
            }
            self.st
                .bools
                .support(cond)
                .into_iter()
                .all(|a| {
                    atom_value(a).is_none_or(|v| {
                        self.def_block(v)
                            .is_some_and(|d| d != b && !self.dominates(b, d))
                    })
                })
                .then_some(cond)
        };
        let mut conds = vec![self.st.reach[b]];
        if let Some(g) = self.st.guards[b][i] {
            conds.push(g);
        }
        conds.into_iter().all(|c| {
            on_edge(c).is_some_and(|e| {
                let mut f = facts.to_vec();
                f.push((e, false));
                !self.bools_meet(&f)
            })
        })
    }

    /// Returns `true` if `b` is a 1-block GFX10 waterfall loop (`v_readfirstlane_b32` +
    /// `s_andn2_wrexec_b32/b64` looping to `b`) where `v` is never operand-read inside `b`.
    fn is_waterfall_kill_block(&self, b: usize, v: Value) -> bool {
        let blk = &self.p.blocks[b];
        let self_loop = blk.exit.successors().contains(&b);
        if !self_loop {
            return false;
        }
        let has_wrexec = blk
            .insts
            .iter()
            .any(|i| matches!(i.name(), "s_andn2_wrexec_b32" | "s_andn2_wrexec_b64"));
        let has_rfl = blk.insts.iter().any(|i| i.name() == "v_readfirstlane_b32");
        if !has_wrexec || !has_rfl {
            return false;
        }
        for inst in &blk.insts {
            let ops = operand_reads(self.p, inst);
            if inst
                .reads
                .iter()
                .any(|&(r, rv)| rv == v && ops.contains(&r))
            {
                return false;
            }
        }
        true
    }

    fn value_reg(&self, v: Value) -> Option<Reg> {
        match self.defs.get(v.0 as usize).copied().flatten()? {
            Def::Input(r) => Some(r),
            Def::Phi(b, pi) => Some(self.p.blocks[b].phis[pi].reg),
            Def::Inst(b, i) => self.p.blocks[b].insts[i]
                .writes
                .iter()
                .find(|&&(_, w)| w == v)
                .map(|&(r, _)| r),
        }
    }

    fn is_unchanged_copy(&self, root: Value, nodes: &HashSet<usize>) -> Option<Word> {
        // A loop-carried value may flow through several PHIs before returning
        // to the header. All finite execution paths start at a pre-loop value.
        let mut work = vec![root];
        let mut seen = HashSet::new();
        let mut seed = None;
        while let Some(v) = work.pop() {
            if !seen.insert(v) {
                continue;
            }
            let def = self.defs[v.0 as usize]?;
            let outside = match def {
                Def::Input(_) => true,
                Def::Inst(b, _) | Def::Phi(b, _) => !nodes.contains(&b),
            };
            if outside {
                // Copies at the preheader and inside the loop can refer to
                // the same value under different SSA names.
                let mut src = v;
                while let Some(i) = self.unguarded_def(src) {
                    if !matches!(i.name(), "s_mov_b32" | "v_mov_b32") || i.writes.first()?.1 != src
                    {
                        break;
                    }
                    let Some(arg) = single_reg_src(i) else { break };
                    src = arg;
                }
                let word = self.copy_word(Word::Ssa(src));
                if seed.replace(word).is_some_and(|prev| prev != word) {
                    return None;
                }
                continue;
            }
            match def {
                Def::Phi(b, i) => work.extend(&self.p.blocks[b].phis[i].args),
                Def::Inst(b, j) => {
                    let i = &self.p.blocks[b].insts[j];
                    if !matches!(i.name(), "v_mov_b32" | "s_mov_b32") || !address::plain(i) {
                        return None;
                    }
                    let &(reg, val) = i.writes.first()?;
                    if val != v {
                        return None;
                    }
                    match Word::operand(i, first_src_operand(i)?)? {
                        Word::Ssa(src) => work.push(src),
                        word => {
                            if seed.replace(word).is_some_and(|prev| prev != word) {
                                return None;
                            }
                        }
                    }
                    if self.st.guards[b][j].is_some() {
                        work.push(i.read(reg)?);
                    }
                }
                Def::Input(_) => unreachable!(),
            }
        }
        seed
    }

    /// Verifies that every use of `inst_roots` / `tri_roots` inside `scope` is either a
    /// hit/miss status test (`== 0`, `!= 0`, `& 4`, `< 4`) or an XDXR BVH address chain feeding
    /// ONLY replaced [`RayMetaKind`] `global_load_*` instructions. Rejects immediately if any
    /// pointer escapes (e.g. raw triangle vertex loads at `tri + 60` / `tri + 12*idx`).
    #[allow(clippy::too_many_arguments)]
    /// `v` is one of `roots` (other lifted traversals' committed nodes) or no node, on every
    /// way it can have come: through PHIs, plain copies and selects.
    fn committed_elsewhere(&self, v: Value, roots: &HashSet<Value>, seen: &mut HashSet<Value>, depth: usize) -> bool {
        if roots.contains(&v) || self.eval_const(v, 0) == Some(0) || !seen.insert(v) {
            return true;
        }
        if depth > 24 {
            return false;
        }
        match self.defs[v.0 as usize] {
            Some(Def::Phi(b, i)) => self.p.blocks[b].phis[i]
                .args
                .iter()
                .all(|&a| self.committed_elsewhere(a, roots, seen, depth + 1)),
            Some(Def::Inst(b, j)) => {
                let i = &self.p.blocks[b].insts[j];
                let Some(&(reg, _)) = i.writes.first().filter(|w| w.1 == v) else {
                    return false;
                };
                if !address::plain(i) {
                    return false;
                }
                let srcs: Vec<Value> = match i.name() {
                    "v_mov_b32" => single_reg_src(i).into_iter().collect(),
                    "v_cndmask_b32" => match select_srcs(i) {
                        Some(s) => s,
                        None => return false,
                    },
                    _ => return false,
                };
                let old = self.st.guards[b][j].is_some().then(|| i.read(reg));
                !matches!(old, Some(None))
                    && srcs.iter().chain(old.flatten().iter()).all(|&a| self.committed_elsewhere(a, roots, seen, depth + 1))
            }
            _ => false,
        }
    }

    /// `v` is the word `of` of the traversal's top-level descriptor. After the loops, where
    /// all of a program's traversals are looked at together (not with one alone and the guest's
    /// loads kept, `post_path`), also the same word of another candidate loop's descriptor:
    /// the title keeps "the structure this lane's hit is in" in a register pair that joins
    /// the bases of the structures its traversals walked, and reads the hit's records from
    /// there. Such a load is only replaced when every traversal of the program is lifted
    /// (`LiftPlan::admit_impl`), and then the query that committed answers it.
    fn tlas_word(&self, v: Value, of: Value) -> bool {
        v == of || self.any_tlas.get() && {
            let words = self.tlas_words.borrow();
            words.get(&v).is_some_and(|k| words.get(&of) == Some(k))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn analyze_meta_uses(
        &self,
        tlas_base: Value,
        scope: &HashSet<usize>,
        inst_roots: &[Value],
        tri_roots: &[Value],
        inst_byte_off_lo_roots: &[Value],
        inst_addr_hi_roots: &[Value],
        skipped_tail: Option<(usize, &HashSet<usize>)>,
        collapsed_exit: Option<(usize, usize, &HashSet<usize>)>,
        lifted: &[RayLoop],
        lifted_blocks: &HashSet<usize>,
    ) -> Option<MetaAnalysisResult> {
        self.any_tlas.set(collapsed_exit.is_some() && self.post_path.is_none());
        let found = self.analyze_meta_uses_of(
            tlas_base,
            scope,
            inst_roots,
            tri_roots,
            inst_byte_off_lo_roots,
            inst_addr_hi_roots,
            skipped_tail,
            collapsed_exit,
            lifted,
            lifted_blocks,
        );
        self.any_tlas.set(false);
        found
    }

    #[allow(clippy::too_many_arguments)]
    fn analyze_meta_uses_of(
        &self,
        tlas_base: Value,
        scope: &HashSet<usize>,
        inst_roots: &[Value],
        tri_roots: &[Value],
        inst_byte_off_lo_roots: &[Value],
        inst_addr_hi_roots: &[Value],
        skipped_tail: Option<(usize, &HashSet<usize>)>,
        collapsed_exit: Option<(usize, usize, &HashSet<usize>)>,
        lifted: &[RayLoop],
        _lifted_blocks: &HashSet<usize>,
    ) -> Option<MetaAnalysisResult> {
        macro_rules! meta_fail {
            ($($arg:tt)*) => {{
                if std::env::var_os("VICTORY_WAVE_WHY").is_some() {
                    eprintln!("RayQuery recognizer: meta: {} [{}]", format!($($arg)*), super::lower::rt_label());
                }
                return None;
            }};
        }

        // Collect `Bool` predicates provably `true` whenever any committed node root is non-zero
        // (i.e. `if (q.CommittedStatus() != COMMITTED_NOTHING)`). On lanes where `tri_node == 0`
        // (miss), hardware `RayQuery` produces the exact same `0` as software BVH, so a raw BVH
        // pointer can only differ from `1` on lanes where these hit-status predicates hold!
        let mut hit_facts: Vec<(Bool, bool)> = Vec::new();
        if skipped_tail.is_none() {
            let mut root_set: HashSet<Value> = HashSet::new();
            root_set.extend(tri_roots.iter().copied());
            root_set.extend(inst_roots.iter().copied());
            self.collect_hit_status_facts(&root_set, scope, &mut hit_facts);
        }

        let mut tags: HashMap<Value, BvhTag> = HashMap::new();
        let mut tag_facts: HashMap<Value, Vec<(Bool, bool)>> = HashMap::new();
        let mut work: Vec<Value> = Vec::new();
        fn set_tag(
            tags: &mut HashMap<Value, BvhTag>,
            tag_facts: &mut HashMap<Value, Vec<(Bool, bool)>>,
            work: &mut Vec<Value>,
            v: Value,
            tag: BvhTag,
            facts: Vec<(Bool, bool)>,
        ) -> bool {
            if let Some(&prev) = tags.get(&v) {
                if prev != tag {
                    return false;
                }
                // Merge lane facts conservatively: keep only facts common to both incoming paths.
                if let Some(prev_f) = tag_facts.get_mut(&v) {
                    let old_len = prev_f.len();
                    prev_f.retain(|item| facts.contains(item));
                    if prev_f.len() != old_len {
                        work.push(v);
                    }
                }
                return true;
            }
            tags.insert(v, tag);
            tag_facts.insert(v, facts);
            work.push(v);
            true
        }

        for &v in inst_roots {
            if !set_tag(
                &mut tags,
                &mut tag_facts,
                &mut work,
                v,
                BvhTag::InstNode,
                hit_facts.clone(),
            ) {
                meta_fail!("line {}", line!());
            }
        }
        for &v in tri_roots {
            if !set_tag(
                &mut tags,
                &mut tag_facts,
                &mut work,
                v,
                BvhTag::TriNode,
                hit_facts.clone(),
            ) {
                meta_fail!("line {}", line!());
            }
        }
        for &v in inst_byte_off_lo_roots {
            if !set_tag(
                &mut tags,
                &mut tag_facts,
                &mut work,
                v,
                BvhTag::InstByteOff(0),
                Vec::new(),
            ) {
                meta_fail!("line {}", line!());
            }
        }
        for &v in inst_addr_hi_roots {
            if !set_tag(
                &mut tags,
                &mut tag_facts,
                &mut work,
                v,
                BvhTag::AddrHi,
                Vec::new(),
            ) {
                meta_fail!("line {}", line!());
            }
        }

        let mut loads: HashMap<Site, RayMetaKind> = HashMap::new();
        // Deferred two-operand adds whose partner wasn't tagged yet (makes worklist order-independent).
        let mut deferred: Vec<(Value, usize, usize)> = Vec::new();

        for round in 0..6 {
            while let Some(v) = work.pop() {
                let tag = tags[&v];
                let v_facts = tag_facts.get(&v).cloned().unwrap_or_default();

                // If `v` feeds another already-lifted loop, only allow it as a `CommittedStatusTriNode`
                // or `CopyOf` fallback (never as ray coordinates, mask, or flags).
                for other in lifted {
                    if ray_input_contains_val(other.origin, v)
                        || ray_input_contains_val(other.dir, v)
                        || matches!(other.t_max, RayInput::Val(x) if x == v)
                        || matches!(other.t_min, Some(RayInput::Val(x)) if x == v)
                        || other.active_ray_mask == Some(v)
                        || matches!(other.instance_mask, RayInput::Val(x) | RayInput::ShiftedMask(x) if x == v)
                        || matches!(other.ray_flags, RayInput::Val(x) | RayInput::ShiftedMask(x) if x == v)
                    {
                        meta_fail!("line {}", line!());
                    }
                    for out in &other.outputs {
                        if out.fallback == Some(v)
                            && !matches!(
                                out.output,
                                RayOutput::CommittedStatusTriNode | RayOutput::CopyOf(_)
                            )
                        {
                            meta_fail!("line {}", line!());
                        }
                        if out.output == RayOutput::CopyOf(v)
                            && !set_tag(
                                &mut tags,
                                &mut tag_facts,
                                &mut work,
                                out.value,
                                tag,
                                v_facts.clone(),
                            )
                        {
                            meta_fail!("line {}", line!());
                        }
                    }
                }

                for &(b, idx_opt) in &self.uses[v.0 as usize] {
                    if !scope.contains(&b) {
                        continue;
                    }
                    let Some(i) = idx_opt else {
                        for phi in &self.p.blocks[b].phis {
                            if phi
                                .args
                                .iter()
                                .zip(&self.p.blocks[b].preds)
                                .any(|(&arg, &pred)| arg == v && self.native_edge(b, pred))
                            {
                                // Dead merge PHIs or incoming values whose lanes are disjoint from all
                                // operand uses of `phi` do not propagate!
                                if !self.phi_incoming_reaches_use_in_scope(
                                    v,
                                    phi.value,
                                    &v_facts,
                                    scope,
                                    skipped_tail,
                                ) {
                                    continue;
                                }
                                // For intermediate BVH address/offset scratch tags (not root pointers),
                                // any merge PHI that never reaches any `global_load_*`/`s_load_*` is
                                // dead scratch register reuse after the metadata loads completed.
                                let is_root_tag = matches!(tag, BvhTag::InstNode | BvhTag::TriNode);
                                if !is_root_tag
                                    && !self.reaches_global_or_smem_load(phi.value, scope)
                                {
                                    // (scratch whose value is not the console's must be unread)
                                    if matches!(tag, BvhTag::Junk | BvhTag::VertexAddrLo | BvhTag::BlasHeaderLo)
                                        && !self.normal_scratch_dead(phi.value, b, collapsed_exit, lifted, _lifted_blocks)
                                    {
                                        meta_fail!("{tag:?} joins at B{b}@{:#x} into a value that is read", self.p.blocks[b].offset);
                                    }
                                    continue;
                                }
                                let mut phi_f_opt: Option<Vec<(Bool, bool)>> = None;
                                if let Some(margs) = self.st.phi_masks.get(&phi.value) {
                                    for ((&arg, &mb), &pred) in
                                        phi.args.iter().zip(margs).zip(&self.p.blocks[b].preds)
                                    {
                                        if arg != v {
                                            continue;
                                        }
                                        let mut f = v_facts.clone();
                                        if mb != Bool::TRUE && !f.contains(&(mb, true)) {
                                            f.push((mb, true));
                                        }
                                        if !self.bools_meet(&f)
                                            || !self.dominates(b, pred)
                                                && self.entry_kill(b, pred, phi.value, &self.edge_facts(pred, b, &f))
                                        {
                                            continue;
                                        }
                                        match &mut phi_f_opt {
                                            None => phi_f_opt = Some(f),
                                            Some(prev) => prev.retain(|item| f.contains(item)),
                                        }
                                    }
                                } else {
                                    for (&pred, &arg) in
                                        self.p.blocks[b].preds.iter().zip(&phi.args)
                                    {
                                        if arg != v {
                                            continue;
                                        }
                                        let f = self.edge_facts(pred, b, &v_facts);
                                        if !self.bools_meet(&f)
                                            || !self.dominates(b, pred) && self.entry_kill(b, pred, phi.value, &f)
                                        {
                                            continue;
                                        }
                                        match &mut phi_f_opt {
                                            None => phi_f_opt = Some(f),
                                            Some(prev) => prev.retain(|item| f.contains(item)),
                                        }
                                    }
                                }
                                let Some(phi_f) = phi_f_opt else {
                                    continue;
                                };
                                if !set_tag(
                                    &mut tags,
                                    &mut tag_facts,
                                    &mut work,
                                    phi.value,
                                    tag,
                                    phi_f,
                                ) {
                                    meta_fail!(
                                        "PHI clash at B{b}@{:#x} phi={:?}({:?}) incoming={v:?}({tag:?}) prev={:?}",
                                        self.p.blocks[b].offset,
                                        phi.value,
                                        phi.reg,
                                        tags.get(&phi.value)
                                    );
                                }
                            }
                        }
                        continue;
                    };
                    if let Some((tb, sk)) = skipped_tail
                        && b == tb
                        && sk.contains(&i)
                    {
                        continue;
                    }
                    let inst = &self.p.blocks[b].insts[i];
                    let ops = operand_reads(self.p, inst);
                    let is_op_read = inst
                        .reads
                        .iter()
                        .any(|&(r, rv)| rv == v && ops.contains(&r));
                    if !is_op_read {
                        if let Some(g) = self.st.guards[b][i] {
                            let keep_taint = matches!(tag, BvhTag::InstNode | BvhTag::TriNode);
                            let kill_cond = if self.is_waterfall_kill_block(b, v) {
                                self.st.reach[b]
                            } else {
                                g
                            };
                            let mut nf = v_facts.clone();
                            if !nf.contains(&(kill_cond, false)) {
                                nf.push((kill_cond, false));
                            }
                            if self.bools_meet(&nf) {
                                for &(r, rv) in &inst.reads {
                                    if rv == v
                                        && let Some(w) = inst.write(r)
                                        && matches!(tag, BvhTag::Junk | BvhTag::VertexAddrLo | BvhTag::BlasHeaderLo)
                                        && !self.reaches_global_or_smem_load(w, scope)
                                        && !self.normal_scratch_dead(w, b, collapsed_exit, lifted, _lifted_blocks)
                                    {
                                        meta_fail!("{tag:?} kept by a masked write at B{b}:{i}@{:#x} and read", inst.machine.offset);
                                    }
                                    if rv == v
                                        && let Some(w) = inst.write(r)
                                        && self.value_reaches_op_use_under(
                                            w,
                                            nf.clone(),
                                            scope,
                                            skipped_tail,
                                        )
                                        && (keep_taint
                                            || self.reaches_global_or_smem_load(w, scope))
                                        && !set_tag(
                                            &mut tags,
                                            &mut tag_facts,
                                            &mut work,
                                            w,
                                            tag,
                                            nf.clone(),
                                        )
                                    {
                                        meta_fail!(
                                            "guarded overwrite clash at B{b}:{i}@{:#x} w={w:?} tag={tag:?} prev={:?}",
                                            inst.machine.offset,
                                            tags.get(&w)
                                        );
                                    }
                                }
                            }
                        }
                        continue;
                    }

                    // Skip any operand read whose active lanes are provably disjoint from `v_facts`
                    // (e.g. a `v_cmp_ge_f32` reading the newly-overwritten float value inside the same
                    // guarded EXEC scope where `v`'s old `TriNode` only survived on `!g`!).
                    {
                        let mut use_check = v_facts.clone();
                        use_check.push((self.st.reach[b], true));
                        if let Some(g) = self.st.guards[b][i] {
                            use_check.push((g, true));
                        } else if inst.name().starts_with("v_cmp_")
                            && let Some(eg) = self.same_exec_scope_guard(b, i)
                        {
                            use_check.push((eg, true));
                        }
                        if !self.bools_meet(&use_check) {
                            continue;
                        }
                    }

                    let n = inst.name();
                    // Simple copies preserve every tag.
                    if matches!(n, "v_mov_b32" | "s_mov_b32") {
                        if let Some(&(_, w)) = inst.writes.first()
                            && !set_tag(
                                &mut tags,
                                &mut tag_facts,
                                &mut work,
                                w,
                                tag,
                                v_facts.clone(),
                            )
                        {
                            meta_fail!(
                                "mov clash at B{b}:{i}@{:#x} w={w:?} tag={tag:?} prev={:?}",
                                inst.machine.offset,
                                tags.get(&w)
                            );
                        }
                        continue;
                    }

                    // Pure status tests allowed on `InstNode`, `TriNode`, `StatusBits`.
                    if matches!(tag, BvhTag::InstNode | BvhTag::TriNode | BvhTag::StatusBits) {
                        match n {
                            "v_cmp_eq_u32" | "v_cmp_ne_u32" | "v_cmpx_eq_u32" | "v_cmpx_ne_u32"
                            | "v_cmp_eq_i32" | "v_cmp_ne_i32" | "v_cmpx_eq_i32"
                            | "v_cmpx_ne_i32" | "s_cmp_eq_u32" | "s_cmp_lg_u32"
                            | "s_cmp_eq_i32" | "s_cmp_lg_i32"
                                if other_const_arg(inst, v) == Some(0) =>
                            {
                                continue;
                            }
                            "v_cmp_lt_u32" | "v_cmp_gt_u32" | "v_cmpx_lt_u32" | "v_cmpx_gt_u32"
                            | "v_cmp_ge_u32" | "v_cmp_le_u32"
                                if matches!(other_const_arg(inst, v), Some(0) | Some(4)) =>
                            {
                                continue;
                            }
                            "v_and_b32" | "s_and_b32" if other_const_arg(inst, v) == Some(4) => {
                                if let Some(&(_, w)) = inst.writes.first()
                                    && !set_tag(
                                        &mut tags,
                                        &mut tag_facts,
                                        &mut work,
                                        w,
                                        BvhTag::StatusBits,
                                        v_facts.clone(),
                                    )
                                {
                                    meta_fail!("line {}", line!());
                                }
                                continue;
                            }
                            _ => {}
                        }
                    }

                    match tag {
                        BvhTag::StatusBits => meta_fail!(
                            "StatusBits used by {n} at B{b}:{i}@{:#x}",
                            self.p.blocks[b].insts[i].machine.offset
                        ),
                        BvhTag::InstNode => {
                            if matches!(n, "v_lshrrev_b32" | "s_lshr_b32")
                                && other_const_arg(inst, v) == Some(3)
                            {
                                let w = inst.writes.first()?.1;
                                if !set_tag(
                                    &mut tags,
                                    &mut tag_facts,
                                    &mut work,
                                    w,
                                    BvhTag::InstNodeShr3,
                                    v_facts.clone(),
                                ) {
                                    meta_fail!("InstNodeShr3 clash at B{b}:{i}");
                                }
                            } else {
                                meta_fail!(
                                    "InstNode used by {n} at B{b}:{i}@{:#x} v={v:?} v_facts={v_facts:?} reach={:?} g={:?}",
                                    self.p.blocks[b].insts[i].machine.offset,
                                    self.st.reach[b],
                                    self.st.guards[b][i]
                                );
                            }
                        }
                        BvhTag::InstNodeShr3 => {
                            if matches!(n, "v_lshlrev_b64" | "s_lshl_b64")
                                && has_const_operand(inst, 6)
                            {
                                let lo = inst.writes.first()?.1;
                                if !set_tag(
                                    &mut tags,
                                    &mut tag_facts,
                                    &mut work,
                                    lo,
                                    BvhTag::InstByteOff(0),
                                    v_facts.clone(),
                                ) {
                                    meta_fail!("InstByteOff clash at B{b}:{i}");
                                }
                                if let Some(&(_, hi)) = inst.writes.get(1)
                                    && !set_tag(
                                        &mut tags,
                                        &mut tag_facts,
                                        &mut work,
                                        hi,
                                        BvhTag::AddrHi,
                                        v_facts.clone(),
                                    )
                                {
                                    meta_fail!("AddrHi clash at B{b}:{i}");
                                }
                            } else if matches!(n, "v_lshlrev_b32" | "s_lshl_b32")
                                && other_const_arg(inst, v) == Some(6)
                            {
                                let lo = inst.writes.first()?.1;
                                if !set_tag(
                                    &mut tags,
                                    &mut tag_facts,
                                    &mut work,
                                    lo,
                                    BvhTag::InstByteOff(0),
                                    v_facts.clone(),
                                ) {
                                    meta_fail!("InstByteOff32 clash at B{b}:{i}");
                                }
                            } else {
                                meta_fail!(
                                    "InstNodeShr3 used by {n} at B{b}:{i}@{:#x}",
                                    self.p.blocks[b].insts[i].machine.offset
                                );
                            }
                        }
                        BvhTag::InstByteOff(off) => {
                            if matches!(n, "v_or_b32" | "s_or_b32")
                                && let Some(k) = other_const_arg(inst, v)
                                && k < 128
                            {
                                let w = inst.writes.first()?.1;
                                if !set_tag(
                                    &mut tags,
                                    &mut tag_facts,
                                    &mut work,
                                    w,
                                    BvhTag::InstByteOff(off | k),
                                    v_facts.clone(),
                                ) {
                                    meta_fail!("InstByteOff or clash at B{b}:{i}");
                                }
                            } else if matches!(
                                n,
                                "v_add_co_u32" | "v_add_nc_u32" | "s_add_u32" | "s_add_i32"
                            ) {
                                if let Some(k) = other_const_arg(inst, v)
                                    && k < 128
                                {
                                    let w = inst.writes.first()?.1;
                                    if !set_tag(
                                        &mut tags,
                                        &mut tag_facts,
                                        &mut work,
                                        w,
                                        BvhTag::InstByteOff(off + k),
                                        v_facts.clone(),
                                    ) {
                                        meta_fail!("InstByteOff addk clash at B{b}:{i}");
                                    }
                                } else {
                                    let base_v = match other_val_arg(inst, v) { Some(x) => x, None => meta_fail!("line {}", line!()) };
                                    let base_off =
                                        match self.extract_base_low_offset(base_v, tlas_base, 0) {
                                            Some(x) => x,
                                            None => meta_fail!(
                                                "line {} InstByteOff({off}) added to {} at B{b}:{i}@{:#x}: not a known structure's base",
                                                line!(),
                                                self.describe(base_v),
                                                inst.machine.offset
                                            ),
                                        };
                                    let lo = inst.writes.first()?.1;
                                    if !set_tag(
                                        &mut tags,
                                        &mut tag_facts,
                                        &mut work,
                                        lo,
                                        BvhTag::InstAddrLo(off + base_off),
                                        v_facts.clone(),
                                    ) {
                                        meta_fail!("InstAddrLo clash at B{b}:{i}");
                                    }
                                    // Allow carry-out into `addc` / `add_co_ci`.
                                    for &(wr, wv) in inst.writes.iter().skip(1) {
                                        if matches!(wr, Reg::S(_) | Reg::Scc)
                                            && !set_tag(
                                                &mut tags,
                                                &mut tag_facts,
                                                &mut work,
                                                wv,
                                                BvhTag::AddrCarry,
                                                v_facts.clone(),
                                            )
                                        {
                                            meta_fail!("AddrCarry clash at B{b}:{i}");
                                        }
                                    }
                                }
                            } else {
                                meta_fail!(
                                    "InstByteOff({off}) used by {n} at B{b}:{i}@{:#x}",
                                    self.p.blocks[b].insts[i].machine.offset
                                );
                            }
                        }
                        BvhTag::InstAddrLo(off) => {
                            if matches!(n, "v_or_b32" | "s_or_b32")
                                && let Some(k) = other_const_arg(inst, v)
                                && k < 128
                            {
                                let w = inst.writes.first()?.1;
                                if !set_tag(
                                    &mut tags,
                                    &mut tag_facts,
                                    &mut work,
                                    w,
                                    BvhTag::InstAddrLo(off | k),
                                    v_facts.clone(),
                                ) {
                                    meta_fail!("InstAddrLo or clash at B{b}:{i}");
                                }
                            } else if matches!(n, "v_add_co_u32" | "v_add_nc_u32" | "s_add_u32")
                                && let Some(k) = other_const_arg(inst, v)
                                && k < 128
                            {
                                let w = inst.writes.first()?.1;
                                if !set_tag(
                                    &mut tags,
                                    &mut tag_facts,
                                    &mut work,
                                    w,
                                    BvhTag::InstAddrLo(off + k),
                                    v_facts.clone(),
                                ) {
                                    meta_fail!("InstAddrLo addk clash at B{b}:{i}");
                                }
                                for &(wr, wv) in inst.writes.iter().skip(1) {
                                    if matches!(wr, Reg::S(_) | Reg::Scc)
                                        && !set_tag(
                                            &mut tags,
                                            &mut tag_facts,
                                            &mut work,
                                            wv,
                                            BvhTag::AddrCarry,
                                            v_facts.clone(),
                                        )
                                    {
                                        meta_fail!("InstAddrLo carry clash at B{b}:{i}");
                                    }
                                }
                            } else if let Some((ndw, imm_off)) = flat_or_smem_load_info(inst, v) {
                                let total = match off.checked_add(imm_off) { Some(x) => x, None => meta_fail!("line {}", line!()) };
                                let kind = match (ndw, total) {
                                    (1, 48) => {
                                        let dst = inst.writes.first()?.1;
                                        if !self.uses_only_low_24_bits(dst, scope) {
                                            meta_fail!(
                                                "InstId low24 failed at B{b}:{i}@{:#x}",
                                                self.p.blocks[b].insts[i].machine.offset
                                            );
                                        }
                                        RayMetaKind::InstanceId
                                    }
                                    (1, 52) => {
                                        let dst = inst.writes.first()?.1;
                                        if !self.uses_only_low_24_bits(dst, scope) {
                                            meta_fail!(
                                                "InstContrib low24 failed at B{b}:{i}@{:#x}",
                                                self.p.blocks[b].insts[i].machine.offset
                                            );
                                        }
                                        RayMetaKind::InstanceContribution
                                    }
                                    (1, 60) => {
                                        let dst = inst.writes.first()?.1;
                                        if !set_tag(
                                            &mut tags,
                                            &mut tag_facts,
                                            &mut work,
                                            dst,
                                            BvhTag::BlasBaseShr8,
                                            v_facts.clone(),
                                        ) {
                                            meta_fail!("BlasBaseShr8 clash at B{b}:{i}");
                                        }
                                        RayMetaKind::BlasBaseZero
                                    }
                                    (1, 112) => RayMetaKind::InstanceIndex,
                                    (n_dw, t) if t < 48 && t % 4 == 0 && t + 4 * n_dw <= 48 => {
                                        RayMetaKind::ObjectToWorld(t)
                                    }
                                    _ => meta_fail!(
                                        "InstAddrLo({total}, ndw={ndw}) unsupported load at B{b}:{i}@{:#x}",
                                        self.p.blocks[b].insts[i].machine.offset
                                    ),
                                };
                                if let Some(&prev) = loads.get(&(b, i))
                                    && prev != kind
                                {
                                    meta_fail!("InstAddrLo load kind clash at B{b}:{i}");
                                }
                                loads.insert((b, i), kind);
                            } else {
                                meta_fail!(
                                    "InstAddrLo({off}) used by {n} at B{b}:{i}@{:#x}",
                                    self.p.blocks[b].insts[i].machine.offset
                                );
                            }
                        }
                        BvhTag::AddrHi => {
                            if matches!(n, "v_add_co_ci_u32" | "s_addc_u32") {
                                let w = inst.writes.first()?.1;
                                if !set_tag(
                                    &mut tags,
                                    &mut tag_facts,
                                    &mut work,
                                    w,
                                    BvhTag::AddrHi,
                                    v_facts.clone(),
                                ) {
                                    meta_fail!("AddrHi addc clash at B{b}:{i}");
                                }
                            } else if flat_or_smem_load_hi_only(inst, v) {
                                // High address word of a replaced `global_load_*` / `s_load_*`: checked via lo word!
                            } else {
                                meta_fail!(
                                    "AddrHi used by {n} at B{b}:{i}@{:#x}",
                                    self.p.blocks[b].insts[i].machine.offset
                                );
                            }
                        }
                        BvhTag::AddrCarry => {
                            if matches!(n, "v_add_co_ci_u32" | "s_addc_u32") {
                                let w = inst.writes.first()?.1;
                                if !tags.contains_key(&w)
                                    && !set_tag(
                                        &mut tags,
                                        &mut tag_facts,
                                        &mut work,
                                        w,
                                        BvhTag::AddrHi,
                                        v_facts.clone(),
                                    )
                                {
                                    meta_fail!("AddrCarry hi clash at B{b}:{i}");
                                }
                            } else {
                                meta_fail!(
                                    "AddrCarry used by {n} at B{b}:{i}@{:#x}",
                                    self.p.blocks[b].insts[i].machine.offset
                                );
                            }
                        }
                        BvhTag::BlasBaseShr8 => {
                            if matches!(n, "v_lshlrev_b64" | "s_lshl_b64")
                                && has_const_operand(inst, 8)
                            {
                                let lo = inst.writes.first()?.1;
                                if !set_tag(
                                    &mut tags,
                                    &mut tag_facts,
                                    &mut work,
                                    lo,
                                    BvhTag::BlasBaseLo,
                                    v_facts.clone(),
                                ) {
                                    meta_fail!("BlasBaseLo clash at B{b}:{i}");
                                }
                                if let Some(&(_, hi)) = inst.writes.get(1)
                                    && !set_tag(
                                        &mut tags,
                                        &mut tag_facts,
                                        &mut work,
                                        hi,
                                        BvhTag::AddrHi,
                                        v_facts.clone(),
                                    )
                                {
                                    meta_fail!("AddrHi clash at B{b}:{i}");
                                }
                            } else if matches!(n, "v_lshlrev_b32" | "s_lshl_b32")
                                && other_const_arg(inst, v) == Some(8)
                            {
                                let lo = inst.writes.first()?.1;
                                if !set_tag(
                                    &mut tags,
                                    &mut tag_facts,
                                    &mut work,
                                    lo,
                                    BvhTag::BlasBaseLo,
                                    v_facts.clone(),
                                ) {
                                    meta_fail!("BlasBaseLo32 clash at B{b}:{i}");
                                }
                            } else {
                                meta_fail!(
                                    "BlasBaseShr8 used by {n} at B{b}:{i}@{:#x}",
                                    self.p.blocks[b].insts[i].machine.offset
                                );
                            }
                        }
                        BvhTag::BlasBaseLo => {
                            if self.normals
                                && n == "v_or_b32"
                                && address::plain(inst)
                                && other_const_arg(inst, v) == Some(60)
                            {
                                let w = inst.writes.first()?.1;
                                if !set_tag(&mut tags, &mut tag_facts, &mut work, w, BvhTag::BlasHeaderLo, v_facts.clone()) {
                                    meta_fail!("BlasHeaderLo clash at B{b}:{i}");
                                }
                            } else if matches!(
                                n,
                                "v_add_co_u32" | "v_add_nc_u32" | "s_add_u32" | "v_or_b32"
                            ) {
                                let other_v = match other_val_arg(inst, v) { Some(x) => x, None => meta_fail!("line {}", line!()) };
                                let other_tag = tags.get(&other_v).copied();
                                let out_tag = match other_tag {
                                    Some(BvhTag::TriByteOff(off)) => BvhTag::TriAddrLo(off),
                                    Some(BvhTag::TriByteOffPrim) => BvhTag::TriAddrPrimLo,
                                    None if round < 5 => {
                                        deferred.push((v, b, i));
                                        continue;
                                    }
                                    _ => meta_fail!(
                                        "BlasBaseLo add bad other_tag={other_tag:?} at B{b}:{i}@{:#x}",
                                        self.p.blocks[b].insts[i].machine.offset
                                    ),
                                };
                                let lo = inst.writes.first()?.1;
                                if !set_tag(
                                    &mut tags,
                                    &mut tag_facts,
                                    &mut work,
                                    lo,
                                    out_tag,
                                    v_facts.clone(),
                                ) {
                                    meta_fail!(
                                        "BlasBaseLo out_tag={out_tag:?} clash (prev={:?}) at B{b}:{i}@{:#x}",
                                        tags.get(&lo),
                                        self.p.blocks[b].insts[i].machine.offset
                                    );
                                }
                                for &(wr, wv) in inst.writes.iter().skip(1) {
                                    if matches!(wr, Reg::S(_) | Reg::Scc)
                                        && !set_tag(
                                            &mut tags,
                                            &mut tag_facts,
                                            &mut work,
                                            wv,
                                            BvhTag::AddrCarry,
                                            v_facts.clone(),
                                        )
                                    {
                                        meta_fail!("BlasBaseLo carry clash at B{b}:{i}");
                                    }
                                }
                            } else {
                                meta_fail!(
                                    "BlasBaseLo used by {n} at B{b}:{i}@{:#x}",
                                    self.p.blocks[b].insts[i].machine.offset
                                );
                            }
                        }
                        BvhTag::TriNode => {
                            if matches!(n, "v_lshrrev_b32" | "s_lshr_b32")
                                && other_const_arg(inst, v) == Some(3)
                            {
                                let w = inst.writes.first()?.1;
                                if !set_tag(
                                    &mut tags,
                                    &mut tag_facts,
                                    &mut work,
                                    w,
                                    BvhTag::TriNodeShr3,
                                    v_facts.clone(),
                                ) {
                                    meta_fail!("TriNodeShr3 clash at B{b}:{i}");
                                }
                            } else if matches!(n, "v_and_b32" | "s_and_b32")
                                && other_const_arg(inst, v) == Some(7)
                            {
                                let w = inst.writes.first()?.1;
                                if !set_tag(
                                    &mut tags,
                                    &mut tag_facts,
                                    &mut work,
                                    w,
                                    BvhTag::TriSlot,
                                    v_facts.clone(),
                                ) {
                                    meta_fail!("TriSlot clash at B{b}:{i}");
                                }
                            } else {
                                meta_fail!(
                                    "TriNode used by {n} at B{b}:{i}@{:#x} v={v:?} def={:?} v_facts={v_facts:?} g={:?} eg={:?}",
                                    self.p.blocks[b].insts[i].machine.offset,
                                    self.defs.get(v.0 as usize),
                                    self.st.guards[b][i],
                                    self.same_exec_scope_guard(b, i)
                                );
                            }
                        }
                        BvhTag::TriNodeShr3 => {
                            if matches!(n, "v_lshlrev_b64" | "s_lshl_b64")
                                && has_const_operand(inst, 6)
                            {
                                let lo = inst.writes.first()?.1;
                                if !set_tag(
                                    &mut tags,
                                    &mut tag_facts,
                                    &mut work,
                                    lo,
                                    BvhTag::TriByteOff(0),
                                    v_facts.clone(),
                                ) {
                                    meta_fail!("TriByteOff clash at B{b}:{i}");
                                }
                                if let Some(&(_, hi)) = inst.writes.get(1)
                                    && !set_tag(
                                        &mut tags,
                                        &mut tag_facts,
                                        &mut work,
                                        hi,
                                        BvhTag::AddrHi,
                                        v_facts.clone(),
                                    )
                                {
                                    meta_fail!("TriNodeShr3 hi clash at B{b}:{i}");
                                }
                            } else if matches!(n, "v_lshlrev_b32" | "s_lshl_b32")
                                && other_const_arg(inst, v) == Some(6)
                            {
                                let lo = inst.writes.first()?.1;
                                if !set_tag(
                                    &mut tags,
                                    &mut tag_facts,
                                    &mut work,
                                    lo,
                                    BvhTag::TriByteOff(0),
                                    v_facts.clone(),
                                ) {
                                    meta_fail!("TriByteOff32 clash at B{b}:{i}");
                                }
                            } else {
                                meta_fail!(
                                    "TriNodeShr3 used by {n} at B{b}:{i}@{:#x}",
                                    self.p.blocks[b].insts[i].machine.offset
                                );
                            }
                        }
                        BvhTag::TriSlot => {
                            // Valid triangle leaf types are 0..=3. The status
                            // surrogate (0 on miss, 1 on hit) satisfies the same
                            // type test. Require the actual low-three-bit extract.
                            if n == "v_cmpx_gt_u32"
                                && address::plain(inst)
                                && two_src_operands(inst).is_some_and(|(a, b)| {
                                    const_operand(a) == Some(4) && operand_val(inst, b) == Some(v)
                                })
                                && self.def_inst(v).is_some_and(|(_, def)| {
                                    address::plain(def)
                                        && def.name() == "v_and_b32"
                                        && def.writes.first().is_some_and(|w| w.1 == v)
                                        && other_val_from_const_op(def, 7).is_some_and(|src| {
                                            tags.get(&src) == Some(&BvhTag::TriNode)
                                        })
                                })
                            {
                                continue;
                            }
                            if n == "v_lshl_add_u32"
                                && let Fields::Valu(f) = &inst.fields
                                && f.src.len() >= 3
                                && const_operand(&f.src[1]) == Some(2)
                                && const_operand(&f.src[2]) == Some(52)
                            {
                                let w = inst.writes.first()?.1;
                                if !set_tag(
                                    &mut tags,
                                    &mut tag_facts,
                                    &mut work,
                                    w,
                                    BvhTag::TriPrimOff,
                                    v_facts.clone(),
                                ) {
                                    meta_fail!("TriPrimOff clash at B{b}:{i}");
                                }
                            } else if matches!(n, "v_lshlrev_b32" | "s_lshl_b32")
                                && other_const_arg(inst, v) == Some(2)
                            {
                                let w = inst.writes.first()?.1;
                                if !set_tag(
                                    &mut tags,
                                    &mut tag_facts,
                                    &mut work,
                                    w,
                                    BvhTag::TriSlotShl2,
                                    v_facts.clone(),
                                ) {
                                    meta_fail!("TriSlotShl2 clash at B{b}:{i}");
                                }
                            } else if matches!(n, "v_min_u32" | "v_min_i32") {
                                let w = inst.writes.first()?.1;
                                if !set_tag(
                                    &mut tags,
                                    &mut tag_facts,
                                    &mut work,
                                    w,
                                    BvhTag::TriSlot,
                                    v_facts.clone(),
                                ) {
                                    meta_fail!("TriSlot min clash at B{b}:{i}");
                                }
                            } else if matches!(
                                n,
                                "v_cmp_lt_u32" | "v_cmp_gt_u32" | "v_cmp_eq_u32" | "v_cmp_ne_u32"
                            ) {
                                let w = inst.writes.first()?.1;
                                if !set_tag(
                                    &mut tags,
                                    &mut tag_facts,
                                    &mut work,
                                    w,
                                    BvhTag::TriSlotCmp,
                                    v_facts.clone(),
                                ) {
                                    meta_fail!("TriSlotCmp clash at B{b}:{i}");
                                }
                            } else if self.normals && normal::junk_op(inst) {
                                let w = inst.writes.first()?.1;
                                if !set_tag(&mut tags, &mut tag_facts, &mut work, w, BvhTag::Junk, v_facts.clone()) {
                                    meta_fail!("Junk clash at B{b}:{i}");
                                }
                            } else {
                                meta_fail!(
                                    "TriSlot used by {n} at B{b}:{i}@{:#x}",
                                    self.p.blocks[b].insts[i].machine.offset
                                );
                            }
                        }
                        BvhTag::TriSlotShl2 => {
                            if matches!(n, "v_add_nc_u32" | "v_add_co_u32" | "v_or_b32")
                                && other_const_arg(inst, v) == Some(52)
                            {
                                let w = inst.writes.first()?.1;
                                if !set_tag(
                                    &mut tags,
                                    &mut tag_facts,
                                    &mut work,
                                    w,
                                    BvhTag::TriPrimOff,
                                    v_facts.clone(),
                                ) {
                                    meta_fail!("TriPrimOff2 clash at B{b}:{i}");
                                }
                            } else if self.normals && normal::junk_op(inst) {
                                let w = inst.writes.first()?.1;
                                if !set_tag(&mut tags, &mut tag_facts, &mut work, w, BvhTag::Junk, v_facts.clone()) {
                                    meta_fail!("Junk clash at B{b}:{i}");
                                }
                            } else {
                                meta_fail!(
                                    "TriSlotShl2 used by {n} at B{b}:{i}@{:#x}",
                                    self.p.blocks[b].insts[i].machine.offset
                                );
                            }
                        }
                        BvhTag::TriSlotCmp => {
                            if n == "v_cndmask_b32" {
                                let w = inst.writes.first()?.1;
                                if !set_tag(
                                    &mut tags,
                                    &mut tag_facts,
                                    &mut work,
                                    w,
                                    BvhTag::TriPrimOff,
                                    v_facts.clone(),
                                ) {
                                    meta_fail!("TriSlotCmp cnd clash at B{b}:{i}");
                                }
                            } else {
                                meta_fail!(
                                    "TriSlotCmp used by {n} at B{b}:{i}@{:#x}",
                                    self.p.blocks[b].insts[i].machine.offset
                                );
                            }
                        }
                        BvhTag::TriPrimOff => {
                            if n == "v_cndmask_b32" {
                                let w = inst.writes.first()?.1;
                                if !set_tag(
                                    &mut tags,
                                    &mut tag_facts,
                                    &mut work,
                                    w,
                                    BvhTag::TriPrimOff,
                                    v_facts.clone(),
                                ) {
                                    meta_fail!("TriPrimOff cnd clash at B{b}:{i}");
                                }
                            } else if matches!(n, "v_add_co_u32" | "v_add_nc_u32" | "v_or_b32") {
                                let other_v = match other_val_arg(inst, v) { Some(x) => x, None => meta_fail!("line {}", line!()) };
                                let out_tag = match tags.get(&other_v).copied() {
                                    Some(BvhTag::TriByteOff(_)) => BvhTag::TriByteOffPrim,
                                    Some(BvhTag::TriAddrLo(0)) => BvhTag::TriAddrPrimLo,
                                    None if round < 5 => {
                                        deferred.push((v, b, i));
                                        continue;
                                    }
                                    _other => meta_fail!(
                                        "TriPrimOff add bad other={_other:?} at B{b}:{i}@{:#x}",
                                        self.p.blocks[b].insts[i].machine.offset
                                    ),
                                };
                                let w = inst.writes.first()?.1;
                                if !set_tag(
                                    &mut tags,
                                    &mut tag_facts,
                                    &mut work,
                                    w,
                                    out_tag,
                                    v_facts.clone(),
                                ) {
                                    meta_fail!(
                                        "TriPrimOff add clash at B{b}:{i}@{:#x} out={out_tag:?} prev={:?}",
                                        self.p.blocks[b].insts[i].machine.offset,
                                        tags.get(&w)
                                    );
                                }
                                for &(wr, wv) in inst.writes.iter().skip(1) {
                                    if matches!(wr, Reg::S(_) | Reg::Scc)
                                        && !set_tag(
                                            &mut tags,
                                            &mut tag_facts,
                                            &mut work,
                                            wv,
                                            BvhTag::AddrCarry,
                                            v_facts.clone(),
                                        )
                                    {
                                        meta_fail!("TriPrimOff carry clash at B{b}:{i}");
                                    }
                                }
                            } else {
                                meta_fail!(
                                    "TriPrimOff used by {n} at B{b}:{i}@{:#x}",
                                    self.p.blocks[b].insts[i].machine.offset
                                );
                            }
                        }
                        BvhTag::TriByteOff(off) => {
                            if matches!(n, "v_or_b32" | "s_or_b32")
                                && let Some(k) = other_const_arg(inst, v)
                                && k < 64
                            {
                                let w = inst.writes.first()?.1;
                                if !set_tag(
                                    &mut tags,
                                    &mut tag_facts,
                                    &mut work,
                                    w,
                                    BvhTag::TriByteOff(off | k),
                                    v_facts.clone(),
                                ) {
                                    meta_fail!("TriByteOff or clash at B{b}:{i}");
                                }
                            } else if matches!(n, "v_add_co_u32" | "v_add_nc_u32" | "v_or_b32") {
                                let other_v = match other_val_arg(inst, v) { Some(x) => x, None => meta_fail!("line {}", line!()) };
                                let out_tag = match tags.get(&other_v).copied() {
                                    Some(BvhTag::BlasBaseLo) => BvhTag::TriAddrLo(off),
                                    Some(BvhTag::TriPrimOff) => BvhTag::TriByteOffPrim,
                                    None if round < 5 => {
                                        deferred.push((v, b, i));
                                        continue;
                                    }
                                    _other => meta_fail!(
                                        "TriByteOff({off}) add bad other={_other:?} at B{b}:{i}@{:#x}",
                                        self.p.blocks[b].insts[i].machine.offset
                                    ),
                                };
                                let w = inst.writes.first()?.1;
                                if !set_tag(
                                    &mut tags,
                                    &mut tag_facts,
                                    &mut work,
                                    w,
                                    out_tag,
                                    v_facts.clone(),
                                ) {
                                    meta_fail!(
                                        "TriByteOff({off}) add clash at B{b}:{i}@{:#x} out={out_tag:?} prev={:?}",
                                        self.p.blocks[b].insts[i].machine.offset,
                                        tags.get(&w)
                                    );
                                }
                                for &(wr, wv) in inst.writes.iter().skip(1) {
                                    if matches!(wr, Reg::S(_) | Reg::Scc)
                                        && !set_tag(
                                            &mut tags,
                                            &mut tag_facts,
                                            &mut work,
                                            wv,
                                            BvhTag::AddrCarry,
                                            v_facts.clone(),
                                        )
                                    {
                                        meta_fail!("TriByteOff carry clash at B{b}:{i}");
                                    }
                                }
                            } else {
                                meta_fail!(
                                    "TriByteOff({off}) used by {n} at B{b}:{i}@{:#x}",
                                    self.p.blocks[b].insts[i].machine.offset
                                );
                            }
                        }
                        BvhTag::TriByteOffPrim => {
                            if matches!(n, "v_add_co_u32" | "v_add_nc_u32") {
                                let w = inst.writes.first()?.1;
                                if !set_tag(
                                    &mut tags,
                                    &mut tag_facts,
                                    &mut work,
                                    w,
                                    BvhTag::TriAddrPrimLo,
                                    v_facts.clone(),
                                ) {
                                    meta_fail!(
                                        "TriByteOffPrim clash at B{b}:{i}@{:#x} prev={:?}",
                                        self.p.blocks[b].insts[i].machine.offset,
                                        tags.get(&w)
                                    );
                                }
                                for &(wr, wv) in inst.writes.iter().skip(1) {
                                    if matches!(wr, Reg::S(_) | Reg::Scc)
                                        && !set_tag(
                                            &mut tags,
                                            &mut tag_facts,
                                            &mut work,
                                            wv,
                                            BvhTag::AddrCarry,
                                            v_facts.clone(),
                                        )
                                    {
                                        meta_fail!("TriByteOffPrim carry clash at B{b}:{i}");
                                    }
                                }
                            } else {
                                meta_fail!(
                                    "TriByteOffPrim used by {n} at B{b}:{i}@{:#x}",
                                    self.p.blocks[b].insts[i].machine.offset
                                );
                            }
                        }
                        BvhTag::TriAddrLo(off) => {
                            if matches!(n, "v_or_b32" | "s_or_b32")
                                && let Some(k) = other_const_arg(inst, v)
                                && k < 64
                            {
                                let w = inst.writes.first()?.1;
                                if !set_tag(
                                    &mut tags,
                                    &mut tag_facts,
                                    &mut work,
                                    w,
                                    BvhTag::TriAddrLo(off | k),
                                    v_facts.clone(),
                                ) {
                                    meta_fail!("TriAddrLo or clash at B{b}:{i}");
                                }
                            } else if matches!(n, "v_add_co_u32" | "v_add_nc_u32")
                                && let Some(k) = other_const_arg(inst, v)
                                && k < 64
                            {
                                let w = inst.writes.first()?.1;
                                if !set_tag(
                                    &mut tags,
                                    &mut tag_facts,
                                    &mut work,
                                    w,
                                    BvhTag::TriAddrLo(off + k),
                                    v_facts.clone(),
                                ) {
                                    meta_fail!("TriAddrLo addk clash at B{b}:{i}");
                                }
                            } else if matches!(n, "v_add_co_u32" | "v_add_nc_u32")
                                && other_val_arg(inst, v)
                                    .is_some_and(|ov| tags.get(&ov) == Some(&BvhTag::TriPrimOff))
                            {
                                let w = inst.writes.first()?.1;
                                if !set_tag(
                                    &mut tags,
                                    &mut tag_facts,
                                    &mut work,
                                    w,
                                    BvhTag::TriAddrPrimLo,
                                    v_facts.clone(),
                                ) {
                                    meta_fail!("TriAddrLo+Prim clash at B{b}:{i}");
                                }
                            } else if self.normals
                                && off == 0
                                && n == "v_add_co_u32"
                                && address::plain(inst)
                                && let Some(ov) = other_val_arg(inst, v)
                                && (tags.get(&ov) == Some(&BvhTag::Junk) || !tags.contains_key(&ov) && round < 5)
                            {
                                if !tags.contains_key(&ov) {
                                    deferred.push((v, b, i));
                                    continue;
                                }
                                let w = inst.writes.first()?.1;
                                if !set_tag(&mut tags, &mut tag_facts, &mut work, w, BvhTag::VertexAddrLo, v_facts.clone()) {
                                    meta_fail!("VertexAddrLo clash at B{b}:{i}");
                                }
                                for &(wr, wv) in inst.writes.iter().skip(1) {
                                    if matches!(wr, Reg::S(_) | Reg::Scc)
                                        && !set_tag(&mut tags, &mut tag_facts, &mut work, wv, BvhTag::AddrCarry, v_facts.clone())
                                    {
                                        meta_fail!("VertexAddrLo carry clash at B{b}:{i}");
                                    }
                                }
                            } else if let Some((ndw, imm_off)) = flat_or_smem_load_info(inst, v) {
                                let total = match off.checked_add(imm_off) { Some(x) => x, None => meta_fail!("line {}", line!()) };
                                let kind = match (ndw, total) {
                                    (1, 60) if self.normals => {
                                        let dst = inst.writes.first()?.1;
                                        if !set_tag(&mut tags, &mut tag_facts, &mut work, dst, BvhTag::Junk, v_facts.clone()) {
                                            meta_fail!("rotation byte clash at B{b}:{i}");
                                        }
                                        RayMetaKind::TriRotationZero
                                    }
                                    (1, 48) => {
                                        let dst = inst.writes.first()?.1;
                                        if !self.uses_only_shr_8(dst, scope) {
                                            meta_fail!(
                                                "GeomIdx shr8 failed at B{b}:{i}@{:#x}",
                                                self.p.blocks[b].insts[i].machine.offset
                                            );
                                        }
                                        RayMetaKind::GeometryIndexShl8
                                    }
                                    (1, 52) | (1, 56) => RayMetaKind::PrimitiveIndex,
                                    _ => meta_fail!(
                                        "TriAddrLo({total}, ndw={ndw}) unsupported load at B{b}:{i}@{:#x}",
                                        self.p.blocks[b].insts[i].machine.offset
                                    ),
                                };
                                if let Some(&prev) = loads.get(&(b, i))
                                    && prev != kind
                                {
                                    meta_fail!("TriAddrLo load clash at B{b}:{i}");
                                }
                                loads.insert((b, i), kind);
                            } else {
                                meta_fail!(
                                    "TriAddrLo({off}) used by {n} at B{b}:{i}@{:#x}",
                                    self.p.blocks[b].insts[i].machine.offset
                                );
                            }
                        }
                        BvhTag::Junk => {
                            if normal::junk_op(inst) {
                                let w = inst.writes.first()?.1;
                                if !set_tag(&mut tags, &mut tag_facts, &mut work, w, BvhTag::Junk, v_facts.clone()) {
                                    meta_fail!("Junk clash at B{b}:{i}");
                                }
                            } else if n == "v_add_co_u32"
                                && address::plain(inst)
                                && let Some(ov) = other_val_arg(inst, v)
                                && (tags.get(&ov) == Some(&BvhTag::TriAddrLo(0)) || !tags.contains_key(&ov) && round < 5)
                            {
                                if !tags.contains_key(&ov) {
                                    deferred.push((v, b, i));
                                    continue;
                                }
                                let w = inst.writes.first()?.1;
                                if !set_tag(&mut tags, &mut tag_facts, &mut work, w, BvhTag::VertexAddrLo, v_facts.clone()) {
                                    meta_fail!("VertexAddrLo clash at B{b}:{i}");
                                }
                                for &(wr, wv) in inst.writes.iter().skip(1) {
                                    if matches!(wr, Reg::S(_) | Reg::Scc)
                                        && !set_tag(&mut tags, &mut tag_facts, &mut work, wv, BvhTag::AddrCarry, v_facts.clone())
                                    {
                                        meta_fail!("VertexAddrLo carry clash at B{b}:{i}");
                                    }
                                }
                            } else {
                                meta_fail!("Junk used by {n} at B{b}:{i}@{:#x}", inst.machine.offset);
                            }
                        }
                        BvhTag::VertexAddrLo | BvhTag::BlasHeaderLo => {
                            let kind = match (tag, flat_or_smem_load_info(inst, v)) {
                                (BvhTag::VertexAddrLo, Some((3, 0))) => RayMetaKind::HitVertex { role: u8::MAX, negate: false },
                                (BvhTag::BlasHeaderLo, Some((1, 0))) => RayMetaKind::BlasHeaderZero,
                                _ => meta_fail!("{tag:?} used by {n} at B{b}:{i}@{:#x}", inst.machine.offset),
                            };
                            if loads.insert((b, i), kind).is_some_and(|prev| prev != kind) {
                                meta_fail!("{tag:?} load clash at B{b}:{i}");
                            }
                        }
                        BvhTag::TriAddrPrimLo => {
                            if let Some((1, 0)) = flat_or_smem_load_info(inst, v) {
                                let kind = RayMetaKind::PrimitiveIndex;
                                if let Some(&prev) = loads.get(&(b, i))
                                    && prev != kind
                                {
                                    meta_fail!("TriAddrPrimLo load clash at B{b}:{i}");
                                }
                                loads.insert((b, i), kind);
                            } else {
                                meta_fail!(
                                    "TriAddrPrimLo used by {n} at B{b}:{i}@{:#x}",
                                    self.p.blocks[b].insts[i].machine.offset
                                );
                            }
                        }
                    }
                }
            }
            if deferred.is_empty() {
                break;
            }
            let retry = std::mem::take(&mut deferred);
            let mut pushed = HashSet::new();
            for (dv, _, _) in retry {
                if pushed.insert(dv) {
                    work.push(dv);
                }
            }
        }

        // Verify every live `AddrHi` load site ALSO had its lo word verified in `loads`!
        for (&v, &tag) in &tags {
            if matches!(tag, BvhTag::AddrHi) {
                let v_facts = tag_facts.get(&v).cloned().unwrap_or_default();
                for &(b, idx_opt) in &self.uses[v.0 as usize] {
                    if !scope.contains(&b) {
                        continue;
                    }
                    if let Some(i) = idx_opt {
                        let inst = &self.p.blocks[b].insts[i];
                        if flat_or_smem_load_hi_only(inst, v) && !loads.contains_key(&(b, i)) {
                            let mut use_check = v_facts.clone();
                            use_check.push((self.st.reach[b], true));
                            if let Some(g) = self.st.guards[b][i] {
                                use_check.push((g, true));
                            }
                            if !self.bools_meet(&use_check) {
                                continue;
                            }
                            meta_fail!(
                                "hi-only load without lo at B{b}:{i}@{:#x} tag={tag:?}",
                                inst.machine.offset
                            );
                        }
                    }
                }
            }
        }

        let tlas_high = self.def_inst(tlas_base)?.1.writes.get(1)?.1;
        if !self.metadata_addresses_proven(
            scope,
            loads.keys().copied(),
            &tags,
            tlas_high,
            skipped_tail,
            collapsed_exit,
        ) {
            meta_fail!("line {}", line!());
        }
        if loads.values().any(|k| {
            matches!(k, RayMetaKind::HitVertex { .. } | RayMetaKind::BlasHeaderZero | RayMetaKind::TriRotationZero)
        }) && let Err(what) = self.normal_blocks(scope, &mut loads, collapsed_exit, lifted, _lifted_blocks)
        {
            meta_fail!("geometric normal: {what}");
        }

        let mut out: Vec<(Site, RayMetaKind)> = loads.into_iter().collect();
        out.sort_unstable_by_key(|&(s, _)| s);
        Some(MetaAnalysisResult { loads: out })
    }

    fn metadata_addresses_proven(
        &self,
        scope: &HashSet<usize>,
        loads: impl IntoIterator<Item = Site>,
        tags: &HashMap<Value, BvhTag>,
        tlas_high: Value,
        skipped_tail: Option<(usize, &HashSet<usize>)>,
        collapsed_exit: Option<(usize, usize, &HashSet<usize>)>,
    ) -> bool {
        // A single hardware getter replaces the load on *every* incoming edge.
        // Walk the actual load addresses back through tagged definitions. A PHI
        // with another live pointer source could instead refer to a guest BVH.
        let mut needed = Vec::new();
        #[allow(unused_assignments)]
        let mut ctx = String::new();
        for (b, i) in loads {
            let inst = &self.p.blocks[b].insts[i];
            ctx = format!("load B{b}:{i}@{:#x} {}", inst.machine.offset, inst.name());
            let Some(lo) = inst
                .reads
                .iter()
                .map(|&(_, v)| v)
                .find(|&v| tags.contains_key(&v) && flat_or_smem_load_info(inst, v).is_some())
            else {
                { if std::env::var_os("VICTORY_WAVE_WHY").is_some() { eprintln!("RayQuery recognizer: meta address: line {} {}", line!(), ctx); } return false; }
            };
            let Some(hi) = inst
                .reads
                .iter()
                .map(|&(_, v)| v)
                .find(|&v| flat_or_smem_load_hi_only(inst, v))
            else {
                { if std::env::var_os("VICTORY_WAVE_WHY").is_some() { eprintln!("RayQuery recognizer: meta address: line {} {}", line!(), ctx); } return false; }
            };
            // The lanes that run the load (`address_pair` leaves out PHI edges none of them came by).
            let mut lanes = vec![(self.st.reach[b], true)];
            if let Some(g) = self.st.guards[b][i] {
                lanes.push((g, true));
            }
            let lanes: Vec<(Bool, bool)> = if self.bools_meet(&lanes) { lanes } else { Vec::new() };
            if !self.proven_address_high(lo, hi, tlas_high)
                && !self.def_inst(tlas_high).is_some_and(|(_, t)| {
                    t.writes.get(1).map(|w| w.1) == Some(tlas_high)
                        && self.address_pair(
                            Word::Ssa(lo),
                            Word::Ssa(hi),
                            (t.writes[0].1, tlas_high),
                            tags,
                            (b, &lanes),
                            0,
                        )
                })
            {
                { if std::env::var_os("VICTORY_WAVE_WHY").is_some() { eprintln!("RayQuery recognizer: meta address: line {} {}", line!(), ctx); } return false; }
            }
            needed.push((lo, Some((b, i)), (b, i)));
            if tags.contains_key(&hi) {
                needed.push((hi, Some((b, i)), (b, i)));
            }
        }
        let mut checked = HashSet::new();
        while let Some((v, load, origin)) = needed.pop() {
            if !checked.insert((v, load, origin)) {
                continue;
            }
            ctx = format!("{v:?} {:?} def {:?} for load {load:?}", tags.get(&v), self.defs[v.0 as usize].map(|d| match d {
                Def::Inst(b, i) => format!("B{b}:{i}@{:#x} {} guard {:?}", self.p.blocks[b].insts[i].machine.offset, self.p.blocks[b].insts[i].name(), self.st.guards[b][i]),
                Def::Phi(b, i) => format!("phi B{b}:{i}"),
                Def::Input(r) => format!("input {r:?}"),
            }));
            match self.defs[v.0 as usize] {
                Some(Def::Phi(b, i)) if scope.contains(&b) => {
                    let phi = &self.p.blocks[b].phis[i];
                    for (&pred, &arg) in self.p.blocks[b].preds.iter().zip(&phi.args) {
                        // Lowering retains exactly one incoming edge from this
                        // traversal. Its other exit values were classified
                        // against the canonical live-out before examining uses.
                        if !self.native_edge(b, pred)
                            || collapsed_exit.is_some_and(|(exit, kept, region)| {
                                exit == b && pred != kept && region.contains(&pred)
                            })
                        {
                            continue;
                        }
                        if tags.get(&arg) == tags.get(&v) {
                            self.own_words.borrow_mut().push((v, arg));
                            needed.push((arg, None, origin));
                        } else if self.dominates(b, origin.0) && {
                            // No lane of the load came by this edge (as in `address_pair`).
                            let mut lanes = vec![(self.st.reach[origin.0], true)];
                            if let Some(g) = self.st.guards[origin.0][origin.1] {
                                lanes.push((g, true));
                            }
                            self.bools_meet(&lanes) && !self.bools_meet(&self.edge_facts(pred, b, &lanes))
                        } {
                            continue;
                        } else if matches!(tags.get(&v), Some(BvhTag::InstNode | BvhTag::TriNode))
                            && !tags.contains_key(&arg)
                            && self.eval_const(arg, 0) == Some(0)
                        {
                            // No node: the query has committed nothing for these lanes either.
                            continue;
                        } else if collapsed_exit.is_some()
                            && self.post_path.is_none()
                            && self.foreign_ok.get()
                            && matches!(tags.get(&v), Some(BvhTag::InstNode | BvhTag::TriNode))
                            && !tags.contains_key(&arg)
                        {
                            // Taken to be another traversal's committed node (lanes this one
                            // did not run for); `run` checks that it is one and lifted.
                            self.foreign_nodes.borrow_mut().push(arg);
                            continue;
                        } else if self.normals
                            && collapsed_exit.is_some()
                            && self.post_path.is_none()
                            && self.words_ok.get()
                            && !matches!(tags.get(&v), Some(BvhTag::InstNode | BvhTag::TriNode))
                            && !tags.contains_key(&arg)
                            && { self.foreign_words.borrow_mut().push((v, arg)); true }
                        {
                            // (taken, as in `address_pair`, to be another traversal's word; `run` checks)
                            continue;
                        } else if self.phi_incoming_reaches_use_in_scope(
                            arg,
                            v,
                            &[],
                            scope,
                            skipped_tail,
                        ) {
                            { if std::env::var_os("VICTORY_WAVE_WHY").is_some() { eprintln!("RayQuery recognizer: meta address: line {} {}", line!(), ctx); } return false; }
                        }
                    }
                }
                Some(Def::Inst(b, i)) if scope.contains(&b) => {
                    let inst = &self.p.blocks[b].insts[i];
                    // A predicated write no lane of the load ran: the word before it.
                    {
                        let mut lanes = vec![(self.st.reach[origin.0], true)];
                        if let Some(g) = self.st.guards[origin.0][origin.1] {
                            lanes.push((g, true));
                        }
                        if self.bools_meet(&lanes)
                            && let Some(old) = self.masked_write_not_run(v, (origin.0, &lanes))
                        {
                            if tags.get(&old) != tags.get(&v) {
                                { if std::env::var_os("VICTORY_WAVE_WHY").is_some() { eprintln!("RayQuery recognizer: meta address: line {} {}", line!(), ctx); } return false; }
                            }
                            needed.push((old, None, origin));
                            continue;
                        }
                    }
                    // A predicated write retains the old address on some lanes and
                    // may install an unrelated guest address on the rest. A tagged
                    // operand alone also cannot establish both arms of a select.
                    if self.st.guards[b][i].is_some()
                        && !load.is_some_and(|(lb, lj)| {
                            lb == b
                                && i < lj
                                && self.mask_covers(inst, &self.p.blocks[lb].insts[lj], &[])
                        })
                        || (matches!(
                            inst.name(),
                            "v_cndmask_b32" | "s_cselect_b32" | "s_cselect_b64"
                        ) && !(tags.get(&v) == Some(&BvhTag::TriPrimOff)
                            && self.primitive_slot_select(v, tags)))
                    {
                        { if std::env::var_os("VICTORY_WAVE_WHY").is_some() { eprintln!("RayQuery recognizer: meta address: line {} {}", line!(), ctx); } return false; }
                    }
                    needed.extend(inst.reads.iter().filter_map(|&(r, arg)| {
                        (operand_reads(self.p, inst).contains(&r) && tags.contains_key(&arg))
                            .then_some((arg, load, origin))
                    }));
                }
                _ => {}
            }
        }

        true
    }

    /// Even a verified low dword can be paired with a different address space.
    /// Accept the TLAS high word or an add-with-carry from the *same* low sum.
    fn proven_address_high(&self, lo: Value, hi: Value, tlas_high: Value) -> bool {
        let hi = self.copy_word(Word::Ssa(hi));
        if matches!(hi, Word::Ssa(h) if self.tlas_word(h, tlas_high)) {
            return true;
        }
        let (Word::Ssa(lo), Word::Ssa(hi)) = (self.copy_word(Word::Ssa(lo)), hi) else {
            return false;
        };
        let (Some(low), Some(high)) = (self.unguarded_def(lo), self.unguarded_def(hi)) else {
            return false;
        };
        self.is_wide_sum(low, high, lo, hi)
            && other_val_from_const_op(high, 0)
                .is_some_and(|v| matches!(self.copy_word(Word::Ssa(v)), Word::Ssa(h) if self.tlas_word(h, tlas_high)))
    }

    /// A node offset added to an unrelated guest buffer can index arbitrary
    /// application data at the very same byte offsets as an instance record.
    fn extract_base_low_offset(&self, v: Value, tlas: Value, depth: u32) -> Option<u32> {
        if self.tlas_word(v, tlas) {
            return Some(0);
        }
        if depth >= 8 {
            return None;
        }
        if self.unpacked_tlas(v, tlas, None) {
            return Some(0);
        }
        if let Some(Def::Phi(b, i)) = self.defs[v.0 as usize] {
            let mut off = None;
            for (&p, &a) in self.p.blocks[b]
                .preds
                .iter()
                .zip(&self.p.blocks[b].phis[i].args)
            {
                if !self.native_edge(b, p) {
                    continue;
                }
                let k = self.extract_base_low_offset(a, tlas, depth + 1)?;
                if off.replace(k).is_some_and(|prev| prev != k) {
                    return None;
                }
            }
            return off;
        }
        let ((b, i), inst) = self.def_inst(v)?;
        if !address::plain(inst) || inst.writes[0].1 != v {
            return None;
        }
        // A masked VGPR definition leaves its previous, possibly unrelated,
        // pointer in the inactive lanes.
        if self.st.guards[b][i].is_some() {
            return None;
        }
        if matches!(inst.name(), "s_mov_b32" | "v_mov_b32") {
            return self.extract_base_low_offset(single_reg_src(inst)?, tlas, depth + 1);
        }
        let k = other_const_arg_any(inst)?;
        let base =
            self.extract_base_low_offset(other_val_from_const_op(inst, k)?, tlas, depth + 1)?;
        match inst.name() {
            "s_and_b32" | "v_and_b32" if k == 0xffff_ff00 => Some(base & k),
            "s_or_b32" | "v_or_b32" if k < 128 => Some(base | k),
            "s_add_u32" | "s_add_i32" | "v_add_nc_u32" | "v_add_co_u32" if k < 128 => {
                base.checked_add(k).filter(|&n| n < 256)
            }
            _ => None,
        }
    }

    /// Collects `(Bool, true)` predicates provably implied by `root != 0` for post-loop
    /// committed node pointers (matching XDXR's `status = (node != 0) ? (1 or 2) : 0; if (status != 0 || timeout)`).
    fn collect_hit_status_facts(
        &self,
        roots: &HashSet<Value>,
        scope: &HashSet<usize>,
        out: &mut Vec<(Bool, bool)>,
    ) {
        let mut nonzero_vals: HashSet<Value> = roots.clone();
        let mut true_masks: HashSet<Value> = HashSet::new();
        let mut work_nz: Vec<Value> = roots.iter().copied().collect();
        let mut work_mask: Vec<Value> = Vec::new();

        for _ in 0..6 {
            while let Some(v) = work_nz.pop() {
                for &(b, idx_opt) in &self.uses[v.0 as usize] {
                    if !scope.contains(&b) {
                        continue;
                    }
                    let Some(i) = idx_opt else {
                        // Step through a merge PHI (e.g. `exit_block` joining loop hit with bypass)
                        // so `v_cmp_ne_u32 _, 0, phi_tri_node` is recognised!
                        for phi in &self.p.blocks[b].phis {
                            if phi.args.contains(&v) && nonzero_vals.insert(phi.value) {
                                work_nz.push(phi.value);
                            }
                        }
                        continue;
                    };
                    let inst = &self.p.blocks[b].insts[i];
                    if matches!(inst.name(), "v_mov_b32" | "s_mov_b32")
                        && single_reg_src(inst) == Some(v)
                        && let Some(&(_, w)) = inst.writes.first()
                        && nonzero_vals.insert(w)
                    {
                        work_nz.push(w);
                        continue;
                    }
                    if matches!(
                        inst.name(),
                        "v_cmp_ne_u32" | "v_cmp_ne_i32" | "v_cmpx_ne_u32"
                    ) && other_const_arg(inst, v) == Some(0)
                        && let Some(&(_, mw)) = inst.writes.first()
                        && let Some(&mb) = self.st.masks.get(&mw)
                        && true_masks.insert(mw)
                    {
                        if mb != Bool::TRUE && !out.contains(&(mb, true)) {
                            out.push((mb, true));
                        }
                        work_mask.push(mw);
                    }
                }
            }
            while let Some(mv) = work_mask.pop() {
                for &(b, idx_opt) in &self.uses[mv.0 as usize] {
                    if !scope.contains(&b) {
                        continue;
                    }
                    let Some(i) = idx_opt else { continue };
                    let inst = &self.p.blocks[b].insts[i];
                    match inst.name() {
                        "s_or_b32" | "s_or_b64" => {
                            if let Some(&(_, w)) = inst.writes.first()
                                && let Some(&mb) = self.st.masks.get(&w)
                                && true_masks.insert(w)
                            {
                                if mb != Bool::TRUE && !out.contains(&(mb, true)) {
                                    out.push((mb, true));
                                }
                                work_mask.push(w);
                            }
                        }
                        "s_and_b32" | "s_and_b64" => {
                            // `s_and(tri_node != 0, inst_node != 0)` is true whenever a hit occurred!
                            if let Some((lhs, rhs)) = two_src_operands(inst)
                                && operand_val(inst, lhs).is_some_and(|a| true_masks.contains(&a))
                                && operand_val(inst, rhs).is_some_and(|b| true_masks.contains(&b))
                                && let Some(&(_, w)) = inst.writes.first()
                                && let Some(&mb) = self.st.masks.get(&w)
                                && true_masks.insert(w)
                            {
                                if mb != Bool::TRUE && !out.contains(&(mb, true)) {
                                    out.push((mb, true));
                                }
                                work_mask.push(w);
                            }
                        }
                        "v_cndmask_b32" => {
                            if let Fields::Valu(f) = &inst.fields
                                && f.src.len() >= 3
                                && operand_val(inst, &f.src[2]) == Some(mv)
                                && const_operand(&f.src[0]) == Some(0)
                                && self.is_definitely_nonzero_operand(inst, &f.src[1])
                                && let Some(&(_, w)) = inst.writes.first()
                                && nonzero_vals.insert(w)
                            {
                                work_nz.push(w);
                            }
                        }
                        _ => {}
                    }
                }
            }
            if work_nz.is_empty() && work_mask.is_empty() {
                break;
            }
        }
    }

    fn is_definitely_nonzero_operand(&self, inst: &Inst, op: &Operand) -> bool {
        if let Some(k) = const_operand(op) {
            return k != 0;
        }
        let Some(v) = operand_val(inst, op) else {
            return false;
        };
        let Some((_, di)) = self.def_inst(v) else {
            return false;
        };
        if di.name() == "v_cndmask_b32"
            && let Fields::Valu(f) = &di.fields
            && f.src.len() >= 2
        {
            return const_operand(&f.src[0]).is_some_and(|k| k != 0)
                && const_operand(&f.src[1]).is_some_and(|k| k != 0);
        }
        false
    }

    /// Returns `true` if `incoming_v` (defined in `def_b`) can actually reach a real operand
    /// read of `phi_val` inside `scope` (checking lane disjointness via `st.bools.meet`,
    /// tracking `phi_masks`, negated write guards, and waterfall-loop kills).
    fn phi_incoming_reaches_use_in_scope(
        &self,
        incoming_v: Value,
        phi_val: Value,
        extra_facts: &[(Bool, bool)],
        scope: &HashSet<usize>,
        skipped_tail: Option<(usize, &HashSet<usize>)>,
    ) -> bool {
        let def_reach = self
            .def_block(incoming_v)
            .map(|db| self.st.reach[db])
            .unwrap_or(Bool::TRUE);
        let mut init_facts: Vec<(Bool, bool)> = extra_facts.to_vec();
        if def_reach != Bool::TRUE && !init_facts.contains(&(def_reach, true)) {
            init_facts.push((def_reach, true));
        }
        if let Some(Def::Phi(pb, pi)) = self.defs.get(phi_val.0 as usize).copied().flatten() {
            let phi = &self.p.blocks[pb].phis[pi];
            let mut any_reaches = false;
            if let Some(margs) = self.st.phi_masks.get(&phi_val) {
                for (&arg, &mb) in phi.args.iter().zip(margs) {
                    if arg != incoming_v {
                        continue;
                    }
                    let mut f = init_facts.clone();
                    if mb != Bool::TRUE && !f.contains(&(mb, true)) {
                        f.push((mb, true));
                    }
                    if self.bools_meet(&f)
                        && self.value_reaches_op_use_under(phi_val, f, scope, skipped_tail)
                    {
                        any_reaches = true;
                        break;
                    }
                }
            } else {
                for (&pred, &arg) in self.p.blocks[pb].preds.iter().zip(&phi.args) {
                    if arg != incoming_v {
                        continue;
                    }
                    let f = self.edge_facts(pred, pb, &init_facts);
                    if self.bools_meet(&f)
                        && self.value_reaches_op_use_under(phi_val, f, scope, skipped_tail)
                    {
                        any_reaches = true;
                        break;
                    }
                }
            }
            return any_reaches;
        }
        self.value_reaches_op_use_under(phi_val, init_facts, scope, skipped_tail)
    }

    fn value_reaches_op_use_under(
        &self,
        root: Value,
        init_facts: Vec<(Bool, bool)>,
        scope: &HashSet<usize>,
        skipped_tail: Option<(usize, &HashSet<usize>)>,
    ) -> bool {
        if !self.bools_meet(&init_facts) {
            return false;
        }
        let mut seen: HashSet<(Value, Vec<(Bool, bool)>)> = HashSet::new();
        let mut work: Vec<(Value, Vec<(Bool, bool)>)> = vec![(root, init_facts)];
        let mut steps = 0usize;
        while let Some((v, facts)) = work.pop() {
            steps += 1;
            if steps > 256 {
                return true; // Conservative fail-safe on huge graphs.
            }
            if !seen.insert((v, facts.clone())) {
                continue;
            }
            for &(b, idx_opt) in &self.uses[v.0 as usize] {
                if !scope.contains(&b) {
                    continue;
                }
                let Some(i) = idx_opt else {
                    for phi in &self.p.blocks[b].phis {
                        if !phi.args.contains(&v) {
                            continue;
                        }
                        if let Some(margs) = self.st.phi_masks.get(&phi.value) {
                            for (&arg, &mb) in phi.args.iter().zip(margs) {
                                if arg != v {
                                    continue;
                                }
                                let mut nf = facts.clone();
                                if mb != Bool::TRUE && !nf.contains(&(mb, true)) {
                                    nf.push((mb, true));
                                }
                                if self.bools_meet(&nf) {
                                    work.push((phi.value, nf));
                                }
                            }
                        } else {
                            for (&pred, &arg) in self.p.blocks[b].preds.iter().zip(&phi.args) {
                                if arg != v {
                                    continue;
                                }
                                let nf = self.edge_facts(pred, b, &facts);
                                if self.bools_meet(&nf) {
                                    work.push((phi.value, nf));
                                }
                            }
                        }
                    }
                    continue;
                };
                if let Some((tb, sk)) = skipped_tail
                    && b == tb
                    && sk.contains(&i)
                {
                    continue;
                }
                let inst = &self.p.blocks[b].insts[i];
                let ops = operand_reads(self.p, inst);
                if inst
                    .reads
                    .iter()
                    .any(|&(r, rv)| rv == v && ops.contains(&r))
                {
                    let mut check = facts.clone();
                    check.push((self.st.reach[b], true));
                    if let Some(g) = self.st.guards[b][i] {
                        check.push((g, true));
                    } else if inst.name().starts_with("v_cmp_") {
                        // `v_cmp_*` has no `st.guards[b][i]` in `structure.rs`, even when it sits
                        // inside an `s_and_saveexec` / `v_cmpx` sub-scope of block `b`. Find any
                        // guarded VALU instruction in the exact same EXEC sub-scope of `b` to
                        // recover `exec_at_inst`!
                        if let Some(eg) = self.same_exec_scope_guard(b, i) {
                            check.push((eg, true));
                        }
                    }
                    if self.bools_meet(&check) {
                        return true;
                    }
                    continue;
                }
                if let Some(g) = self.st.guards[b][i] {
                    let kill_cond = if self.is_waterfall_kill_block(b, v) {
                        self.st.reach[b]
                    } else {
                        g
                    };
                    let mut nf = facts.clone();
                    if !nf.contains(&(kill_cond, false)) {
                        nf.push((kill_cond, false));
                    }
                    if self.bools_meet(&nf) {
                        for &(r, rv) in &inst.reads {
                            if rv == v
                                && let Some(w) = inst.write(r)
                            {
                                work.push((w, nf.clone()));
                            }
                        }
                    }
                }
            }
        }
        false
    }

    /// Returns the guard `Bool` of the EXEC sub-scope containing `(b, i)`, found by scanning
    /// neighbor instructions in `b` without crossing any instruction that writes `EXEC`.
    fn same_exec_scope_guard(&self, b: usize, i: usize) -> Option<Bool> {
        let insts = &self.p.blocks[b].insts;
        let writes_exec = |inst: &Inst| {
            inst.writes
                .iter()
                .any(|&(r, _)| matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1))
        };
        for j in (0..i).rev() {
            if writes_exec(&insts[j]) {
                break;
            }
            if let Some(g) = self.st.guards[b][j] {
                return Some(g);
            }
        }
        for j in (i + 1)..insts.len() {
            if writes_exec(&insts[j]) {
                break;
            }
            if let Some(g) = self.st.guards[b][j] {
                return Some(g);
            }
        }
        None
    }

    fn reaches_global_or_smem_load(&self, root: Value, scope: &HashSet<usize>) -> bool {
        let mut seen = HashSet::new();
        let mut work = vec![(root, 0u32)];
        while let Some((v, depth)) = work.pop() {
            if depth > 16 || !seen.insert(v) {
                continue;
            }
            for &(b, idx_opt) in &self.uses[v.0 as usize] {
                if !scope.contains(&b) {
                    continue;
                }
                let Some(i) = idx_opt else {
                    for phi in &self.p.blocks[b].phis {
                        if phi.args.contains(&v) {
                            work.push((phi.value, depth + 1));
                        }
                    }
                    continue;
                };
                let inst = &self.p.blocks[b].insts[i];
                let ops = operand_reads(self.p, inst);
                if !inst
                    .reads
                    .iter()
                    .any(|&(r, rv)| rv == v && ops.contains(&r))
                {
                    if self.st.guards[b][i].is_some() {
                        for &(r, rv) in &inst.reads {
                            if rv == v
                                && let Some(w) = inst.write(r)
                            {
                                work.push((w, depth + 1));
                            }
                        }
                    }
                    continue;
                }
                let n = inst.name();
                if n.starts_with("global_load_") || n.starts_with("s_load_") {
                    return true;
                }
                if matches!(
                    n,
                    "v_mov_b32"
                        | "s_mov_b32"
                        | "v_or_b32"
                        | "s_or_b32"
                        | "v_add_co_u32"
                        | "v_add_co_ci_u32"
                        | "v_add_nc_u32"
                        | "s_add_u32"
                        | "s_addc_u32"
                ) && let Some(&(_, w)) = inst.writes.first()
                {
                    work.push((w, depth + 1));
                }
            }
        }
        false
    }

    /// Verifies that every user of an `inst_addr + 48` (`InstanceID`) or `+ 52` (`InstanceContribution`)
    /// load reads ONLY bits `23:0` (never the upper byte `InstanceMask` / `InstanceFlags`).
    fn uses_only_low_24_bits(&self, root: Value, scope: &HashSet<usize>) -> bool {
        let def_reach = self
            .def_block(root)
            .map(|db| self.st.reach[db])
            .unwrap_or(Bool::TRUE);
        let init_facts = if def_reach == Bool::TRUE {
            Vec::new()
        } else {
            vec![(def_reach, true)]
        };
        let mut seen: HashSet<(Value, Vec<(Bool, bool)>)> = HashSet::new();
        let mut work: Vec<(Value, Vec<(Bool, bool)>)> = vec![(root, init_facts)];
        let mut steps = 0usize;
        while let Some((v, facts)) = work.pop() {
            steps += 1;
            if steps > 256 {
                return false;
            }
            if !seen.insert((v, facts.clone())) {
                continue;
            }
            for &(b, idx_opt) in &self.uses[v.0 as usize] {
                if !scope.contains(&b) {
                    continue;
                }
                let Some(i) = idx_opt else {
                    for phi in &self.p.blocks[b].phis {
                        if !phi.args.contains(&v) {
                            continue;
                        }
                        for (&pred, &arg) in self.p.blocks[b].preds.iter().zip(&phi.args) {
                            if arg != v {
                                continue;
                            }
                            let nf = self.edge_facts(pred, b, &facts);
                            if self.bools_meet(&nf) {
                                work.push((phi.value, nf));
                            }
                        }
                    }
                    continue;
                };
                let inst = &self.p.blocks[b].insts[i];
                let ops = operand_reads(self.p, inst);
                if !inst
                    .reads
                    .iter()
                    .any(|&(r, rv)| rv == v && ops.contains(&r))
                {
                    if let Some(g) = self.st.guards[b][i] {
                        let kill_cond = if self.is_waterfall_kill_block(b, v) {
                            self.st.reach[b]
                        } else {
                            g
                        };
                        let mut nf = facts.clone();
                        if !nf.contains(&(kill_cond, false)) {
                            nf.push((kill_cond, false));
                        }
                        if self.bools_meet(&nf) {
                            for &(r, rv) in &inst.reads {
                                if rv == v
                                    && let Some(w) = inst.write(r)
                                {
                                    work.push((w, nf.clone()));
                                }
                            }
                        }
                    }
                    continue;
                }
                let mut check = facts.clone();
                check.push((self.st.reach[b], true));
                if let Some(g) = self.st.guards[b][i] {
                    check.push((g, true));
                } else if inst.name().starts_with("v_cmp_")
                    && let Some(eg) = self.same_exec_scope_guard(b, i)
                {
                    check.push((eg, true));
                }
                if !self.bools_meet(&check) {
                    continue;
                }
                match inst.name() {
                    "v_mov_b32"
                    | "s_mov_b32"
                    | "v_readfirstlane_b32"
                    | "v_add_nc_u32"
                    | "v_add_co_u32"
                    | "s_add_u32"
                    | "s_add_i32"
                    | "v_sub_nc_u32"
                    | "v_or_b32"
                    | "s_or_b32"
                    | "v_xor_b32"
                    | "s_xor_b32" => {
                        // Modular add/sub/bitwise ops depend only on bits <= k for output bits <= k,
                        // so check that all downstream uses mask to <= 24 bits!
                        if let Some(&(_, w)) = inst.writes.first() {
                            work.push((w, facts.clone()));
                        }
                    }
                    "v_and_b32" | "s_and_b32" => {
                        let k = other_const_arg(inst, v).or_else(|| {
                            other_val_arg(inst, v).and_then(|ov| self.eval_const(ov, 0))
                        });
                        let Some(k) = k else {
                            return false;
                        };
                        if k > 0x00FF_FFFF {
                            return false;
                        }
                    }
                    // A field of the id taken by shift and mask (`(id >> 23) & 1`): every read
                    // of the shifted word masks it to bits that were below bit 24.
                    "v_lshrrev_b32" | "s_lshr_b32" => {
                        let Some(k) = other_const_arg(inst, v).filter(|k| *k < 24) else {
                            return false;
                        };
                        let Some(&(_, w)) = inst.writes.first() else {
                            return false;
                        };
                        let masked = self.uses[w.0 as usize].iter().all(|&(ub, ui)| {
                            let Some(ui) = ui else { return false };
                            let u = &self.p.blocks[ub].insts[ui];
                            let reads = operand_reads(self.p, u);
                            if !u.reads.iter().any(|&(r, rv)| rv == w && reads.contains(&r)) {
                                // (Overwritten; what a predicated write leaves is not followed.)
                                return self.st.guards[ub][ui].is_none();
                            }
                            matches!(u.name(), "v_and_b32" | "s_and_b32")
                                && other_const_arg(u, w).is_some_and(|m| m >> (24 - k) == 0)
                        });
                        if !masked {
                            return false;
                        }
                    }
                    "v_bfe_u32" | "v_bfe_i32" => {
                        let Fields::Valu(f) = &inst.fields else {
                            return false;
                        };
                        if f.src.len() < 3 || operand_val(inst, &f.src[0]) != Some(v) {
                            return false;
                        }
                        let (Some(sh), Some(w)) =
                            (const_operand(&f.src[1]), const_operand(&f.src[2]))
                        else {
                            return false;
                        };
                        if sh + w > 24 {
                            return false;
                        }
                    }
                    _ => return false,
                }
            }
        }
        true
    }

    /// Verifies that every user of a `tri_addr + 48` (`(GeometryIndex << 8) | flags`) load
    /// only reads bits `31:8` (via `>> 8` or `v_bfe_u32(_, v, 8, ...)`).
    fn uses_only_shr_8(&self, root: Value, scope: &HashSet<usize>) -> bool {
        let def_reach = self
            .def_block(root)
            .map(|db| self.st.reach[db])
            .unwrap_or(Bool::TRUE);
        let init_facts = if def_reach == Bool::TRUE {
            Vec::new()
        } else {
            vec![(def_reach, true)]
        };
        let mut seen: HashSet<(Value, Vec<(Bool, bool)>)> = HashSet::new();
        let mut work: Vec<(Value, Vec<(Bool, bool)>)> = vec![(root, init_facts)];
        let mut steps = 0usize;
        while let Some((v, facts)) = work.pop() {
            steps += 1;
            if steps > 256 {
                return false;
            }
            if !seen.insert((v, facts.clone())) {
                continue;
            }
            for &(b, idx_opt) in &self.uses[v.0 as usize] {
                if !scope.contains(&b) {
                    continue;
                }
                let Some(i) = idx_opt else {
                    for phi in &self.p.blocks[b].phis {
                        if !phi.args.contains(&v) {
                            continue;
                        }
                        for (&pred, &arg) in self.p.blocks[b].preds.iter().zip(&phi.args) {
                            if arg != v {
                                continue;
                            }
                            let nf = self.edge_facts(pred, b, &facts);
                            if self.bools_meet(&nf) {
                                work.push((phi.value, nf));
                            }
                        }
                    }
                    continue;
                };
                let inst = &self.p.blocks[b].insts[i];
                let ops = operand_reads(self.p, inst);
                if !inst
                    .reads
                    .iter()
                    .any(|&(r, rv)| rv == v && ops.contains(&r))
                {
                    if let Some(g) = self.st.guards[b][i] {
                        let kill_cond = if self.is_waterfall_kill_block(b, v) {
                            self.st.reach[b]
                        } else {
                            g
                        };
                        let mut nf = facts.clone();
                        if !nf.contains(&(kill_cond, false)) {
                            nf.push((kill_cond, false));
                        }
                        if self.bools_meet(&nf) {
                            for &(r, rv) in &inst.reads {
                                if rv == v
                                    && let Some(w) = inst.write(r)
                                {
                                    work.push((w, nf.clone()));
                                }
                            }
                        }
                    }
                    continue;
                }
                let mut check = facts.clone();
                check.push((self.st.reach[b], true));
                if let Some(g) = self.st.guards[b][i] {
                    check.push((g, true));
                } else if inst.name().starts_with("v_cmp_")
                    && let Some(eg) = self.same_exec_scope_guard(b, i)
                {
                    check.push((eg, true));
                }
                if !self.bools_meet(&check) {
                    continue;
                }
                match inst.name() {
                    "v_mov_b32" | "s_mov_b32" | "v_readfirstlane_b32" => {
                        if let Some(&(_, w)) = inst.writes.first() {
                            work.push((w, facts.clone()));
                        }
                    }
                    "v_lshrrev_b32" | "s_lshr_b32" => {
                        let Some(sh) = other_const_arg(inst, v) else {
                            return false;
                        };
                        if sh < 8 {
                            return false;
                        }
                    }
                    "v_bfe_u32" | "v_bfe_i32" => {
                        let Fields::Valu(f) = &inst.fields else {
                            return false;
                        };
                        if f.src.len() < 3 || operand_val(inst, &f.src[0]) != Some(v) {
                            return false;
                        }
                        let Some(sh) = const_operand(&f.src[1]) else {
                            return false;
                        };
                        if sh < 8 {
                            return false;
                        }
                    }
                    _ => return false,
                }
            }
        }
        true
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BvhTag {
    InstNode,
    InstNodeShr3,
    InstByteOff(u32),
    InstAddrLo(u32),
    AddrHi,
    AddrCarry,
    BlasBaseShr8,
    BlasBaseLo,
    TriNode,
    TriNodeShr3,
    TriByteOff(u32),
    TriSlot,
    TriSlotShl2,
    TriSlotCmp,
    TriPrimOff,
    TriByteOffPrim,
    TriAddrLo(u32),
    TriAddrPrimLo,
    StatusBits,
    /// (`normal.rs`) Scratch of the slot and its rotation byte: may only build vertex addresses.
    Junk,
    /// (`normal.rs`) `tri_addr + 12 * vertex`, low word.
    VertexAddrLo,
    /// (`normal.rs`) `(blas_base << 8) | 60`, low word.
    BlasHeaderLo,
}

struct MetaAnalysisResult {
    loads: Vec<(Site, RayMetaKind)>,
}

enum HitMode {
    Opaque,
    FrontBackTrack {
        init_min_front_t: RayInput,
        min_front_t_reg: Reg,
    },
    AnyHit(AnyHitInfo),
}

struct TriangleHitInfo {
    hit_block: usize,
    opacity_block: Option<usize>,
    accept_first_hit: bool,
    t_min: Option<RayInput>,
    committed_t_reg: Reg,
    committed_tri_reg: Option<Reg>,
    committed_inst_reg: Option<Reg>,
    committed_bary_u_reg: Option<Reg>,
    committed_bary_v_reg: Option<Reg>,
    committed_front_face_reg: Option<Reg>,
    mode: HitMode,
}

// ---------------------------------------------------------------------------
// DXIL RayQuery emission pass
// ---------------------------------------------------------------------------

/// Emits a single replaced BVH metadata load (`global_load_*` / `s_load_*`) as SM 6.6
/// `dx.op.rayQuery_State*` dwords in `block`. Returns one `V` (`i32`) per written dword.
pub(crate) fn emit_ray_meta_load(
    s: &mut Shader,
    block: usize,
    rq: RayQuery,
    candidate: bool,
    kind: RayMetaKind,
    num_dwords: usize,
) -> Vec<V> {
    let i32t = s.t.i32;
    match kind {
        RayMetaKind::BlasBaseZero | RayMetaKind::TriRotationZero | RayMetaKind::BlasHeaderZero => {
            vec![s.m.i32(0); num_dwords]
        }
        // (made by `normal::emit_vertices`, which needs the top level's heap slot)
        RayMetaKind::HitVertex { .. } => unreachable!("a hit vertex without its lookup"),
        RayMetaKind::InstanceId => {
            let op = if candidate {
                rq_op::CANDIDATE_INSTANCE_ID
            } else {
                rq_op::COMMITTED_INSTANCE_ID
            };
            vec![rq.integer(s, block, op)]
        }
        RayMetaKind::InstanceContribution => {
            let op = if candidate {
                rq_op::CANDIDATE_INSTANCE_CONTRIBUTION
            } else {
                rq_op::COMMITTED_INSTANCE_CONTRIBUTION
            };
            vec![rq.integer(s, block, op)]
        }
        RayMetaKind::InstanceIndex => {
            let op = if candidate {
                rq_op::CANDIDATE_INSTANCE_INDEX
            } else {
                rq_op::COMMITTED_INSTANCE_INDEX
            };
            vec![rq.integer(s, block, op)]
        }
        RayMetaKind::GeometryIndexShl8 => {
            let op = if candidate {
                rq_op::CANDIDATE_GEOMETRY_INDEX
            } else {
                rq_op::COMMITTED_GEOMETRY_INDEX
            };
            let g = rq.integer(s, block, op);
            let c8 = s.m.i32(8);
            vec![s.m.bin(block, Bin::Shl, g, c8)]
        }
        RayMetaKind::PrimitiveIndex => {
            let op = if candidate {
                rq_op::CANDIDATE_PRIMITIVE_INDEX
            } else {
                rq_op::COMMITTED_PRIMITIVE_INDEX
            };
            vec![rq.integer(s, block, op)]
        }
        RayMetaKind::ObjectToWorld(base_off) => {
            let op = if candidate {
                rq_op::CANDIDATE_OBJECT_TO_WORLD_3X4
            } else {
                rq_op::COMMITTED_OBJECT_TO_WORLD_3X4
            };
            (0..num_dwords)
                .map(|k| {
                    let off = base_off + (k as u32) * 4;
                    let row = off / 16;
                    let col = ((off % 16) / 4) as u8;
                    let m = rq.matrix(s, block, op, row, col);
                    s.m.cast(block, Cast::Bitcast, m, i32t)
                })
                .collect()
        }
    }
}

/// Emits SM 6.6 `RayQuery` DXIL instructions starting at `entry_dxil` and branching
/// to `exit_dxil`. For [`RayLoopKind::AnyHit`], returns [`PendingAnyHit`] so `Lower`
/// can complete the `Proceed()` back-edge when lowering reaches [`AnyHitInfo::tail_block`].
pub(crate) fn emit_ray_loop(
    s: &mut Shader,
    entry_dxil: usize,
    exit_dxil: usize,
    rl: &RayLoop,
    inputs: &ResolvedRayInputs,
) -> RayLoopEmission {
    let i32t = s.t.i32;
    let f32t = s.t.f32;
    if let Some(active) = inputs.active_ray {
        let trace_blk = s.m.new_block();
        let merge_blk = s.m.new_block();
        s.m.terminate(entry_dxil, Term::CondBr(active, trace_blk, merge_blk));

        let (after_blk, traced, cand_outs, pending_anyhit) =
            emit_trace_body(s, trace_blk, rl, inputs, i32t, f32t);
        s.m.terminate(after_blk, Term::Br(merge_blk));

        let mut merged = Vec::with_capacity(rl.outputs.len() + cand_outs.len());
        for (binding, &(val_id, traced_v)) in rl.outputs.iter().zip(&traced) {
            if let Some(&saved) = inputs.inactive.get(&val_id) {
                let phi = s.m.phi(merge_blk, i32t);
                s.m.set_phi(phi, vec![(traced_v, after_blk), (saved, entry_dxil)]);
                merged.push((val_id, phi));
                continue;
            }
            let out_v = match binding.output {
                RayOutput::Zero | RayOutput::CompletedWatchdog => s.m.i32(0),
                RayOutput::CopyOf(pre) => inputs
                    .fallbacks
                    .get(&pre)
                    .copied()
                    .unwrap_or_else(|| s.m.i32(0)),
                RayOutput::FrontBackMinFrontT => {
                    let inactive_v = inputs.init_min_front_t.unwrap_or(inputs.t_max);
                    let phi = s.m.phi(merge_blk, i32t);
                    s.m.set_phi(phi, vec![(traced_v, after_blk), (inactive_v, entry_dxil)]);
                    phi
                }
                RayOutput::AnyHitState(k) => {
                    let inactive_v = inputs
                        .anyhit_inits
                        .get(k)
                        .copied()
                        .unwrap_or_else(|| s.m.i32(0));
                    let phi = s.m.phi(merge_blk, i32t);
                    s.m.set_phi(phi, vec![(traced_v, after_blk), (inactive_v, entry_dxil)]);
                    phi
                }
                _ => {
                    let inactive_v = binding
                        .fallback
                        .and_then(|fb| inputs.fallbacks.get(&fb).copied())
                        .unwrap_or_else(|| s.m.i32(0));
                    let phi = s.m.phi(merge_blk, i32t);
                    s.m.set_phi(phi, vec![(traced_v, after_blk), (inactive_v, entry_dxil)]);
                    phi
                }
            };
            merged.push((val_id, out_v));
        }
        merged.extend(cand_outs);

        s.m.terminate(merge_blk, Term::Br(exit_dxil));
        RayLoopEmission {
            tail: merge_blk,
            outs: merged,
            pending_anyhit,
        }
    } else {
        let (after_blk, mut outs, cand_outs, pending_anyhit) =
            emit_trace_body(s, entry_dxil, rl, inputs, i32t, f32t);
        outs.extend(cand_outs);
        s.m.terminate(after_blk, Term::Br(exit_dxil));
        RayLoopEmission {
            tail: after_blk,
            outs,
            pending_anyhit,
        }
    }
}

/// The single candidate loop of a `FrontBackTrack` traversal on `rq` (traced already,
/// `entry` branching to `proceed_blk`): every candidate goes back to the shader, a front
/// face's distance is kept if it is the least so far (from `init_f`), a back face is
/// committed. Exits to `after_blk` from `proceed_blk`; gives the least front distance
/// (a phi in `proceed_blk`).
fn emit_front_back_candidates(
    s: &mut Shader,
    rq: RayQuery,
    entry: usize,
    proceed_blk: usize,
    after_blk: usize,
    init_f: V,
    skip_proc: bool,
) -> V {
    let f32t = s.t.f32;
    let min_phi = s.m.phi(proceed_blk, f32t);
    let tri_blk = s.m.new_block();
    let front_blk = s.m.new_block();
    let back_blk = s.m.new_block();
    let latch_blk = s.m.new_block();

    let more = rq.proceed(s, proceed_blk);
    let cand_blk = if skip_proc {
        s.m.terminate(proceed_blk, Term::CondBr(more, tri_blk, after_blk));
        None
    } else {
        let cb = s.m.new_block();
        s.m.terminate(proceed_blk, Term::CondBr(more, cb, after_blk));
        let ctype = rq.integer(s, cb, rq_op::CANDIDATE_TYPE);
        let zero = s.m.i32(0);
        let is_tri = s.m.cmp(cb, pred::EQ, ctype, zero);
        s.m.terminate(cb, Term::CondBr(is_tri, tri_blk, latch_blk));
        Some(cb)
    };

    let is_ff = rq.scalar_bit(s, tri_blk, rq_op::CANDIDATE_TRIANGLE_FRONT_FACE);
    s.m.terminate(tri_blk, Term::CondBr(is_ff, front_blk, back_blk));

    let cand_t = rq.scalar_float(s, front_blk, rq_op::CANDIDATE_TRIANGLE_RAY_T);
    let lt = s.m.cmp(front_blk, pred::OLT, cand_t, min_phi);
    let new_min = s.m.select(front_blk, lt, cand_t, min_phi);
    s.m.terminate(front_blk, Term::Br(latch_blk));

    rq.commit_triangle(s, back_blk);
    s.m.terminate(back_blk, Term::Br(latch_blk));

    let min_latch = s.m.phi(latch_blk, f32t);
    let mut latch_in = vec![(new_min, front_blk), (min_phi, back_blk)];
    if let Some(cb) = cand_blk {
        latch_in.push((min_phi, cb));
    }
    s.m.set_phi(min_latch, latch_in);
    s.m.terminate(latch_blk, Term::Br(proceed_blk));
    s.m.set_phi(min_phi, vec![(init_f, entry), (min_latch, latch_blk)]);
    min_phi
}

/// After an opaque trace of one face on `q` (done in `block`): whether it committed a
/// triangle of the other face (`want_back`: a front face), and the committed distance
/// (`miss_t` without a hit). Gives the block both are defined in.
fn committed_face_and_t(s: &mut Shader, q: RayQuery, block: usize, want_back: bool, miss_t: V) -> (usize, V, V) {
    let status = q.status(s, block);
    let one = s.m.i32(1);
    let hit = s.m.cmp(block, pred::EQ, status, one);
    let read = s.m.new_block();
    let join = s.m.new_block();
    s.m.terminate(block, Term::CondBr(hit, read, join));
    let front = q.scalar_bit(s, read, rq_op::COMMITTED_TRIANGLE_FRONT_FACE);
    let wrong_read = if want_back {
        front
    } else {
        let yes = s.m.bool(true);
        s.m.bin(read, Bin::Xor, front, yes)
    };
    let t = q.scalar_float(s, read, rq_op::COMMITTED_RAY_T);
    s.m.terminate(read, Term::Br(join));
    let no = s.m.bool(false);
    let wrong = s.m.phi(join, s.t.i1);
    s.m.set_phi(wrong, vec![(wrong_read, read), (no, block)]);
    let dist = s.m.phi(join, s.t.f32);
    s.m.set_phi(dist, vec![(t, read), (miss_t, block)]);
    (join, wrong, dist)
}

/// Candidate T is invariant within one Proceed iteration. The bridge runs
/// once per triangle and dominates every preserved AnyHit branch. Keep other
/// state reads lazy in their own block.
#[derive(Default)]
pub(super) struct CandidateCache(HashMap<(usize, RayQuery, CandidateInput), V>);

impl CandidateCache {
    pub(super) fn read(
        &mut self,
        s: &mut Shader,
        block: usize,
        bridge: usize,
        rq: RayQuery,
        ci: CandidateInput,
    ) -> V {
        let at = if ci == CandidateInput::RayT {
            bridge
        } else {
            block
        };
        *self
            .0
            .entry((at, rq, ci))
            .or_insert_with(|| emit_cand_input(s, at, rq, ci))
    }
}

/// Materializes a lazy candidate triangle query (`RayT`, `Bary`, `FrontFace`) in `block`.
pub(crate) fn emit_cand_input(s: &mut Shader, block: usize, rq: RayQuery, ci: CandidateInput) -> V {
    let i32t = s.t.i32;
    match ci {
        CandidateInput::RayT => {
            let tf = rq.scalar_float(s, block, rq_op::CANDIDATE_TRIANGLE_RAY_T);
            s.m.cast(block, Cast::Bitcast, tf, i32t)
        }
        CandidateInput::Bary(comp) => {
            let bf = rq.vector(s, block, rq_op::CANDIDATE_TRIANGLE_BARYCENTRICS, comp);
            s.m.cast(block, Cast::Bitcast, bf, i32t)
        }
        CandidateInput::FrontFace => {
            let ff = rq.scalar_bit(s, block, rq_op::CANDIDATE_TRIANGLE_FRONT_FACE);
            let front = s.m.i32(0xFE);
            let back = s.m.i32(0xFF);
            s.m.select(block, ff, front, back)
        }
        _ => unreachable!("only lazy candidate queries use emit_cand_input"),
    }
}

fn emit_committed_hit_output(
    s: &mut Shader,
    block: usize,
    rq: RayQuery,
    output: RayOutput,
    i32t: super::bitcode::Ty,
) -> V {
    match output {
        RayOutput::CommittedStatusTriNode => s.m.i32(1),
        RayOutput::CommittedRayT => {
            let t_f = rq.scalar_float(s, block, rq_op::COMMITTED_RAY_T);
            s.m.cast(block, Cast::Bitcast, t_f, i32t)
        }
        RayOutput::CommittedBary(comp) => {
            let b_f = rq.vector(s, block, rq_op::COMMITTED_TRIANGLE_BARYCENTRICS, comp);
            s.m.cast(block, Cast::Bitcast, b_f, i32t)
        }
        RayOutput::CommittedFrontFace => {
            let ff = rq.scalar_bit(s, block, rq_op::COMMITTED_TRIANGLE_FRONT_FACE);
            let front = s.m.i32(0xFE);
            let back = s.m.i32(0xFF);
            s.m.select(block, ff, front, back)
        }
        RayOutput::CommittedInstanceIndex => rq.integer(s, block, rq_op::COMMITTED_INSTANCE_INDEX),
        RayOutput::CommittedInstanceId => rq.integer(s, block, rq_op::COMMITTED_INSTANCE_ID),
        RayOutput::CommittedInstanceContribution => {
            rq.integer(s, block, rq_op::COMMITTED_INSTANCE_CONTRIBUTION)
        }
        RayOutput::CommittedGeometryIndex => rq.integer(s, block, rq_op::COMMITTED_GEOMETRY_INDEX),
        RayOutput::CommittedPrimitiveIndex => {
            rq.integer(s, block, rq_op::COMMITTED_PRIMITIVE_INDEX)
        }
        RayOutput::CommittedObjectToWorld(row, col) => {
            let m = rq.matrix(s, block, rq_op::COMMITTED_OBJECT_TO_WORLD_3X4, row, col);
            s.m.cast(block, Cast::Bitcast, m, i32t)
        }
        RayOutput::CommittedWorldToObject(row, col) => {
            let m = rq.matrix(s, block, rq_op::COMMITTED_WORLD_TO_OBJECT_3X4, row, col);
            s.m.cast(block, Cast::Bitcast, m, i32t)
        }
        _ => unreachable!("non-committed output in emit_committed_hit_output"),
    }
}

fn committed_t_or(s: &mut Shader, block: usize, rq: RayQuery, fallback: V) -> (usize, V, V) {
    let status = rq.status(s, block);
    let one = s.m.i32(1);
    let hit = s.m.cmp(block, pred::EQ, status, one);
    let read = s.m.new_block();
    let done = s.m.new_block();
    s.m.terminate(block, Term::CondBr(hit, read, done));
    let t = rq.scalar_float(s, read, rq_op::COMMITTED_RAY_T);
    s.m.terminate(read, Term::Br(done));
    let result = s.m.phi(done, s.t.f32);
    s.m.set_phi(result, vec![(t, read), (fallback, block)]);
    (done, hit, result)
}

fn emit_trace_body(
    s: &mut Shader,
    start_blk: usize,
    rl: &RayLoop,
    inputs: &ResolvedRayInputs,
    i32t: super::bitcode::Ty,
    f32t: super::bitcode::Ty,
) -> (
    usize,
    Vec<(Value, V)>,
    Vec<(Value, V)>,
    Option<PendingAnyHit>,
) {
    let mask = match rl.instance_mask {
        RayInput::Const(m) => s.m.i32(m & 0xFF),
        RayInput::Val(_) => {
            let v = inputs.instance_mask.unwrap_or_else(|| s.m.i32(0xFF));
            let ff = s.m.i32(0xFF);
            s.m.bin(start_blk, Bin::And, v, ff)
        }
        RayInput::ShiftedMask(_) => {
            let v = inputs.instance_mask.unwrap_or_else(|| s.m.i32(0xFF00_0000));
            let c24 = s.m.i32(24);
            s.m.bin(start_blk, Bin::LShr, v, c24)
        }
    };

    let origin = [
        s.m.cast(start_blk, Cast::Bitcast, inputs.origin[0], f32t),
        s.m.cast(start_blk, Cast::Bitcast, inputs.origin[1], f32t),
        s.m.cast(start_blk, Cast::Bitcast, inputs.origin[2], f32t),
    ];
    let dir = [
        s.m.cast(start_blk, Cast::Bitcast, inputs.dir[0], f32t),
        s.m.cast(start_blk, Cast::Bitcast, inputs.dir[1], f32t),
        s.m.cast(start_blk, Cast::Bitcast, inputs.dir[2], f32t),
    ];
    // DXR asks `0 <= TMin`: a negative (or NaN) start the console would take is clamped to 0.
    let t_min = match inputs.t_min {
        Some(v) => {
            let t = s.m.cast(start_blk, Cast::Bitcast, v, f32t);
            let zero = s.m.f32(0.0f32.to_bits());
            let ok = s.m.cmp(start_blk, pred::OGE, t, zero);
            s.m.select(start_blk, ok, t, zero)
        }
        None => s.m.f32(0.0f32.to_bits()),
    };
    let t_max = s.m.cast(start_blk, Cast::Bitcast, inputs.t_max, f32t);

    let rq = inputs.rq;
    let skip_proc = (inputs.group_const_flags & ray_flag::SKIP_PROCEDURAL_PRIMITIVES) != 0
        || matches!(rl.ray_flags, RayInput::Const(f) if (f & ray_flag::SKIP_PROCEDURAL_PRIMITIVES) != 0);

    let fbt_two_pass = is_front_back_two_pass_shape(rl)
        && (inputs.group_const_flags & ray_flag::FORCE_NON_OPAQUE) == 0
        && (inputs.group_const_flags & ray_flag::FORCE_OPAQUE) != 0;
    // Checked two-pass FrontBackTrack ([`front_back_checked`]): the force flags are
    // dynamic, the front faces are traced on `rq_opaque`.
    let fbt_checked = is_front_back_two_pass_eligible(rl)
        && front_back_checked()
        && inputs.rq_opaque.is_some()
        && (inputs.group_const_flags & (ray_flag::FORCE_NON_OPAQUE | ray_flag::FORCE_OPAQUE)) == 0;

    // Two-pass tMax pre-shrink (AnyHit) or zero-exit two-pass pure-opaque FrontBackTrack.
    let (trace_start_blk, two_pass_q1, fbt_two_pass_min_f) =
        if let (RayLoopKind::AnyHit(_), Some(q1)) = (&rl.kind, inputs.rq_opaque) {
            let orig_f = match rl.ray_flags {
                RayInput::Const(f) => f,
                _ => unreachable!("two-pass requires constant ray flags"),
            };
            let dyn_flags_p1 =
                s.m.i32((orig_f | ray_flag::CULL_NON_OPAQUE) & !inputs.group_opaque_const_flags);
            q1.trace(
                s,
                start_blk,
                inputs.tlas,
                dyn_flags_p1,
                Ray {
                    mask,
                    origin,
                    t_min,
                    direction: dir,
                    t_max,
                },
            );
            let p1_proceed_blk = s.m.new_block();
            let p2_start_blk = s.m.new_block();
            s.m.terminate(start_blk, Term::Br(p1_proceed_blk));

            let p1_more = q1.proceed(s, p1_proceed_blk);
            s.m.terminate(
                p1_proceed_blk,
                Term::CondBr(p1_more, p1_proceed_blk, p2_start_blk),
            );

            let (p2_start_blk, q1_hit, p1_t) = committed_t_or(s, p2_start_blk, q1, t_max);
            let t_clamp = p1_t;

            let dyn_flags_p2 =
                s.m.i32((orig_f | ray_flag::CULL_OPAQUE) & !inputs.group_const_flags);
            rq.trace(
                s,
                p2_start_blk,
                inputs.tlas,
                dyn_flags_p2,
                Ray {
                    mask,
                    origin,
                    t_min,
                    direction: dir,
                    t_max: t_clamp,
                },
            );
            (p2_start_blk, Some((q1, q1_hit, p1_t)), None)
        } else if fbt_two_pass {
            let orig_f = match rl.ray_flags {
                RayInput::Const(f) => f,
                _ => unreachable!("two-pass FrontBackTrack requires constant ray flags"),
            };
            let base_opaque = (orig_f & !ray_flag::FORCE_NON_OPAQUE) | ray_flag::FORCE_OPAQUE;
            let needs_min_front = rl
                .outputs
                .iter()
                .any(|b| matches!(b.output, RayOutput::FrontBackMinFrontT));

            // Pass A: pure-opaque front-face trace (`FORCE_OPAQUE | CULL_BACK_FACING_TRIANGLES`).
            // Read `COMMITTED_STATUS` and `COMMITTED_RAY_T` once before Pass B starts so no
            // `COMMITTED_RAY_T` is ever re-read across a subsequent trace (RDNA 4 quirk).
            let (b_start_blk, min_f) = if needs_min_front {
                let dyn_flags_front = s.m.i32(
                    (base_opaque | ray_flag::CULL_BACK_FACING_TRIANGLES)
                        & !inputs.group_const_flags,
                );
                rq.trace(
                    s,
                    start_blk,
                    inputs.tlas,
                    dyn_flags_front,
                    Ray {
                        mask,
                        origin,
                        t_min,
                        direction: dir,
                        t_max,
                    },
                );
                let f_proceed_blk = s.m.new_block();
                let next_blk = s.m.new_block();
                s.m.terminate(start_blk, Term::Br(f_proceed_blk));

                let f_more = rq.proceed(s, f_proceed_blk);
                s.m.terminate(f_proceed_blk, Term::CondBr(f_more, f_proceed_blk, next_blk));

                let init_i = inputs.init_min_front_t.unwrap_or(inputs.t_max);
                let init_f = s.m.cast(next_blk, Cast::Bitcast, init_i, f32t);
                let (next_blk, f_hit, f_t) = committed_t_or(s, next_blk, rq, init_f);
                let f_lt = s.m.cmp(next_blk, pred::OLT, f_t, init_f);
                let use_f = s.m.bin(next_blk, Bin::And, f_hit, f_lt);
                let min_front = s.m.select(next_blk, use_f, f_t, init_f);
                (next_blk, Some(min_front))
            } else {
                (start_blk, None)
            };

            // Pass B: pure-opaque back-face trace (`FORCE_OPAQUE | CULL_FRONT_FACING_TRIANGLES`)
            // with full `t_max` so back-faces behind front-faces still commit in `rq` (also
            // serving all post-loop `committed_meta_loads` directly from `rq`).
            let dyn_flags_back = s.m.i32(
                (base_opaque | ray_flag::CULL_FRONT_FACING_TRIANGLES) & !inputs.group_const_flags,
            );
            rq.trace(
                s,
                b_start_blk,
                inputs.tlas,
                dyn_flags_back,
                Ray {
                    mask,
                    origin,
                    t_min,
                    direction: dir,
                    t_max,
                },
            );
            (b_start_blk, None, min_f)
        } else if fbt_checked {
            // The back faces first, on `rq` (the hit the code after the loop reads).
            let RayInput::Const(orig_f) = rl.ray_flags else {
                unreachable!("two-pass FrontBackTrack requires constant ray flags")
            };
            let base_opaque = (orig_f & !ray_flag::FORCE_NON_OPAQUE) | ray_flag::FORCE_OPAQUE;
            let dyn_flags_back = s.m.i32(
                (base_opaque | ray_flag::CULL_FRONT_FACING_TRIANGLES) & !inputs.group_const_flags,
            );
            rq.trace(
                s,
                start_blk,
                inputs.tlas,
                dyn_flags_back,
                Ray {
                    mask,
                    origin,
                    t_min,
                    direction: dir,
                    t_max,
                },
            );
            (start_blk, None, None)
        } else {
            let dyn_flags = match rl.ray_flags {
                RayInput::Const(f) => s.m.i32(f & !inputs.group_const_flags),
                RayInput::Val(_) => inputs.ray_flags.unwrap_or_else(|| s.m.i32(0)),
                RayInput::ShiftedMask(_) => s.m.i32(0),
            };
            rq.trace(
                s,
                start_blk,
                inputs.tlas,
                dyn_flags,
                Ray {
                    mask,
                    origin,
                    t_min,
                    direction: dir,
                    t_max,
                },
            );
            (start_blk, None, None)
        };

    let proceed_blk = s.m.new_block();
    let after_blk = s.m.new_block();
    s.m.terminate(trace_start_blk, Term::Br(proceed_blk));

    let mut front_back_min_f: Option<V> = None;
    let mut state_phis: Vec<V> = Vec::new();
    let mut cand_outs: Vec<(Value, V)> = Vec::new();
    let mut pending_anyhit: Option<PendingAnyHit> = None;

    match &rl.kind {
        RayLoopKind::OpaqueOnly => {
            let more = rq.proceed(s, proceed_blk);
            s.m.terminate(proceed_blk, Term::CondBr(more, proceed_blk, after_blk));
        }
        RayLoopKind::FrontBackTrack { .. } if fbt_two_pass => {
            let more = rq.proceed(s, proceed_blk);
            s.m.terminate(proceed_blk, Term::CondBr(more, proceed_blk, after_blk));
            front_back_min_f = fbt_two_pass_min_f;
        }
        RayLoopKind::FrontBackTrack { .. } if fbt_checked => {
            let q_front = inputs.rq_opaque.expect("checked FrontBackTrack has a front-face query");
            let RayInput::Const(orig_f) = rl.ray_flags else {
                unreachable!("two-pass FrontBackTrack requires constant ray flags")
            };
            let base_opaque = (orig_f & !ray_flag::FORCE_NON_OPAQUE) | ray_flag::FORCE_OPAQUE;
            let needs_min_front = rl
                .outputs
                .iter()
                .any(|b| matches!(b.output, RayOutput::FrontBackMinFrontT));
            let more = rq.proceed(s, proceed_blk);
            let b_done = s.m.new_block();
            s.m.terminate(proceed_blk, Term::CondBr(more, proceed_blk, b_done));
            // The back faces' trace committed a front face (a double-sided instance):
            // its closest back face is not known.
            let (b_join, b_wrong, b_t) = committed_face_and_t(s, rq, b_done, true, t_max);
            let mut wrong = b_wrong;
            let mut check_blk = b_join;
            let mut two_min = None;
            let init_i = inputs.init_min_front_t.unwrap_or(inputs.t_max);
            if needs_min_front {
                // The front faces nearer than the back face found (or than `t_max`): the
                // candidate loop sees no front face behind a committed back face either.
                let dyn_flags_front = s.m.i32(
                    (base_opaque | ray_flag::CULL_BACK_FACING_TRIANGLES)
                        & !inputs.group_opaque_const_flags,
                );
                q_front.trace(
                    s,
                    b_join,
                    inputs.tlas,
                    dyn_flags_front,
                    Ray {
                        mask,
                        origin,
                        t_min,
                        direction: dir,
                        t_max: b_t,
                    },
                );
                let f_proceed = s.m.new_block();
                let f_done = s.m.new_block();
                s.m.terminate(b_join, Term::Br(f_proceed));
                let f_more = q_front.proceed(s, f_proceed);
                s.m.terminate(f_proceed, Term::CondBr(f_more, f_proceed, f_done));
                let init_f = s.m.cast(f_done, Cast::Bitcast, init_i, f32t);
                let (f_join, f_wrong, f_t) = committed_face_and_t(s, q_front, f_done, false, init_f);
                let lt = s.m.cmp(f_join, pred::OLT, f_t, init_f);
                two_min = Some(s.m.select(f_join, lt, f_t, init_f));
                wrong = s.m.bin(f_join, Bin::Or, wrong, f_wrong);
                check_blk = f_join;
            }
            // Those lanes run the candidate loop on `rq` after all (it traces again).
            let fb_start = s.m.new_block();
            let fb_proceed = s.m.new_block();
            s.m.terminate(check_blk, Term::CondBr(wrong, fb_start, after_blk));
            let dyn_flags = s.m.i32(orig_f & !inputs.group_const_flags);
            rq.trace(
                s,
                fb_start,
                inputs.tlas,
                dyn_flags,
                Ray {
                    mask,
                    origin,
                    t_min,
                    direction: dir,
                    t_max,
                },
            );
            let init_f = s.m.cast(fb_start, Cast::Bitcast, init_i, f32t);
            s.m.terminate(fb_start, Term::Br(fb_proceed));
            let fb_min = emit_front_back_candidates(s, rq, fb_start, fb_proceed, after_blk, init_f, skip_proc);
            if let Some(two_min) = two_min {
                let min = s.m.phi(after_blk, f32t);
                s.m.set_phi(min, vec![(two_min, check_blk), (fb_min, fb_proceed)]);
                front_back_min_f = Some(min);
            }
        }
        RayLoopKind::FrontBackTrack { .. } => {
            let init_i = inputs.init_min_front_t.unwrap_or(inputs.t_max);
            let init_f = s.m.cast(trace_start_blk, Cast::Bitcast, init_i, f32t);
            front_back_min_f = Some(emit_front_back_candidates(
                s,
                rq,
                trace_start_blk,
                proceed_blk,
                after_blk,
                init_f,
                skip_proc,
            ));
        }
        RayLoopKind::AnyHit(ah) => {
            let anyhit_bridge_blk = s.m.new_block();
            let do_commit_blk = s.m.new_block();
            let latch_blk = s.m.new_block();

            for _ in &ah.state_vars {
                state_phis.push(s.m.phi(proceed_blk, i32t));
            }
            let more = rq.proceed(s, proceed_blk);
            let cand_check_blk = if skip_proc {
                s.m.terminate(
                    proceed_blk,
                    Term::CondBr(more, anyhit_bridge_blk, after_blk),
                );
                None
            } else {
                let cb = s.m.new_block();
                s.m.terminate(proceed_blk, Term::CondBr(more, cb, after_blk));
                let ctype = rq.integer(s, cb, rq_op::CANDIDATE_TYPE);
                let zero = s.m.i32(0);
                let is_tri = s.m.cmp(cb, pred::EQ, ctype, zero);
                s.m.terminate(cb, Term::CondBr(is_tri, anyhit_bridge_blk, latch_blk));
                Some(cb)
            };

            // Only bind zero-cost candidate inputs here; `RayT`, `Bary`, and `FrontFace` are
            // materialized lazily on demand inside `Lower` so skipped/fast-rejected candidates
            // avoid unnecessary `rayQuery_State*` intrinsics.
            for &(val_id, ci) in &ah.inputs {
                let v = match ci {
                    CandidateInput::RayT | CandidateInput::Bary(_) | CandidateInput::FrontFace => {
                        continue;
                    }
                    CandidateInput::Constant(k) => s.m.i32(k),
                    CandidateInput::CopyOf(pre) => inputs
                        .fallbacks
                        .get(&pre)
                        .copied()
                        .unwrap_or_else(|| s.m.i32(0)),
                    CandidateInput::StateVar(k) => state_phis[k],
                };
                cand_outs.push((val_id, v));
            }
            let anyhit_entry_dxil = inputs.anyhit_entry_dxil.expect("anyhit entry dxil block");
            s.m.terminate(anyhit_bridge_blk, Term::Br(anyhit_entry_dxil));

            rq.commit_triangle(s, do_commit_blk);
            if ah.accept_first_hit {
                rq.abort(s, do_commit_blk);
            }
            s.m.terminate(do_commit_blk, Term::Br(latch_blk));

            // When `cand_check_blk` is elided, `tail_blk` dominates `latch_blk` and `do_commit_blk`
            // does not alter `state_vars`, so `next_vals[k]` feeds `state_phis[k]` directly.
            let mut latch_phis = Vec::new();
            if cand_check_blk.is_some() {
                latch_phis.reserve(ah.state_vars.len());
                for _ in &ah.state_vars {
                    latch_phis.push(s.m.phi(latch_blk, i32t));
                }
            }
            s.m.terminate(latch_blk, Term::Br(proceed_blk));

            pending_anyhit = Some(PendingAnyHit {
                start_blk: trace_start_blk,
                cand_check_blk,
                anyhit_bridge_blk,
                do_commit_blk,
                latch_blk,
                state_phis: state_phis.clone(),
                latch_phis,
                init_vals: inputs.anyhit_inits.clone(),
            });
        }
    }

    if let Some((q1, q1_hit, p1_t)) = two_pass_q1 {
        let q2_status = rq.integer(s, after_blk, rq_op::COMMITTED_STATUS);
        let one = s.m.i32(1);
        let q2_hit = s.m.cmp(after_blk, pred::EQ, q2_status, one);
        let needs_hit_fields = rl.outputs.iter().any(|b| {
            !matches!(
                b.output,
                RayOutput::CommittedStatusTriNode
                    | RayOutput::Zero
                    | RayOutput::CompletedWatchdog
                    | RayOutput::CopyOf(_)
            )
        });
        if !needs_hit_fields {
            let any_hit = s.m.bin(after_blk, Bin::Or, q2_hit, q1_hit);
            let zero = s.m.i32(0);
            let mut outs = Vec::with_capacity(rl.outputs.len());
            for binding in &rl.outputs {
                let v = match binding.output {
                    RayOutput::CommittedStatusTriNode => s.m.select(after_blk, any_hit, one, zero),
                    RayOutput::Zero | RayOutput::CompletedWatchdog => zero,
                    RayOutput::CopyOf(pre) => inputs.fallbacks.get(&pre).copied().unwrap_or(zero),
                    _ => unreachable!(),
                };
                outs.push((binding.value, v));
            }
            return (after_blk, outs, cand_outs, pending_anyhit);
        }

        let from_q2_blk = s.m.new_block();
        let check_q1_blk = s.m.new_block();
        let from_q1_blk = s.m.new_block();
        let miss_blk = s.m.new_block();
        let done_blk = s.m.new_block();

        s.m.terminate(after_blk, Term::CondBr(q2_hit, from_q2_blk, check_q1_blk));
        s.m.terminate(check_q1_blk, Term::CondBr(q1_hit, from_q1_blk, miss_blk));

        let mut outs = Vec::with_capacity(rl.outputs.len());
        for binding in &rl.outputs {
            let v = match binding.output {
                RayOutput::Zero | RayOutput::CompletedWatchdog => s.m.i32(0),
                RayOutput::CopyOf(pre) => inputs
                    .fallbacks
                    .get(&pre)
                    .copied()
                    .unwrap_or_else(|| s.m.i32(0)),
                RayOutput::AnyHitState(k) => state_phis[k],
                RayOutput::FrontBackMinFrontT => {
                    let mf = front_back_min_f.expect("front_back min phi");
                    s.m.cast(done_blk, Cast::Bitcast, mf, i32t)
                }
                committed => {
                    let v2 = emit_committed_hit_output(s, from_q2_blk, rq, committed, i32t);
                    // Reuse `p1_t` instead of querying `COMMITTED_RAY_T(q1)` a second time:
                    // AMD RDNA 4 (`amdxc64.dll`) adds `tMin` twice on a repeated read across `q2`.
                    let v1 = if matches!(committed, RayOutput::CommittedRayT) {
                        s.m.cast(from_q1_blk, Cast::Bitcast, p1_t, i32t)
                    } else {
                        emit_committed_hit_output(s, from_q1_blk, q1, committed, i32t)
                    };
                    let v_miss = match committed {
                        RayOutput::CommittedRayT => binding
                            .fallback
                            .and_then(|fb| inputs.fallbacks.get(&fb).copied())
                            .unwrap_or(inputs.t_max),
                        RayOutput::CommittedBary(_) | RayOutput::CommittedFrontFace => binding
                            .fallback
                            .and_then(|fb| inputs.fallbacks.get(&fb).copied())
                            .unwrap_or_else(|| s.m.i32(0)),
                        _ => s.m.i32(0),
                    };
                    let phi = s.m.phi(done_blk, i32t);
                    s.m.set_phi(
                        phi,
                        vec![(v2, from_q2_blk), (v1, from_q1_blk), (v_miss, miss_blk)],
                    );
                    phi
                }
            };
            outs.push((binding.value, v));
        }
        s.m.terminate(from_q2_blk, Term::Br(done_blk));
        s.m.terminate(from_q1_blk, Term::Br(done_blk));
        s.m.terminate(miss_blk, Term::Br(done_blk));
        return (done_blk, outs, cand_outs, pending_anyhit);
    }

    // Committed triangle attributes are defined only on the hit edge. In
    // particular an inactive/missing high lane must not inherit a hardware ID.
    let needs_hit = rl.outputs.iter().any(|binding| {
        !matches!(
            binding.output,
            RayOutput::Zero
                | RayOutput::CompletedWatchdog
                | RayOutput::CopyOf(_)
                | RayOutput::AnyHitState(_)
                | RayOutput::FrontBackMinFrontT
        )
    });
    let (hit, done) = if needs_hit {
        let hit = s.m.new_block();
        let done = s.m.new_block();
        let status = rq.status(s, after_blk);
        let one = s.m.i32(1);
        let tri = s.m.cmp(after_blk, pred::EQ, status, one);
        s.m.terminate(after_blk, Term::CondBr(tri, hit, done));
        s.m.terminate(hit, Term::Br(done));
        (hit, done)
    } else {
        (after_blk, after_blk)
    };
    let mut outs = Vec::with_capacity(rl.outputs.len());
    for binding in &rl.outputs {
        let val = match binding.output {
            RayOutput::FrontBackMinFrontT => s.m.cast(
                done,
                Cast::Bitcast,
                front_back_min_f.expect("front_back min phi"),
                i32t,
            ),
            RayOutput::AnyHitState(k) => state_phis[k],
            RayOutput::Zero | RayOutput::CompletedWatchdog => s.m.i32(0),
            RayOutput::CopyOf(pre) => inputs.fallbacks[&pre],
            committed => {
                let value = emit_committed_hit_output(s, hit, rq, committed, i32t);
                let previous = binding
                    .fallback
                    .and_then(|v| inputs.fallbacks.get(&v).copied());
                let miss = match committed {
                    RayOutput::CommittedRayT => previous.unwrap_or(inputs.t_max),
                    RayOutput::CommittedBary(_) | RayOutput::CommittedFrontFace => {
                        previous.unwrap_or_else(|| s.m.i32(0))
                    }
                    _ => s.m.i32(0),
                };
                let phi = s.m.phi(done, i32t);
                s.m.set_phi(phi, vec![(value, hit), (miss, after_blk)]);
                phi
            }
        };
        outs.push((binding.value, val));
    }
    (done, outs, cand_outs, pending_anyhit)
}

// ---------------------------------------------------------------------------
// Small operand / constant helpers
// ---------------------------------------------------------------------------

fn atom_value(atom: Atom) -> Option<Value> {
    match atom {
        Atom::Lane(v) | Atom::Uniform(v) | Atom::Phi(v) | Atom::Quad(v) | Atom::Opaque(v) => {
            Some(v)
        }
        Atom::Constant(_) => None,
    }
}

/// Returns `true` if `root` can evaluate to `Bool::TRUE` when `target` is fixed to `val`.
fn bdd_can_reach_true_with(
    bools: &crate::structure::Bools,
    root: Bool,
    target: Atom,
    val: bool,
) -> bool {
    let mut seen: HashSet<Bool> = HashSet::new();
    let mut work: Vec<Bool> = vec![root];
    while let Some(b) = work.pop() {
        if b == Bool::TRUE {
            return true;
        }
        if b == Bool::FALSE || !seen.insert(b) {
            continue;
        }
        let Some((atom, lo, hi)) = bools.node(b) else {
            continue;
        };
        if atom == target {
            work.push(if val { hi } else { lo });
        } else {
            work.push(lo);
            work.push(hi);
        }
    }
    false
}

/// Returns the set of atoms still reachable in `root` after fixing every atom in `fixed`.
fn bdd_support_under_fixed(
    bools: &crate::structure::Bools,
    root: Bool,
    fixed: &HashMap<Atom, bool>,
) -> HashSet<Atom> {
    let mut out: HashSet<Atom> = HashSet::new();
    let mut seen: HashSet<Bool> = HashSet::new();
    let mut work: Vec<Bool> = vec![root];
    while let Some(b) = work.pop() {
        if b == Bool::TRUE || b == Bool::FALSE || !seen.insert(b) {
            continue;
        }
        let Some((atom, lo, hi)) = bools.node(b) else {
            continue;
        };
        match fixed.get(&atom) {
            Some(&true) => work.push(hi),
            Some(&false) => work.push(lo),
            None => {
                out.insert(atom);
                work.push(lo);
                work.push(hi);
            }
        }
    }
    out
}

fn ray_input_contains_val(arr: [RayInput; 3], v: Value) -> bool {
    arr.iter()
        .any(|inp| matches!(inp, RayInput::Val(x) | RayInput::ShiftedMask(x) if *x == v))
}

fn ray_loop_reads_real_input(rl: &RayLoop, v: Value) -> bool {
    ray_input_contains_val(rl.origin, v)
        || ray_input_contains_val(rl.dir, v)
        || matches!(rl.t_max, RayInput::Val(x) if x == v)
        || matches!(rl.t_min, Some(RayInput::Val(x)) if x == v)
        || rl.active_ray_mask == Some(v)
        || matches!(rl.instance_mask, RayInput::Val(x) | RayInput::ShiftedMask(x) if x == v)
        || matches!(rl.ray_flags, RayInput::Val(x) | RayInput::ShiftedMask(x) if x == v)
        || matches!(rl.kind, RayLoopKind::FrontBackTrack { init_min_front_t: RayInput::Val(x) } if x == v)
        || matches!(&rl.kind, RayLoopKind::AnyHit(ah) if ah.state_vars.iter().any(|sv| matches!(sv.init, RayInput::Val(x) if x == v))
            || ah.inputs.iter().any(|&(_, ci)| ci == CandidateInput::CopyOf(v)))
}

pub(super) fn reads_across_lanes(inst: &Inst) -> bool {
    match &inst.fields {
        Fields::Valu(f) => {
            f.dpp.is_some()
                || matches!(
                    inst.name(),
                    "v_readlane_b32" | "v_readfirstlane_b32" | "v_writelane_b32"
                )
                || inst.name().contains("permlane")
        }
        Fields::Ds { .. } => inst.name().contains("permute") || inst.name().contains("swizzle"),
        _ => false,
    }
}

fn ray_loop_reads_value(rl: &RayLoop, v: Value) -> bool {
    ray_loop_reads_real_input(rl, v)
        || rl
            .outputs
            .iter()
            .any(|o| o.fallback == Some(v) || o.output == RayOutput::CopyOf(v))
}

/// If `inst` is a `global_load_dword*` or `s_load_dword*` using `v` as its 64-bit lo address,
/// returns `(num_dwords, immediate_byte_offset)`.
fn flat_or_smem_load_info(inst: &Inst, v: Value) -> Option<(u32, u32)> {
    let n = inst.name();
    let ndw = match n {
        "global_load_dword" | "s_load_dword" => 1,
        "global_load_dwordx2" | "s_load_dwordx2" => 2,
        "global_load_dwordx3" => 3,
        "global_load_dwordx4" | "s_load_dwordx4" => 4,
        _ => return None,
    };
    match &inst.fields {
        Fields::Flat {
            addr: Some(Operand::Vector { reg, dwords: 2 }),
            saddr: Some(Operand::Scalar { code: NULL, .. }),
            offset,
            ..
        } if inst.read(Reg::V(*reg)) == Some(v) => u32::try_from(*offset).ok().map(|o| (ndw, o)),
        Fields::Smem {
            base: Operand::Scalar { code, .. },
            offset,
            soffset,
            ..
        } if inst.read(Reg::S(*code)) == Some(v) => {
            let off = offset.checked_add(i32::try_from(const_operand(soffset)?).ok()?)?;
            u32::try_from(off).ok().map(|o| (ndw, o))
        }
        _ => None,
    }
}

/// Returns `true` if `inst` is a `global_load_dword*` or `s_load_dword*` using `v` as its 64-bit hi address.
fn flat_or_smem_load_hi_only(inst: &Inst, v: Value) -> bool {
    let n = inst.name();
    if !matches!(
        n,
        "global_load_dword"
            | "global_load_dwordx2"
            | "global_load_dwordx3"
            | "global_load_dwordx4"
            | "s_load_dword"
            | "s_load_dwordx2"
            | "s_load_dwordx4"
    ) {
        return false;
    }
    match &inst.fields {
        Fields::Flat {
            addr: Some(Operand::Vector { reg, dwords: 2 }),
            ..
        } => inst.read(Reg::V(*reg + 1)) == Some(v),
        Fields::Smem {
            base: Operand::Scalar { code, dwords: 2 },
            ..
        } => inst.read(Reg::S(*code + 1)) == Some(v),
        _ => false,
    }
}

fn image_addr_values(inst: &Inst) -> Option<Vec<Value>> {
    let Fields::Image { addr, .. } = &inst.fields else {
        return None;
    };
    let mut out = Vec::new();
    for op in addr {
        let Operand::Vector { reg, dwords } = *op else {
            return None;
        };
        for k in 0..dwords {
            out.push(inst.read(Reg::V(reg + k))?);
        }
    }
    Some(out)
}

fn image_data_values(inst: &Inst) -> Option<Vec<Value>> {
    let Fields::Image { data, .. } = &inst.fields else {
        return None;
    };
    let Operand::Vector { reg, dwords } = *data else {
        return None;
    };
    let mut out = Vec::with_capacity(usize::from(dwords));
    for k in 0..dwords {
        out.push(inst.write(Reg::V(reg + k))?);
    }
    Some(out)
}

/// The two value operands of a `v_cndmask_b32` (a constant zero operand counts as none).
fn select_srcs(i: &Inst) -> Option<Vec<Value>> {
    let Fields::Valu(f) = &i.fields else {
        return None;
    };
    let [a, b, _] = f.src.as_slice() else {
        return None;
    };
    let mut out = Vec::new();
    for op in [a, b] {
        match (operand_val(i, op), const_operand(op)) {
            (Some(v), _) => out.push(v),
            (None, Some(0)) => {}
            _ => return None,
        }
    }
    Some(out)
}

fn const_operand(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Const(c) => inline(c),
        Operand::Literal(x) => Some(x),
        Operand::Scalar { code, .. } if code == NULL => Some(0),
        _ => None,
    }
}

fn operand_val(inst: &Inst, op: &Operand) -> Option<Value> {
    match *op {
        Operand::Scalar { code, .. } if code != NULL => inst.read(Reg::S(code)),
        Operand::Vector { reg, .. } => inst.read(Reg::V(reg)),
        _ => None,
    }
}

fn first_src_operand(inst: &Inst) -> Option<&Operand> {
    match &inst.fields {
        Fields::Sop { src, .. } => src.first(),
        Fields::Valu(v) => v.src.first(),
        _ => None,
    }
}

fn two_src_operands(inst: &Inst) -> Option<(&Operand, &Operand)> {
    match &inst.fields {
        Fields::Sop { src, .. } if src.len() >= 2 => Some((&src[0], &src[1])),
        Fields::Valu(v) if v.src.len() >= 2 => Some((&v.src[0], &v.src[1])),
        _ => None,
    }
}

fn single_reg_src(inst: &Inst) -> Option<Value> {
    first_src_operand(inst).and_then(|op| operand_val(inst, op))
}

fn other_const_arg(inst: &Inst, known: Value) -> Option<u32> {
    let (a, b) = two_src_operands(inst)?;
    if operand_val(inst, a) == Some(known) {
        const_operand(b)
    } else if operand_val(inst, b) == Some(known) {
        const_operand(a)
    } else {
        None
    }
}

fn other_val_arg(inst: &Inst, known: Value) -> Option<Value> {
    let (a, b) = two_src_operands(inst)?;
    if operand_val(inst, a) == Some(known) {
        operand_val(inst, b)
    } else if operand_val(inst, b) == Some(known) {
        operand_val(inst, a)
    } else {
        None
    }
}

fn other_const_arg_any(inst: &Inst) -> Option<u32> {
    let (a, b) = two_src_operands(inst)?;
    const_operand(a).or_else(|| const_operand(b))
}

fn other_val_from_const_op(inst: &Inst, k: u32) -> Option<Value> {
    let (a, b) = two_src_operands(inst)?;
    if const_operand(a) == Some(k) {
        operand_val(inst, b)
    } else if const_operand(b) == Some(k) {
        operand_val(inst, a)
    } else {
        None
    }
}

fn has_const_operand(inst: &Inst, k: u32) -> bool {
    let Some((a, b)) = two_src_operands(inst) else {
        return false;
    };
    const_operand(a) == Some(k) || const_operand(b) == Some(k)
}

/// Decodes an unsigned `inst_word0 > K` threshold into an 8-bit `InstanceMask`:
/// `K == (1 << bit) - 1` for `bit in 24..=31` tests `(inst_word0 >> bit) != 0`.
fn decode_gt_threshold_mask(k: u32) -> Option<u32> {
    for bit in 24..=31u32 {
        if k == (1u32 << bit) - 1 {
            let mask = 0xFFu32 & !((1u32 << (bit - 24)) - 1);
            return Some(mask);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::shader::Shader;

    fn validate(label: &str, dxbc: Vec<u8>) {
        crate::Container::parse(&dxbc).unwrap_or_else(|e| panic!("{label}: {e}"));
        #[cfg(windows)]
        {
            use crate::emit::validator::Validator;
            let mut dxbc = dxbc;
            Validator::load(Validator::default_path().as_deref())
                .expect("Windows SDK dxil.dll")
                .validate(&mut dxbc)
                .unwrap_or_else(|e| panic!("{label}: {e}"));
        }
    }

    #[test]
    fn post_loop_accumulator_keeps_the_live_destination() {
        // A traversal writes v2. The next block consumes it as the addend
        // of v_fmac_f32 v2, v0, v1; neither encoded source names v2.
        let words = [
            0x7e04_0281u32,
            0xbf82_0000,
            (0x2b << 25) | (2 << 17) | (1 << 9) | 256,
            0xbf81_0000,
        ];
        let bytes = words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<_>>();
        let p = crate::ir::build(&bytes, false, 4).unwrap();
        assert_eq!(p.blocks[1].insts[0].name(), "v_fmac_f32");
        let st = crate::structure::structure(&p).unwrap();
        let res = Resources::default();
        let scalar = HashMap::new();
        let a = Analyzer::new(&p, &st, &res, &scalar);
        let old = p.blocks[0].insts[0].write(Reg::V(2)).unwrap();
        assert!(
            !a.post_uses_match(old, &HashSet::from([0]), 0, &[], &HashSet::new(), |_, _| {
                false
            })
        );
    }

    #[test]
    fn metadata_load_keeps_guest_addresses_after_a_join_or_masked_overwrite() {
        let build = |words: &[u32]| {
            let code = words
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<_>>();
            crate::ir::build(&code, false, 8).unwrap()
        };
        let res = Resources::default();
        let scalar = HashMap::new();
        // A masked zero may leave a live guest pointer in an inactive lane.
        let prog = build(&[0x7da4_0080, 0x7e04_0280, 0xbefe_04c1, 0xbf81_0000]);
        let st = crate::structure::structure(&prog).unwrap();
        let analyzer = Analyzer::new(&prog, &st, &res, &scalar);
        let value = prog.blocks[0].insts[1].write(Reg::V(2)).unwrap();
        assert_eq!(analyzer.eval_const(value, 0), None);
        assert_eq!(
            analyzer.const_under(value, 0, st.guards[0][1].unwrap()),
            Some(0)
        );

        // 0x7fffff00 + 0x100 has signed overflow without unsigned carry.
        for (low, expected) in [(0x8008_ff08, true), (0x8108_ff08, false)] {
            let prog = build(&[low, 0x100, 0x8209_8009, 0xbf81_0000]);
            let st = crate::structure::structure(&prog).unwrap();
            let analyzer = Analyzer::new(&prog, &st, &res, &scalar);
            let (lo, hi) = (&prog.blocks[0].insts[0], &prog.blocks[0].insts[1]);
            assert_eq!(
                analyzer.proven_address_high(
                    lo.write(Reg::S(8)).unwrap(),
                    hi.write(Reg::S(9)).unwrap(),
                    hi.read(Reg::S(9)).unwrap()
                ),
                expected
            );
        }

        let prog = build(&[
            0xbf07_8007,
            0xbf84_0002, // scalar condition
            0x7e00_0302,
            0xbf82_0001, // v0 = v2
            0x7e00_0303, // v0 = v3 on the other edge
            0xdc30_8000,
            0x047d_0000, // global_load_dword v4, v[0:1], off
            0xbf81_0000,
        ]);
        let st = crate::structure::structure(&prog).unwrap();
        let analyzer = Analyzer::new(&prog, &st, &res, &scalar);
        let join = prog.blocks.len() - 1;
        let phi = prog.blocks[join]
            .phis
            .iter()
            .find(|p| p.reg == Reg::V(0))
            .unwrap();
        let tag = BvhTag::InstAddrLo(0);
        let hi = prog.blocks[join].insts[0].read(Reg::V(1)).unwrap();
        let scope = (0..prog.blocks.len()).collect();
        let mut tags = HashMap::from([(phi.value, tag), (phi.args[0], tag)]);
        assert!(!analyzer.metadata_addresses_proven(&scope, [(join, 0)], &tags, hi, None, None));
        tags.insert(phi.args[1], tag);
        assert!(analyzer.metadata_addresses_proven(&scope, [(join, 0)], &tags, hi, None, None));
        assert!(!analyzer.metadata_addresses_proven(
            &scope,
            [(join, 0)],
            &tags,
            phi.args[0],
            None,
            None
        ));
        // Two independent pointer inputs to equivalent moves are still different buffers.
        let from_first = prog.blocks[1].insts[0].read(Reg::V(2)).unwrap();
        assert_eq!(
            analyzer.extract_base_low_offset(phi.args[0], from_first, 0),
            Some(0)
        );
        assert_eq!(
            analyzer.extract_base_low_offset(phi.args[1], from_first, 0),
            None
        );

        let prog = build(&[
            0x7da4_0080, // v_cmpx_eq_u32 exec, 0, v0
            0x7e04_0303, // replace v2 in the enabled lanes
            0xbefe_04c1, // restore full EXEC
            0xdc30_8000,
            0x047d_0002, // load from v[2:3] in every lane
            0xbf81_0000,
        ]);
        let st = crate::structure::structure(&prog).unwrap();
        let analyzer = Analyzer::new(&prog, &st, &res, &scalar);
        let address = prog.blocks[0].insts[1].write(Reg::V(2)).unwrap();
        assert!(st.guards[0][1].is_some());
        assert!(!analyzer.mask_covers(&prog.blocks[0].insts[1], &prog.blocks[0].insts[3], &[]));
        let pointer = prog.blocks[0].insts[1].read(Reg::V(3)).unwrap();
        assert_eq!(analyzer.extract_base_low_offset(address, pointer, 0), None);
        assert!(!analyzer.metadata_addresses_proven(
            &HashSet::from([0]),
            [(0, 3)],
            &HashMap::from([(address, tag)]),
            prog.blocks[0].insts[3].read(Reg::V(3)).unwrap(),
            None,
            None
        ));
    }

    #[test]
    fn gt_threshold_masks_match_xdxr_constants() {
        assert_eq!(decode_gt_threshold_mask(0x00FF_FFFF), Some(0xFF));
        assert_eq!(decode_gt_threshold_mask(0x3FFF_FFFF), Some(0xC0));
        assert_eq!(
            decode_gt_threshold_mask((-4i32 as u32).reverse_bits()),
            Some(0xC0)
        );
        assert_eq!(decode_gt_threshold_mask(0x7FFF_FFFF), Some(0x80));
        assert_eq!(decode_gt_threshold_mask(0x0FFF_FFFF), Some(0xF0));
        assert_eq!(decode_gt_threshold_mask(0x0000_FFFF), None);
    }

    #[test]
    fn emit_opaque_ray_loop_produces_valid_rayquery_dxil() {
        let mut s = Shader::new(false);
        s.threads = Some([8, 8, 1]);
        let entry = s.entry;
        let exit = s.m.new_block();
        let tlas = s.root_srv_handle(crate::emit::SLOT_TLAS_0);

        let rl = RayLoop {
            rq_group: 0,
            entry_block: 1,
            exit_block: 2,
            exit_pred: 1,
            skipped_blocks: vec![],
            template: RayTemplate::Bvh32SharedTlas,
            kind: RayLoopKind::OpaqueOnly,
            tlas_load: (0, 0),
            active_ray_mask: None,
            origin: [
                RayInput::Val(Value(1)),
                RayInput::Val(Value(2)),
                RayInput::Val(Value(3)),
            ],
            t_min: None,
            dir: [
                RayInput::Val(Value(4)),
                RayInput::Val(Value(5)),
                RayInput::Val(Value(6)),
            ],
            t_max: RayInput::Val(Value(7)),
            instance_mask: RayInput::Const(0xC0),
            ray_flags: RayInput::Const(
                ray_flag::FORCE_OPAQUE
                    | ray_flag::ACCEPT_FIRST_HIT_AND_END_SEARCH
                    | ray_flag::CULL_BACK_FACING_TRIANGLES
                    | ray_flag::SKIP_PROCEDURAL_PRIMITIVES,
            ),
            outputs: vec![
                RayOutputBinding {
                    value: Value(10),
                    output: RayOutput::CommittedStatusTriNode,
                    fallback: Some(Value(0)),
                },
                RayOutputBinding {
                    value: Value(11),
                    output: RayOutput::CommittedRayT,
                    fallback: Some(Value(7)),
                },
                RayOutputBinding {
                    value: Value(12),
                    output: RayOutput::Zero,
                    fallback: None,
                },
            ],
            completed_timeouts: vec![],
            post_roots: vec![],
            foreign_nodes: vec![],
            foreign_words: vec![],
            own_words: vec![],
            stack_stores: vec![],
            committed_meta_loads: vec![],
            dead_exit_masks: vec![],
            shared_entry: None,
        };

        let rq = RayQuery::allocate(
            &mut s,
            ray_flag::FORCE_OPAQUE
                | ray_flag::ACCEPT_FIRST_HIT_AND_END_SEARCH
                | ray_flag::CULL_BACK_FACING_TRIANGLES
                | ray_flag::SKIP_PROCEDURAL_PRIMITIVES,
        );
        let zero = s.m.i32(0);
        let one_f = s.m.i32(1.0f32.to_bits());
        let ten_f = s.m.i32(10.0f32.to_bits());
        let mut fallbacks = HashMap::new();
        fallbacks.insert(Value(0), zero);
        fallbacks.insert(Value(7), ten_f);

        let inputs = ResolvedRayInputs {
            rq,
            rq_opaque: None,
            tlas,
            active_ray: Some(s.m.bool(true)),
            origin: [zero, zero, zero],
            t_min: None,
            dir: [one_f, zero, zero],
            t_max: ten_f,
            instance_mask: None,
            ray_flags: None,
            group_const_flags: ray_flag::FORCE_OPAQUE
                | ray_flag::ACCEPT_FIRST_HIT_AND_END_SEARCH
                | ray_flag::CULL_BACK_FACING_TRIANGLES
                | ray_flag::SKIP_PROCEDURAL_PRIMITIVES,
            group_opaque_const_flags: 0,
            init_min_front_t: None,
            anyhit_inits: vec![],
            anyhit_entry_dxil: None,
            inactive: HashMap::new(),
            fallbacks,
        };

        let emitted = emit_ray_loop(&mut s, entry, exit, &rl, &inputs);
        assert_ne!(emitted.tail, entry);
        assert_eq!(emitted.outs.len(), 3);
        s.m.terminate(exit, Term::Ret);

        validate("opaque", s.finish());
    }

    #[test]
    fn emit_front_back_track_ray_loop_produces_valid_rayquery_dxil() {
        let flags = ray_flag::FORCE_NON_OPAQUE | ray_flag::SKIP_PROCEDURAL_PRIMITIVES;
        let rl = RayLoop {
            rq_group: 0,
            entry_block: 1,
            exit_block: 2,
            exit_pred: 1,
            skipped_blocks: vec![],
            template: RayTemplate::Bvh64,
            kind: RayLoopKind::FrontBackTrack {
                init_min_front_t: RayInput::Val(Value(7)),
            },
            tlas_load: (0, 0),
            active_ray_mask: None,
            origin: [
                RayInput::Val(Value(1)),
                RayInput::Val(Value(2)),
                RayInput::Val(Value(3)),
            ],
            t_min: None,
            dir: [
                RayInput::Val(Value(4)),
                RayInput::Val(Value(5)),
                RayInput::Val(Value(6)),
            ],
            t_max: RayInput::Val(Value(7)),
            instance_mask: RayInput::Const(0xFF),
            ray_flags: RayInput::Const(flags),
            outputs: vec![
                RayOutputBinding {
                    value: Value(10),
                    output: RayOutput::CommittedRayT,
                    fallback: Some(Value(7)),
                },
                RayOutputBinding {
                    value: Value(11),
                    output: RayOutput::FrontBackMinFrontT,
                    fallback: Some(Value(7)),
                },
            ],
            completed_timeouts: vec![],
            post_roots: vec![],
            foreign_nodes: vec![],
            foreign_words: vec![],
            own_words: vec![],
            stack_stores: vec![],
            committed_meta_loads: vec![],
            dead_exit_masks: vec![],
            shared_entry: None,
        };

        assert!(is_front_back_two_pass_shape(&rl));
        assert!(
            is_front_back_two_pass_eligible(&rl) && front_back_checked(),
            "FrontBackTrack is lowered as two checked traces by default"
        );
        assert_eq!(
            effective_const_ray_flags(&rl),
            Some(flags & !ray_flag::FORCE_NON_OPAQUE),
            "checked FrontBackTrack gives the force flags dynamically"
        );
        let two_pass_flags = (flags & !ray_flag::FORCE_NON_OPAQUE) | ray_flag::FORCE_OPAQUE;

        // Validate both the default exact Proceed() path and the opt-in two-pass pure-opaque path.
        for (label, alloc_flags) in [
            ("default exact FrontBackTrack", flags),
            ("opt-in two-pass pure-opaque FrontBackTrack", two_pass_flags),
        ] {
            let mut s = Shader::new(false);
            s.threads = Some([8, 8, 1]);
            let entry = s.entry;
            let exit = s.m.new_block();
            let tlas = s.root_srv_handle(crate::emit::SLOT_TLAS_0);

            let rq = RayQuery::allocate(&mut s, alloc_flags);
            let zero = s.m.i32(0);
            let one_f = s.m.i32(1.0f32.to_bits());
            let ten_f = s.m.i32(10.0f32.to_bits());
            let mut fallbacks = HashMap::new();
            fallbacks.insert(Value(7), ten_f);

            let inputs = ResolvedRayInputs {
                rq,
                rq_opaque: None,
                tlas,
                active_ray: Some(s.m.bool(true)),
                origin: [zero, zero, zero],
                t_min: None,
                dir: [one_f, zero, zero],
                t_max: ten_f,
                instance_mask: None,
                ray_flags: None,
                group_const_flags: alloc_flags,
                group_opaque_const_flags: 0,
                init_min_front_t: Some(ten_f),
                anyhit_inits: vec![],
                anyhit_entry_dxil: None,
                inactive: HashMap::new(),
                fallbacks,
            };

            let emitted = emit_ray_loop(&mut s, entry, exit, &rl, &inputs);
            assert!(emitted.pending_anyhit.is_none());
            assert_eq!(emitted.outs.len(), 2);
            s.m.terminate(exit, Term::Ret);

            validate(label, s.finish());
        }
    }

    #[test]
    fn emit_anyhit_ray_loop_and_meta_loads_produce_valid_rayquery_dxil() {
        let mut s = Shader::new(false);
        s.threads = Some([8, 8, 1]);
        let entry = s.entry;
        let anyhit_body = s.m.new_block();
        let exit = s.m.new_block();
        let tlas = s.root_srv_handle(crate::emit::SLOT_TLAS_0);

        let flags = ray_flag::CULL_BACK_FACING_TRIANGLES | ray_flag::SKIP_PROCEDURAL_PRIMITIVES;
        let rl = RayLoop {
            rq_group: 0,
            entry_block: 1,
            exit_block: 3,
            exit_pred: 1,
            skipped_blocks: vec![],
            template: RayTemplate::Bvh64,
            kind: RayLoopKind::AnyHit(AnyHitInfo {
                opacity_block: 1,
                entry_block: 2,
                tail_block: 2,
                body_blocks: vec![2],
                skipped_tail_insts: vec![],
                accept_mask: Value(20),
                accept_invert: false,
                accept_first_hit: true,
                inputs: vec![
                    (Value(15), CandidateInput::RayT),
                    (Value(16), CandidateInput::Bary(0)),
                    (Value(17), CandidateInput::FrontFace),
                    (Value(18), CandidateInput::StateVar(0)),
                ],
                const_lane_atoms: vec![],
                state_vars: vec![AnyHitStateVar {
                    init: RayInput::Const(0),
                    next: Value(19),
                    reg: Reg::V(0),
                }],
                cand_meta_loads: vec![],
            }),
            tlas_load: (0, 0),
            active_ray_mask: None,
            origin: [
                RayInput::Val(Value(1)),
                RayInput::Val(Value(2)),
                RayInput::Val(Value(3)),
            ],
            t_min: None,
            dir: [
                RayInput::Val(Value(4)),
                RayInput::Val(Value(5)),
                RayInput::Val(Value(6)),
            ],
            t_max: RayInput::Val(Value(7)),
            instance_mask: RayInput::Const(0xDA),
            ray_flags: RayInput::Const(flags),
            outputs: vec![
                RayOutputBinding {
                    value: Value(10),
                    output: RayOutput::CommittedStatusTriNode,
                    fallback: Some(Value(0)),
                },
                RayOutputBinding {
                    value: Value(11),
                    output: RayOutput::AnyHitState(0),
                    fallback: Some(Value(0)),
                },
            ],
            completed_timeouts: vec![],
            post_roots: vec![],
            foreign_nodes: vec![],
            foreign_words: vec![],
            own_words: vec![],
            stack_stores: vec![],
            committed_meta_loads: vec![],
            dead_exit_masks: vec![],
            shared_entry: None,
        };

        let rq = RayQuery::allocate(&mut s, flags);
        let zero = s.m.i32(0);
        let one_f = s.m.i32(1.0f32.to_bits());
        let ten_f = s.m.i32(10.0f32.to_bits());
        let mut fallbacks = HashMap::new();
        fallbacks.insert(Value(0), zero);

        let inputs = ResolvedRayInputs {
            rq,
            rq_opaque: None,
            tlas,
            active_ray: Some(s.m.bool(true)),
            origin: [zero, zero, zero],
            t_min: None,
            dir: [one_f, zero, zero],
            t_max: ten_f,
            instance_mask: None,
            ray_flags: None,
            group_const_flags: flags,
            group_opaque_const_flags: 0,
            init_min_front_t: None,
            anyhit_inits: vec![zero],
            anyhit_entry_dxil: Some(anyhit_body),
            inactive: HashMap::new(),
            fallbacks,
        };

        let emitted = emit_ray_loop(&mut s, entry, exit, &rl, &inputs);
        let pending = emitted.pending_anyhit.expect("pending anyhit");
        // SKIP_PROCEDURAL_PRIMITIVES elides `cand_check_blk` and redundant `latch_phis`.
        assert!(pending.cand_check_blk.is_none());
        assert!(pending.latch_phis.is_empty());
        // Lazy `CandidateInput::{RayT, Bary, FrontFace}` are NOT eagerly emitted in `outs`.
        assert!(
            !emitted
                .outs
                .iter()
                .any(|&(v, _)| matches!(v, Value(15) | Value(16) | Value(17)))
        );
        assert!(emitted.outs.iter().any(|&(v, _)| v == Value(18)));
        // Exercise lazy candidate query + candidate metadata emission inside the any-hit block.
        let mut cache = CandidateCache::default();
        let bridge = pending.anyhit_bridge_blk;
        let cand_t = cache.read(&mut s, anyhit_body, bridge, rq, CandidateInput::RayT);
        assert_eq!(
            cand_t,
            cache.read(
                &mut s,
                pending.do_commit_blk,
                bridge,
                rq,
                CandidateInput::RayT
            )
        );
        let _cand_bary = emit_cand_input(&mut s, anyhit_body, rq, CandidateInput::Bary(0));
        let _cand_ff = emit_cand_input(&mut s, anyhit_body, rq, CandidateInput::FrontFace);
        let cand_inst =
            emit_ray_meta_load(&mut s, anyhit_body, rq, true, RayMetaKind::InstanceId, 1);
        let cand_geom = emit_ray_meta_load(
            &mut s,
            anyhit_body,
            rq,
            true,
            RayMetaKind::GeometryIndexShl8,
            1,
        );
        let has_id = s.m.cmp(anyhit_body, pred::NE, cand_inst[0], zero);
        let has_t = s.m.cmp(anyhit_body, pred::NE, cand_t, zero);
        let accept = s.m.bin(anyhit_body, Bin::And, has_id, has_t);
        s.m.terminate(
            anyhit_body,
            Term::CondBr(accept, pending.do_commit_blk, pending.latch_blk),
        );
        s.m.set_phi(
            pending.state_phis[0],
            vec![
                (pending.init_vals[0], pending.start_blk),
                (cand_geom[0], pending.latch_blk),
            ],
        );
        // Exercise committed metadata emission post-loop.
        let _xform = emit_ray_meta_load(&mut s, exit, rq, false, RayMetaKind::ObjectToWorld(0), 4);
        let _prim = emit_ray_meta_load(&mut s, exit, rq, false, RayMetaKind::PrimitiveIndex, 1);
        s.m.terminate(exit, Term::Ret);

        validate("AnyHit metadata", s.finish());
    }

    #[test]
    fn anyhit_without_skip_procedural_keeps_cand_check_blk_and_validates() {
        let mut s = Shader::new(false);
        s.threads = Some([8, 8, 1]);
        let entry = s.entry;
        let anyhit_body = s.m.new_block();
        let exit = s.m.new_block();
        let tlas = s.root_srv_handle(crate::emit::SLOT_TLAS_0);

        let flags = ray_flag::CULL_BACK_FACING_TRIANGLES;
        let rl = RayLoop {
            rq_group: 0,
            entry_block: 1,
            exit_block: 3,
            exit_pred: 1,
            skipped_blocks: vec![],
            template: RayTemplate::Bvh64,
            kind: RayLoopKind::AnyHit(AnyHitInfo {
                opacity_block: 1,
                entry_block: 2,
                tail_block: 2,
                body_blocks: vec![2],
                skipped_tail_insts: vec![],
                accept_mask: Value(20),
                accept_invert: false,
                accept_first_hit: false,
                inputs: vec![(Value(18), CandidateInput::StateVar(0))],
                const_lane_atoms: vec![],
                state_vars: vec![AnyHitStateVar {
                    init: RayInput::Const(0),
                    next: Value(19),
                    reg: Reg::V(0),
                }],
                cand_meta_loads: vec![],
            }),
            tlas_load: (0, 0),
            active_ray_mask: None,
            origin: [RayInput::Val(Value(1)); 3],
            t_min: None,
            dir: [RayInput::Val(Value(2)); 3],
            t_max: RayInput::Val(Value(3)),
            instance_mask: RayInput::Const(0xFF),
            ray_flags: RayInput::Const(flags),
            outputs: vec![RayOutputBinding {
                value: Value(11),
                output: RayOutput::AnyHitState(0),
                fallback: Some(Value(0)),
            }],
            completed_timeouts: vec![],
            post_roots: vec![],
            foreign_nodes: vec![],
            foreign_words: vec![],
            own_words: vec![],
            stack_stores: vec![],
            committed_meta_loads: vec![],
            dead_exit_masks: vec![],
            shared_entry: None,
        };

        let rq = RayQuery::allocate(&mut s, flags);
        let zero = s.m.i32(0);
        let one_f = s.m.i32(1.0f32.to_bits());
        let ten_f = s.m.i32(10.0f32.to_bits());
        let inputs = ResolvedRayInputs {
            rq,
            rq_opaque: None,
            tlas,
            active_ray: None,
            origin: [zero, zero, zero],
            t_min: None,
            dir: [one_f, zero, zero],
            t_max: ten_f,
            instance_mask: None,
            ray_flags: None,
            group_const_flags: flags,
            group_opaque_const_flags: 0,
            init_min_front_t: None,
            anyhit_inits: vec![zero],
            anyhit_entry_dxil: Some(anyhit_body),
            inactive: HashMap::new(),
            fallbacks: HashMap::new(),
        };

        let emitted = emit_ray_loop(&mut s, entry, exit, &rl, &inputs);
        let pending = emitted.pending_anyhit.expect("pending anyhit");
        let cb = pending
            .cand_check_blk
            .expect("cand_check_blk kept when SKIP_PROCEDURAL_PRIMITIVES is unset");
        assert_eq!(pending.latch_phis.len(), 1);
        let cand_t = emit_cand_input(&mut s, anyhit_body, rq, CandidateInput::RayT);
        let accept = s.m.cmp(anyhit_body, pred::NE, cand_t, zero);
        s.m.terminate(
            anyhit_body,
            Term::CondBr(accept, pending.do_commit_blk, pending.latch_blk),
        );
        s.m.set_phi(
            pending.latch_phis[0],
            vec![
                (pending.state_phis[0], cb),
                (cand_t, anyhit_body),
                (cand_t, pending.do_commit_blk),
            ],
        );
        s.m.set_phi(
            pending.state_phis[0],
            vec![
                (pending.init_vals[0], pending.start_blk),
                (pending.latch_phis[0], pending.latch_blk),
            ],
        );
        s.m.terminate(exit, Term::Ret);

        validate("procedural candidate check", s.finish());
    }

    #[test]
    fn two_pass_eligibility_and_dxil_valid() {
        let make_anyhit = |flags: RayInput, accept_first_hit: bool, with_state: bool| RayLoop {
            rq_group: 0,
            entry_block: 1,
            exit_block: 3,
            exit_pred: 1,
            skipped_blocks: vec![],
            template: RayTemplate::Bvh64,
            kind: RayLoopKind::AnyHit(AnyHitInfo {
                opacity_block: 1,
                entry_block: 2,
                tail_block: 2,
                body_blocks: vec![2],
                skipped_tail_insts: vec![],
                accept_mask: Value(20),
                accept_invert: false,
                accept_first_hit,
                inputs: vec![(Value(15), CandidateInput::RayT)],
                const_lane_atoms: vec![],
                state_vars: if with_state {
                    vec![AnyHitStateVar {
                        init: RayInput::Const(0),
                        next: Value(19),
                        reg: Reg::V(0),
                    }]
                } else {
                    vec![]
                },
                cand_meta_loads: vec![],
            }),
            tlas_load: (0, 0),
            active_ray_mask: None,
            origin: [RayInput::Val(Value(1)); 3],
            t_min: None,
            dir: [RayInput::Val(Value(2)); 3],
            t_max: RayInput::Val(Value(3)),
            instance_mask: RayInput::Const(0xFF),
            ray_flags: flags,
            outputs: vec![
                RayOutputBinding {
                    value: Value(10),
                    output: RayOutput::CommittedStatusTriNode,
                    fallback: Some(Value(0)),
                },
                RayOutputBinding {
                    value: Value(11),
                    output: RayOutput::CommittedRayT,
                    fallback: Some(Value(3)),
                },
                RayOutputBinding {
                    value: Value(12),
                    output: RayOutput::CommittedBary(0),
                    fallback: Some(Value(0)),
                },
                RayOutputBinding {
                    value: Value(13),
                    output: RayOutput::CommittedFrontFace,
                    fallback: Some(Value(0)),
                },
                RayOutputBinding {
                    value: Value(14),
                    output: RayOutput::CommittedInstanceIndex,
                    fallback: None,
                },
                RayOutputBinding {
                    value: Value(16),
                    output: RayOutput::CommittedObjectToWorld(0, 0),
                    fallback: None,
                },
            ],
            completed_timeouts: vec![],
            post_roots: vec![],
            foreign_nodes: vec![],
            foreign_words: vec![],
            own_words: vec![],
            stack_stores: vec![],
            committed_meta_loads: vec![],
            dead_exit_masks: vec![],
            shared_entry: None,
        };

        let eligible = make_anyhit(
            RayInput::Const(
                ray_flag::CULL_BACK_FACING_TRIANGLES | ray_flag::SKIP_PROCEDURAL_PRIMITIVES,
            ),
            false,
            false,
        );
        assert!(is_two_pass_eligible(&eligible));
        assert!(is_two_pass_eligible(&make_anyhit(
            RayInput::Const(ray_flag::NONE),
            false,
            false
        )));
        assert!(!is_two_pass_eligible(&make_anyhit(
            RayInput::Const(ray_flag::FORCE_NON_OPAQUE),
            false,
            false
        )));
        assert!(!is_two_pass_eligible(&make_anyhit(
            RayInput::Const(ray_flag::FORCE_OPAQUE),
            false,
            false
        )));
        assert!(!is_two_pass_eligible(&make_anyhit(
            RayInput::Const(ray_flag::CULL_OPAQUE),
            false,
            false
        )));
        assert!(!is_two_pass_eligible(&make_anyhit(
            RayInput::Const(ray_flag::CULL_NON_OPAQUE),
            false,
            false
        )));
        assert!(!is_two_pass_eligible(&make_anyhit(
            RayInput::Const(ray_flag::NONE),
            true,
            false
        )));
        assert!(!is_two_pass_eligible(&make_anyhit(
            RayInput::Const(ray_flag::NONE),
            false,
            true
        )));
        assert!(!is_two_pass_eligible(&make_anyhit(
            RayInput::Val(Value(99)),
            false,
            false
        )));

        let mut s = Shader::new(false);
        s.threads = Some([8, 8, 1]);
        let entry = s.entry;
        let anyhit_body = s.m.new_block();
        let exit = s.m.new_block();
        let tlas = s.root_srv_handle(crate::emit::SLOT_TLAS_0);

        let base_flags =
            ray_flag::CULL_BACK_FACING_TRIANGLES | ray_flag::SKIP_PROCEDURAL_PRIMITIVES;
        let q1_flags = base_flags | ray_flag::CULL_NON_OPAQUE;
        let q2_flags = base_flags | ray_flag::CULL_OPAQUE;
        let q1 = RayQuery::allocate(&mut s, q1_flags);
        let q2 = RayQuery::allocate(&mut s, q2_flags);

        let zero = s.m.i32(0);
        let one_f = s.m.i32(1.0f32.to_bits());
        let ten_f = s.m.i32(10.0f32.to_bits());
        let mut fallbacks = HashMap::new();
        fallbacks.insert(Value(0), zero);
        fallbacks.insert(Value(3), ten_f);

        let inputs = ResolvedRayInputs {
            rq: q2,
            rq_opaque: Some(q1),
            tlas,
            active_ray: Some(s.m.bool(true)),
            origin: [zero, zero, zero],
            t_min: None,
            dir: [one_f, zero, zero],
            t_max: ten_f,
            instance_mask: None,
            ray_flags: None,
            group_const_flags: q2_flags,
            group_opaque_const_flags: q1_flags,
            init_min_front_t: None,
            anyhit_inits: vec![],
            anyhit_entry_dxil: Some(anyhit_body),
            inactive: HashMap::new(),
            fallbacks,
        };

        let emitted = emit_ray_loop(&mut s, entry, exit, &eligible, &inputs);
        let pending = emitted.pending_anyhit.expect("pending anyhit");
        assert!(pending.cand_check_blk.is_none());
        let cand_t = emit_cand_input(&mut s, anyhit_body, q2, CandidateInput::RayT);
        let accept = s.m.cmp(anyhit_body, pred::NE, cand_t, zero);
        s.m.terminate(
            anyhit_body,
            Term::CondBr(accept, pending.do_commit_blk, pending.latch_blk),
        );
        s.m.terminate(exit, Term::Ret);

        validate("two-pass AnyHit", s.finish());
    }

    #[test]
    fn coalesce_ray_query_groups_ignores_pre_loop_bypass_and_separates_two_pass() {
        use crate::ir::Block;
        // CFG:
        //   0 (entry) -> 1 (L1) -> 2 (branch)
        //   2 -> 3 (L2) -> 4 (join, reads L2 committed meta) -> 5 (end)
        //   2 -> 4 (pre-loop bypass around L2!)
        let blocks = vec![
            Block {
                offset: 0,
                preds: vec![],
                phis: vec![],
                insts: vec![],
                exit: Exit::Jump(1),
            },
            Block {
                offset: 4,
                preds: vec![0],
                phis: vec![],
                insts: vec![],
                exit: Exit::Jump(2),
            },
            Block {
                offset: 8,
                preds: vec![1],
                phis: vec![],
                insts: vec![],
                exit: Exit::Branch {
                    taken: 3,
                    not_taken: 4,
                },
            },
            Block {
                offset: 12,
                preds: vec![2],
                phis: vec![],
                insts: vec![],
                exit: Exit::Jump(4),
            },
            Block {
                offset: 16,
                preds: vec![2, 3],
                phis: vec![],
                insts: vec![],
                exit: Exit::Jump(5),
            },
            Block {
                offset: 20,
                preds: vec![4],
                phis: vec![],
                insts: vec![],
                exit: Exit::End,
            },
        ];
        let prog = Program {
            wave64: false,
            vgprs: 32,
            blocks,
            inputs: vec![],
        };
        let st = crate::structure::structure(&prog).unwrap();
        let res =
            crate::resource::track(&prog, &[], crate::native::HwStage::Cs, Some(&st)).unwrap();
        let scalar = HashMap::new();
        let analyzer = Analyzer::new(&prog, &st, &res, &scalar);

        let make_loop = |rq_group: usize,
                         entry_block: usize,
                         exit_block: usize,
                         kind: RayLoopKind,
                         meta: Vec<(Site, RayMetaKind)>| RayLoop {
            rq_group,
            entry_block,
            exit_block,
            exit_pred: entry_block,
            skipped_blocks: vec![],
            template: RayTemplate::Bvh64,
            kind,
            tlas_load: (0, 0),
            active_ray_mask: None,
            origin: [RayInput::Const(0); 3],
            t_min: None,
            dir: [RayInput::Const(0); 3],
            t_max: RayInput::Const(0),
            instance_mask: RayInput::Const(0xFF),
            ray_flags: RayInput::Const(ray_flag::SKIP_PROCEDURAL_PRIMITIVES),
            outputs: vec![],
            completed_timeouts: vec![],
            post_roots: vec![],
            foreign_nodes: vec![],
            foreign_words: vec![],
            own_words: vec![],
            stack_stores: vec![],
            committed_meta_loads: meta,
            dead_exit_masks: vec![],
            shared_entry: None,
        };

        // Two OpaqueOnly loops separated by a pre-loop bypass around L2:
        // L2's committed meta load at block 4 must NOT leak backward past the bypass into L1!
        let mut loops_bypass = vec![
            make_loop(0, 1, 2, RayLoopKind::OpaqueOnly, vec![]),
            make_loop(
                1,
                3,
                4,
                RayLoopKind::OpaqueOnly,
                vec![((4, 0), RayMetaKind::PrimitiveIndex)],
            ),
        ];
        analyzer.coalesce_ray_query_groups(&mut loops_bypass);
        assert_eq!(
            loops_bypass[0].rq_group, loops_bypass[1].rq_group,
            "pre-loop bypass must not create spurious interference between L1 and L2"
        );

        // Two-pass-eligible AnyHit loop must NOT coalesce with a non-two-pass OpaqueOnly loop
        // even when both share identical constant flags and do not interfere.
        let ah_two_pass = RayLoopKind::AnyHit(AnyHitInfo {
            opacity_block: 3,
            entry_block: 3,
            tail_block: 3,
            body_blocks: vec![],
            skipped_tail_insts: vec![],
            accept_mask: Value(1),
            accept_invert: false,
            accept_first_hit: false,
            inputs: vec![],
            const_lane_atoms: vec![],
            state_vars: vec![],
            cand_meta_loads: vec![],
        });
        let mut loops_mixed = vec![
            make_loop(0, 1, 2, RayLoopKind::OpaqueOnly, vec![]),
            make_loop(
                1,
                3,
                4,
                ah_two_pass,
                vec![((4, 0), RayMetaKind::PrimitiveIndex)],
            ),
        ];
        analyzer.coalesce_ray_query_groups(&mut loops_mixed);
        assert_ne!(
            loops_mixed[0].rq_group, loops_mixed[1].rq_group,
            "two-pass group must not coalesce with non-two-pass group"
        );
    }

    #[test]
    fn forward_phi_closure_excludes_anyhit_set_from_state_vars() {
        use crate::ir::{Block, Phi};

        // Decode real GFX10 instructions for `v_mov_b32` with literal/reg operands.
        let decode_one = |words: &[u32]| {
            let mut bytes = Vec::with_capacity((words.len() + 1) * 4);
            for &w in words {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
            bytes.extend_from_slice(&0xBF81_0000u32.to_le_bytes()); // s_endpgm
            let list = crate::gfx10::decode(&bytes).expect("valid GFX10 inst");
            assert_eq!(list.len(), 2);
            let m = list.into_iter().next().unwrap();
            let fields = m.fields(false);
            (m, fields)
        };
        let make_inst = |words: &[u32], reads: Vec<(Reg, Value)>, writes: Vec<(Reg, Value)>| {
            let (machine, fields) = decode_one(words);
            Inst {
                machine,
                fields,
                reads,
                writes,
            }
        };

        // CFG:
        //   0 (pre-loop): v10 = 10000.0f (min_t init), v11 = 0 (dead local temp init)
        //   1 (loop entry): phi_min_t (v10) = phi(v10_init, v10_commit),
        //                   phi_tmp   (v11) = phi(v11_init, v11_commit)
        //   2 (anyhit_set): v_mov_b32 v10, v11 (inside anyhit_set, copies dead temp into min_t),
        //                   v_mov_b32 v11, 0   (updates dead local temp)
        //   3 (commit_block, in nodes \ anyhit_set): merges (1, 2) -> back-edge to 1, exit to 4
        //   4 (exit)
        // Without excluding `anyhit_set` in `forward_phi_closure`, tracing forward from `phi_tmp`
        // enters block 2, follows `v_mov_b32 v10, v11` to `v10_next`, exits to block 3's `v10_commit`
        // PHI and block 1's `phi_min_t`, polluting `phi_tmp`'s `scaff_vals` with `phi_min_t`!
        let min_t_bits = 10_000.0f32.to_bits();
        let v10_init = Value(0);
        let v11_init = Value(1);
        let phi_min_t = Value(2);
        let phi_tmp = Value(3);
        let v10_next = Value(4);
        let v11_next = Value(5);
        let v10_commit = Value(6);
        let v11_commit = Value(7);

        // VOP1 `v_mov_b32 vdst, src0`: 0x7E00_0200 | (vdst << 17) | (1 << 9) | src0
        // src0 = 0xFF (literal) for v10 = 10000.0f, src0 = 0x80 (inline 0) for v11 = 0,
        // src0 = 0x10B (v11) for `v_mov_b32 v10, v11`.
        let inst_init_min_t = make_inst(
            &[0x7E00_02FF | (10 << 17), min_t_bits],
            vec![],
            vec![(Reg::V(10), v10_init)],
        );
        let inst_init_tmp = make_inst(
            &[0x7E00_0280 | (11 << 17)],
            vec![],
            vec![(Reg::V(11), v11_init)],
        );
        let inst_ah_copy_to_min_t = make_inst(
            &[0x7E00_030B | (10 << 17)],
            vec![(Reg::V(11), phi_tmp)],
            vec![(Reg::V(10), v10_next)],
        );
        let inst_ah_write_tmp = make_inst(
            &[0x7E00_0280 | (11 << 17)],
            vec![],
            vec![(Reg::V(11), v11_next)],
        );

        let blocks = vec![
            Block {
                offset: 0,
                preds: vec![],
                phis: vec![],
                insts: vec![inst_init_min_t, inst_init_tmp],
                exit: Exit::Jump(1),
            },
            Block {
                offset: 12,
                preds: vec![0, 3],
                phis: vec![
                    Phi {
                        reg: Reg::V(10),
                        value: phi_min_t,
                        args: vec![v10_init, v10_commit],
                    },
                    Phi {
                        reg: Reg::V(11),
                        value: phi_tmp,
                        args: vec![v11_init, v11_commit],
                    },
                ],
                insts: vec![],
                exit: Exit::Branch {
                    taken: 2,
                    not_taken: 3,
                },
            },
            Block {
                offset: 16,
                preds: vec![1],
                phis: vec![],
                insts: vec![inst_ah_copy_to_min_t, inst_ah_write_tmp],
                exit: Exit::Jump(3),
            },
            Block {
                offset: 24,
                preds: vec![1, 2],
                phis: vec![
                    Phi {
                        reg: Reg::V(10),
                        value: v10_commit,
                        args: vec![phi_min_t, v10_next],
                    },
                    Phi {
                        reg: Reg::V(11),
                        value: v11_commit,
                        args: vec![phi_tmp, v11_next],
                    },
                ],
                insts: vec![],
                exit: Exit::Branch {
                    taken: 1,
                    not_taken: 4,
                },
            },
            Block {
                offset: 28,
                preds: vec![3],
                phis: vec![],
                insts: vec![],
                exit: Exit::End,
            },
        ];
        let prog = Program {
            wave64: false,
            vgprs: 32,
            blocks,
            inputs: vec![],
        };
        let st = crate::structure::structure(&prog).unwrap();
        let res =
            crate::resource::track(&prog, &[], crate::native::HwStage::Cs, Some(&st)).unwrap();
        let scalar = HashMap::new();
        let analyzer = Analyzer::new(&prog, &st, &res, &scalar);

        let nodes: HashSet<usize> = [1, 2, 3].into_iter().collect();
        let anyhit_set: HashSet<usize> = [2].into_iter().collect();

        // Confirm `forward_phi_closure` with `exclude = None` would have crossed block 2 into `phi_min_t`,
        // while `exclude = Some(&anyhit_set)` stays strictly within `nodes \ anyhit_set`.
        let leaked = analyzer.forward_phi_closure(phi_tmp, &nodes, None);
        assert!(leaked.contains(&phi_min_t));
        let clean = analyzer.forward_phi_closure(phi_tmp, &nodes, Some(&anyhit_set));
        assert!(!clean.contains(&phi_min_t));
        assert!(!clean.contains(&v10_commit));

        // Verify `match_anyhit_state_var` for the dead temp does NOT capture `phi_min_t` or `v10_commit`,
        // and `phi_min_t` keeps its real `init = 10000.0f` cleanly separated.
        let (tmp_init, tmp_next, tmp_scaff) = analyzer
            .match_anyhit_state_var(&prog.blocks[1].phis[1], &nodes, 1, &anyhit_set, 2)
            .expect("tmp matches state var shape");
        assert_eq!(tmp_init, RayInput::Val(v11_init));
        assert_eq!(analyzer.eval_const(v11_init, 0), Some(0));
        assert_eq!(tmp_next, v11_next);
        assert!(tmp_scaff.contains(&phi_tmp));
        assert!(tmp_scaff.contains(&v11_commit));
        assert!(
            !tmp_scaff.contains(&phi_min_t) && !tmp_scaff.contains(&v10_commit),
            "dead local temp inside anyhit_set must not pollute min_t scaffolding values: {tmp_scaff:?}"
        );

        let (min_init, min_next, min_scaff) = analyzer
            .match_anyhit_state_var(&prog.blocks[1].phis[0], &nodes, 1, &anyhit_set, 2)
            .expect("min_t matches state var shape");
        assert_eq!(min_init, RayInput::Val(v10_init));
        assert_eq!(analyzer.eval_const(v10_init, 0), Some(min_t_bits));
        assert_eq!(min_next, v10_next);
        assert!(min_scaff.contains(&phi_min_t));
        assert!(min_scaff.contains(&v10_commit));
        assert!(!min_scaff.contains(&phi_tmp));
    }
}
