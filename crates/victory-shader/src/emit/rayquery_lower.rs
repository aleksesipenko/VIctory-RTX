//! Adapted from maren-halv/VIctory-DXR @ cd87189 (GPL-3.0).
//! Connect recognized traversal regions to the per-lane IR lowering.
use super::super::ray_query::RayQuery;
use super::super::rayquery_lift::{
    self as lift, CandidateInput, PendingAnyHit, RayInput, RayLoop, RayLoopKind, RayMetaKind,
    RayMetaLoad, RayOutput, ResolvedRayInputs,
};
use super::*;
/// Port note (Dastano/foxhound): VIctory-RTX lowers console wave64 programs
/// on 32-lane hosts in its "paired" form (#854, its 16bfabd: two console
/// lanes per host thread) and lifts those with one query per virtual lane.
/// This tree has no paired form (its wave64 programs on 32-lane hosts take
/// the exchange / half-wave forms), so the paired branches stay off: the
/// recognizer's non-paired policy applies to every program. Here a console
/// lane is a host thread of its own, so each lane's query is its thread's:
/// the isolation the paired form needs two queries per thread for holds by
/// construction (`rayquery_wave64_tests.rs`, all 64 lanes on the card). A
/// wave-wide branch around the trace stays refused (`widened`), as do the
/// counted and inactive-lane forms that only the paired lowering has.
/// In the title (1.0.2.1) 46 lifted programs are wave32 groups of 32. Its 9
/// wave64 trace programs were refused by the recognizer itself (no peel for
/// wave64, so their Bvh64 loops write EXEC before the first intersection),
/// in VIctory-RTX as well; the root-dispatch peel now takes a wave64 group of
/// up to 64 (one console wave, `initial::prefix`), and one of them
/// (`CS_CollisionRaytraced`) lifts (DXR-PORT.md, "Wave64 root dispatch").
struct Unpaired;
impl Unpaired {
    const fn get(&self) -> bool {
        false
    }
}
const PAIRED: Unpaired = Unpaired;

thread_local! {
    /// `VICTORY_WAVE_WHY=1`: the program the RayQuery lines of this thread are about
    /// (`hash=<16 hex> wave64=.. group=..`), set by `emit` before it lowers a trace program.
    static RT_LABEL: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

/// See [`RT_LABEL`].
pub(in crate::emit) fn set_rt_label(label: String) {
    RT_LABEL.with(|l| *l.borrow_mut() = label);
}

thread_local! {
    /// The machine offsets of the loads of a structure's root word (`global_load_dword` of the
    /// top level's header dword 12) that a root-dispatch peel proved, in the program this
    /// thread lowers ([`set_root_loads`]).
    static ROOT_LOADS: std::cell::RefCell<Vec<(usize, u32)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The root-word loads of the program about to be lowered (none: `Vec::new()`).
///
/// A peeled traversal keeps the title's gate "the root word is positive" in front of its ray
/// query. The word lies in the structure's header in title memory, which only the title's
/// builder programs write; with hardware ray tracing alone they do not run, the word reads 0
/// and no query was ever started (run r219: every ray of the screen-probe trace ended as a
/// miss behind the loops). While the host says the title's structures are not built
/// (`USER_BVH_EMPTY`; [`crate::emit::root_word_given`]) such a load gives 1: the query then runs on the structure the host
/// bound, an empty one where the title has none.
///
/// Each load with the word it gives then: 1 for the per-lane form (`global_load_dword`, only
/// compared with 0), [`SHARED_ROOT`] for the scalar form of a traversal that shares one top
/// level per wave (`s_load_dword`), whose entry guard also asks for a box node.
pub(in crate::emit) fn set_root_loads(offsets: Vec<(usize, u32)>) {
    ROOT_LOADS.with(|l| *l.borrow_mut() = offsets);
}

/// The word a scalar root load gives while the title's structures are not built: positive,
/// a box node (bit 2) and no instance (bit 1), as `ir::SharedRayEntry`'s guard asks before
/// it lets a wave onto the ray query.
pub(in crate::emit) const SHARED_ROOT: u32 = 5;

pub(in crate::emit) fn root_load(offset: usize) -> Option<u32> {
    ROOT_LOADS.with(|l| l.borrow().iter().find(|r| r.0 == offset).map(|r| r.1))
}

pub(in crate::emit) fn rt_label() -> String {
    RT_LABEL.with(|l| l.borrow().clone())
}


#[derive(Default)]
pub(super) struct LiftPlan {
    loops: Vec<RayLoop>,
    pub(super) entries: HashMap<usize, usize>,
    pub(super) skipped: HashSet<usize>,
    pub(super) meta: HashMap<Site, RayMetaLoad>,
    pub(super) skip_insts: HashSet<Site>,
    pub(super) anyhit_tails: HashMap<usize, usize>,
    pub(super) dead_lds: bool,
    guest_metadata_fallback: bool,
    pub(super) dead_exit_masks: HashSet<(usize, Value)>,
    inactive: HashMap<Value, Value>,
    timeouts: HashMap<Site, usize>,
    pub(super) counted_pair: bool,
    /// A loop needs its `stack_stores` removed and the plan cannot remove them.
    stack_refused: bool,
    /// The first guard block of each shared-form version, where the plan lifts several: the
    /// test there also asks the host's word "the title's structures are not built"
    /// (`Lower::flag_guard`), so that every version of the program decides alike.
    pub(super) flag_guards: HashSet<usize>,
}

impl LiftPlan {
    pub(super) fn software(counted_pair: bool) -> Self {
        Self {
            counted_pair,
            ..Self::default()
        }
    }

    pub(super) fn recognize(x: &Parts, counted: bool) -> Self {
        if x.res.bvh.is_empty() {
            return Self::software(PAIRED.get() && counted);
        }
        let scalar = x.res.scalar.iter().copied().collect();
        // (what `shared_root` notes is read per header block: nothing of another program)
        lift::shared::forget_root_loads();
        let loops = lift::find_ray_loops(x.p, x.st, x.res, &scalar, true);
        let mut all = Self::admit(x, loops, counted);
        if all.stack_refused {
            // (the loops that needed their stack sentinel stores removed left out)
            let loops = lift::find_ray_loops(x.p, x.st, x.res, &scalar, false);
            all = Self::admit(x, loops, counted);
        }
        // Several shared-form versions (`entry::peel`), each traversal taken on its own. Each
        // lift alone leaves what the rest of the program reads as the software traversal
        // did; what they share is the LDS stack, which `dead_bvh_lds_writes` settles: a
        // traversal left in software must not come after a lifted one, so the last ones are
        // tried, as many as go.
        let shared = ROOT_LOADS.with(|l| l.borrow().iter().any(|r| r.1 == SHARED_ROOT));
        let found = if shared { lift::isolated_ray_loop_set(x.p, x.st, x.res, &scalar) } else { Vec::new() };
        // (the traversals taken with nothing else lifted: what the others rest on)
        let alone: Vec<usize> = found.iter().filter(|e| !e.1).map(|e| e.0.entry_block).collect();
        let set: Vec<(RayLoop, bool)> = found
            .into_iter()
            .filter(|(r, _)| {
                r.shared_entry
                    .is_some_and(|(guard, pre)| guard.fast_edges(x.p, pre, r.entry_block).is_some())
                    // (a timeout test rewritten for one traversal is proven for that one alone)
                    && r.completed_timeouts.is_empty()
            })
            .collect();
        if shared && std::env::var_os("VICTORY_WAVE_WHY").is_some() {
            let list: Vec<String> = set
                .iter()
                .map(|(r, rests)| format!("B{}@{:#x}{}", r.entry_block, x.p.blocks[r.entry_block].offset, if *rests { " (with the others)" } else { "" }))
                .collect();
            eprintln!("RayQuery shared versions taken each on its own: [{}] [{}]", list.join(", "), rt_label());
        }
        for first in 0..set.len().saturating_sub(1) {
            let whole = alone
                .iter()
                .all(|h| set[first..].iter().any(|(r, _)| r.entry_block == *h));
            let mut loops: Vec<RayLoop> = set[first..]
                .iter()
                .filter(|(_, rests)| whole || !rests)
                .map(|(r, _)| r.clone())
                .collect();
            if loops.len() < 2 {
                break;
            }
            for (k, r) in loops.iter_mut().enumerate() {
                r.rq_group = k;
            }
            let candidate = Self::admit_impl(x, loops, counted, true);
            // (more than the joint analysis took, which knows no version's software copy)
            if candidate.entries.len() > all.entries.len() {
                return candidate;
            }
        }
        if !all.entries.is_empty() {
            return all;
        }
        let mut plan = all;
        lift::isolated_ray_loops(x.p, x.st, x.res, &scalar, |region| {
            let candidate = Self::admit_impl(x, region, counted, true);
            if candidate.entries.is_empty() {
                return false;
            }
            plan = candidate;
            true
        });
        if plan.entries.is_empty() && plan.loops.is_empty() && std::env::var_os("VICTORY_WAVE_WHY").is_some() {
            eprintln!("RayQuery not lifted: software traversal kept [{}]", rt_label());
        }
        plan
    }

    fn admit(x: &Parts, loops: Vec<RayLoop>, counted: bool) -> Self {
        Self::admit_impl(x, loops, counted, false)
    }
    fn admit_impl(x: &Parts, loops: Vec<RayLoop>, counted: bool, isolated: bool) -> Self {
        // #854. A retained guest AnyHit CFG cannot be entered independently by
        // both virtual lanes. A wave-wide outer branch can also bring an inactive
        // lane to a trace. Keep the complete paired software program in these
        // cases, before substituting metadata, LDS writes or loop tails.
        let mut fast_edges = Vec::new();
        // Several shared-form versions. One alone is safe by exclusion: a wave that runs its
        // software copy never ran the lifted one (`dead_bvh_lds_writes`). With several, a wave
        // could lift an early traversal (its stack stores removed) and run a later one's
        // software copy, whose stack reads nothing here proves blind to those stores. So
        // every guard must decide alike: each tests a root word that is a proven load
        // (`shared_root`), which gives `SHARED_ROOT` while the host says the title's
        // structures are not built (`Lower::memory_smem`): positive, a box, no instance; the
        // work test then holds too (`shared::root_alone_decides`); and while the host does
        // not say so, the first test of every guard fails (`flag_guards`). A dispatch has one
        // such word: its waves lift every version or none.
        let several = loops.iter().filter(|r| r.shared_entry.is_some()).count() > 1;
        let mut flag_guards = HashSet::new();
        for r in &loops {
            let Some((guard, pre)) = r.shared_entry else {
                continue;
            };
            let Some(edges) = guard.fast_edges(x.p, pre, r.entry_block) else {
                return Self::software(PAIRED.get() && counted);
            };
            if several {
                let first = edges[3].0;
                let scc = x.p.blocks[first].insts[0].write(Reg::Scc);
                let alike = crate::emit::root_word_given()
                    && !guard.require_full_work
                    && lift::shared::root_alone_decides(r.entry_block)
                        .is_some_and(|at| root_load(at) == Some(SHARED_ROOT))
                    && matches!(x.st.exits[first], LaneExit::Branch { when, .. }
                        if matches!(x.st.bools.support(when)[..], [crate::structure::Atom::Uniform(v)] if Some(v) == scc));
                if !alike {
                    if std::env::var_os("VICTORY_WAVE_WHY").is_some() {
                        eprintln!(
                            "RayQuery declined: several shared versions whose guards may decide differently (loop B{}) [{}]",
                            r.entry_block,
                            rt_label()
                        );
                    }
                    return Self::software(PAIRED.get() && counted);
                }
                flag_guards.insert(first);
            }
            for (b, next) in edges {
                let uniform = match x.st.exits[b] {
                    LaneExit::Jump(s) => s == next,
                    LaneExit::Branch { when, .. } => {
                        x.st.bools
                            .support(when)
                            .iter()
                            .all(|atom| matches!(atom, crate::structure::Atom::Uniform(_)))
                    }
                    _ => false,
                };
                if !uniform {
                    return Self::software(PAIRED.get() && counted);
                }
                fast_edges.push((b, next));
            }
        }
        let paired = PAIRED.get();
        // A branch the whole wave takes together could bring a lane whose EXEC bit is off to a
        // lifted trace. Exempt: a loop branch each host wave of a console wave64 takes
        // together (`structure_wide_host`, the WAVE-LOOPS form) in a loop that encloses no
        // trace: its masked lanes stay in that loop and reach none, and leave it with the rest.
        let widened = x.st.wide.iter().any(|&b| {
            !loops
                .iter()
                .any(|r| r.entry_block == b || r.skipped_blocks.contains(&b))
                && !(x.st.host_wide.contains(&b) && !encloses_trace(x.p, b, &loops))
        });
        let mut inactive = HashMap::new();
        if (widened && !paired)
            || paired
                && loops
                    .iter()
                    .any(|r| !paired_safe(x, r, widened, &mut inactive))
        {
            if !loops.is_empty() && std::env::var_os("VICTORY_WAVE_WHY").is_some() {
                eprintln!(
                    "Wave64: preserving software traversal and its guest EXEC/AnyHit control flow [{}]", rt_label()
                );
            }
            return Self::software(paired && counted);
        }
        // A shared guest metadata path after a software traversal must keep
        // reading the guest BVH. A previous hardware query can still be valid.
        // (isolated: one traversal, or several each taken on its own, `recognize`)
        let kept: Vec<bool> = loops
            .iter()
            .map(|r| {
                isolated
                    && !paired
                    && !every_entry_lane_traces(x, r)
                    && inactive_outputs(x, r).is_some_and(|values| {
                        inactive.extend(values);
                        true
                    })
            })
            .collect();
        let kept_inactive = kept.first().copied().unwrap_or(false);
        let guest_fallback = isolated && loops.iter().any(|r| !r.committed_meta_loads.is_empty());
        if loops.iter().zip(&kept).any(|(r, &kept)| {
            r.outputs
                .iter()
                .any(|o| o.output == RayOutput::CompletedWatchdog)
                && !every_entry_lane_traces(x, r)
                && !kept
        }) {
            if std::env::var_os("VICTORY_WAVE_WHY").is_some() {
                eprintln!("RayQuery declined: a step count is hidden in a loop not every entering lane traces [{}]", rt_label());
            }
            return Self::software(paired && counted);
        }
        if loops.iter().any(|r| {
            !r.completed_timeouts.is_empty()
                && !(isolated
                    && loops.len() == 1
                    && (every_entry_lane_traces(x, r) || kept_inactive))
        }) {
            if std::env::var_os("VICTORY_WAVE_WHY").is_some() {
                eprintln!("RayQuery declined: a watchdog timeout outside an isolated loop every entering lane traces [{}]", rt_label());
            }
            return Self::software(paired && counted);
        }
        if guest_fallback
            && loops
                .iter()
                .zip(&kept)
                .any(|(r, &kept)| !r.committed_meta_loads.is_empty() && !isolated_metadata_safe(x, r, kept))
        {
            if std::env::var_os("VICTORY_WAVE_WHY").is_some() {
                eprintln!("RayQuery declined: the isolated loop's metadata path is not safe [{}]", rt_label());
            }
            return Self::software(PAIRED.get() && counted);
        }
        if !guest_fallback
            && loops.iter().any(|rl| !rl.committed_meta_loads.is_empty())
            && x.res.bvh.iter().any(|&((b, _), _)| {
                !loops
                    .iter()
                    .any(|rl| rl.entry_block == b || rl.skipped_blocks.contains(&b))
            })
        {
            if std::env::var_os("VICTORY_WAVE_WHY").is_some() {
                eprintln!("RayQuery declined: guest and hardware traversal may share metadata [{}]", rt_label());
            }

            return Self::software(PAIRED.get() && counted);
        }
        // One console wave in the group. A wave64 group of up to 64 threads is one: it runs on
        // a 32-lane host as two host waves, but the guest's LDS order is the console wave's
        // program order (all 64 lanes in step), which is what the ordering proof below
        // reasons about; a store it removes is one the other host half could only have seen
        // out of that order.
        let single_wave = matches!(x.native.io, StageIo::Cs(cs)
            if cs.threads.iter().product::<u32>()
                <= if PAIRED.get() || x.p.wave64 { 64 } else { 32 });
        // Once a whole-wave outer branch has permanently bypassed this
        // non-reentrant version, its sibling's private traversal is disjoint.
        if isolated
            && single_wave
            && !fast_edges.is_empty()
            && let [r] = loops.as_slice()
        {
            let mut before = HashSet::new();
            let mut work = vec![r.entry_block];
            while let Some(b) = work.pop() {
                if before.insert(b) {
                    work.extend(&x.p.blocks[b].preds);
                }
            }
            let mut after = HashSet::new();
            let mut work = vec![r.exit_block];
            while let Some(b) = work.pop() {
                if after.insert(b) {
                    work.extend(x.p.blocks[b].exit.successors());
                }
            }
            for &b in &before {
                if after.contains(&b)
                    || r.skipped_blocks.contains(&b)
                    || matches!(&r.kind, RayLoopKind::AnyHit(ah) if ah.body_blocks.contains(&b))
                    || b == r.entry_block
                    || fast_edges.iter().any(|(p, _)| *p == b)
                {
                    continue;
                }
                let LaneExit::Branch {
                    when,
                    taken,
                    not_taken,
                } = x.st.exits[b]
                else {
                    continue;
                };
                if before.contains(&taken) != before.contains(&not_taken)
                    && x.st.bools.uniform_on(when, x.st.reach[b])
                {
                    fast_edges.push((
                        b,
                        if before.contains(&taken) {
                            taken
                        } else {
                            not_taken
                        },
                    ));
                }
            }
        }
        let mut plan = Self::new(x.p, loops, single_wave, &fast_edges, several);
        if !plan.entries.is_empty() {
            plan.flag_guards = flag_guards;
        }
        plan.counted_pair = PAIRED.get() && counted;
        plan.guest_metadata_fallback = guest_fallback;
        plan.inactive = inactive;
        plan
    }

    fn new(
        p: &Program,
        loops: Vec<RayLoop>,
        single_wave: bool,
        fast_edges: &[(usize, usize)],
        alike: bool,
    ) -> Self {
        let mut plan = Self::default();
        for (idx, rl) in loops.iter().enumerate() {
            plan.entries.insert(rl.entry_block, idx);
            plan.dead_exit_masks
                .extend(rl.dead_exit_masks.iter().map(|&phi| (rl.exit_pred, phi)));
            plan.timeouts
                .extend(rl.completed_timeouts.iter().map(|&s| (s, rl.rq_group)));
            plan.skipped.extend(&rl.skipped_blocks);
            for &(site, kind) in &rl.committed_meta_loads {
                plan.meta.insert(
                    site,
                    RayMetaLoad {
                        loop_idx: rl.rq_group,
                        candidate: false,
                        kind,
                    },
                );
            }
            if let RayLoopKind::AnyHit(ah) = &rl.kind {
                plan.anyhit_tails.insert(ah.tail_block, idx);
                plan.skip_insts
                    .extend(ah.skipped_tail_insts.iter().map(|i| (ah.tail_block, *i)));
                for &(site, kind) in &ah.cand_meta_loads {
                    plan.meta.insert(
                        site,
                        RayMetaLoad {
                            loop_idx: rl.rq_group,
                            candidate: true,
                            kind,
                        },
                    );
                }
            }
        }
        match dead_bvh_lds_writes(p, &plan.entries, &plan.skipped, single_wave, fast_edges, alike) {
            Ok(Some(dead)) => {
                plan.dead_lds = true;
                plan.skip_insts.extend(dead);
            }
            Ok(None) => {}
            Err(op) => {
                if std::env::var_os("VICTORY_WAVE_WHY").is_some() {
                    eprintln!("RayQuery declined: observable LDS operation {op} [{}]", rt_label());
                }
                return Self {
                    stack_refused: loops.iter().any(|r| !r.stack_stores.is_empty()),
                    ..Self::default()
                };
            }
        }
        // A live-out taken as "any value" because it only addresses LDS stores (a later
        // traversal's stack sentinel) needs those stores gone: no LDS reader may be left.
        let kept: Vec<Site> = loops
            .iter()
            .flat_map(|r| r.stack_stores.iter().copied())
            .filter(|s| !plan.skip_insts.contains(s))
            .collect();
        if !kept.is_empty() {
            if std::env::var_os("VICTORY_WAVE_WHY").is_some() {
                eprintln!(
                    "RayQuery declined: {} stack store(s) a lifted live-out addresses stay (an LDS reader is left) [{}]",
                    kept.len(),
                    rt_label()
                );
            }
            return Self {
                stack_refused: true,
                ..Self::default()
            };
        }
        if std::env::var_os("VICTORY_WAVE_WHY").is_some() && loops.iter().any(|r| !r.stack_stores.is_empty()) {
            eprintln!(
                "RayQuery: {} stack sentinel store(s) removed with the lifted traversals [{}]",
                loops.iter().map(|r| r.stack_stores.len()).sum::<usize>(),
                rt_label()
            );
        }
        plan.loops = loops;
        plan
    }

    pub(super) fn report_emitted(&self, dxil: &[u8]) {
        if self.loops.is_empty() || std::env::var_os("VICTORY_WAVE_WHY").is_none() {
            return;
        }
        let mut kinds = [0; 3];
        for region in &self.loops {
            kinds[match region.kind {
                RayLoopKind::OpaqueOnly => 0,
                RayLoopKind::FrontBackTrack { .. } => 1,
                RayLoopKind::AnyHit(_) => 2,
            }] += 1;
        }
        eprintln!(
            "RayQuery emitted opaque/front-back/AnyHit={kinds:?} dxil={} [{}]",
            blake3::hash(dxil),
            rt_label()
        );
    }

    /// The guest blocks of the lifted traversals: headers, removed scaffolding, AnyHit bodies.
    pub(super) fn blocks(&self) -> HashSet<usize> {
        let mut out: HashSet<usize> = self.entries.keys().copied().collect();
        out.extend(&self.skipped);
        for r in &self.loops {
            if let RayLoopKind::AnyHit(ah) = &r.kind {
                out.extend(&ah.body_blocks);
            }
        }
        out
    }

    pub(super) fn removed(&self, b: usize) -> bool {
        self.entries.contains_key(&b) || self.skipped.contains(&b)
    }
}

/// The loops through block `w` (the blocks on a cycle with it) hold a block of a lifted
/// traversal; also true for a `w` on no cycle (not a loop branch: its arms are not known here).
fn encloses_trace(p: &Program, w: usize, loops: &[RayLoop]) -> bool {
    let walk = |next: &dyn Fn(usize) -> Vec<usize>| {
        let mut seen = HashSet::new();
        let mut work = next(w);
        while let Some(b) = work.pop() {
            if seen.insert(b) {
                work.extend(next(b));
            }
        }
        seen
    };
    let ahead = walk(&|b| p.blocks[b].exit.successors());
    let behind = walk(&|b| p.blocks[b].preds.clone());
    let cycle: HashSet<usize> = ahead.intersection(&behind).copied().collect();
    if !cycle.contains(&w) {
        return true;
    }
    loops.iter().any(|r| {
        cycle.contains(&r.entry_block)
            || r.skipped_blocks.iter().any(|b| cycle.contains(b))
            || matches!(&r.kind, RayLoopKind::AnyHit(ah) if ah.body_blocks.iter().any(|b| cycle.contains(b)))
    })
}

/// Prove that a lane missing at entry cannot acquire guest EXEC anywhere
/// inside this traversal. Such a lane retains its own incoming VGPR words;
/// the query-valid bit selects the guest metadata path after reconvergence.
fn inactive_outputs(x: &Parts, r: &RayLoop) -> Option<Vec<(Value, Value)>> {
    if (r.template == lift::RayTemplate::Bvh32SharedTlas && r.shared_entry.is_none())
        || x.p.wave64
        || r.active_ray_mask.is_some()
        || !x.st.wide.is_empty()
    {
        return None;
    }
    let p = x.p;
    let entry = entry_value(p, r, Reg::S(EXEC))?;
    let incoming = entry_exec(p, x.st, r)?;
    let mut blocks = r.skipped_blocks.clone();
    blocks.push(r.entry_block);
    if let RayLoopKind::AnyHit(ah) = &r.kind {
        blocks.extend(&ah.body_blocks);
    }
    let mut regs = HashMap::new();
    let mut defs = HashMap::new();
    let mut phis = HashMap::new();
    let mut execs = Vec::new();
    let mut lane_writes = HashSet::new();
    for &b in &blocks {
        for phi in &p.blocks[b].phis {
            regs.insert(phi.value, phi.reg);
            phis.insert(phi.value, phi.args.as_slice());
        }
        for i in &p.blocks[b].insts {
            if let Some(v) = i.write(Reg::S(EXEC)) {
                execs.push(v);
            }
            if i.name() == "v_writelane_b32" {
                lane_writes.insert(i.writes.first()?.0);
            }
            for &(reg, v) in &i.writes {
                regs.insert(v, reg);
                defs.insert(v, i);
            }
        }
    }
    // Greatest fixed point for "subset of entry EXEC". Cyclic PHIs also
    // require all external seeds to satisfy the invariant on iteration zero.
    let mut proven: HashSet<_> = regs
        .keys()
        .copied()
        .filter(|v| matches!(regs[v], Reg::S(_)))
        .collect();
    loop {
        let valid = |v: Value| {
            v == entry
                || proven.contains(&v)
                || !regs.contains_key(&v)
                    && x.st
                        .masks
                        .get(&v)
                        .is_some_and(|&m| !x.st.bools.meet(&[(m, true), (incoming, false)]))
        };
        let remove: Vec<_> = proven
            .iter()
            .copied()
            .filter(|&v| {
                if let Some(args) = phis.get(&v) {
                    return !args.iter().copied().all(valid);
                }
                let Some(&i) = defs.get(&v) else {
                    return true;
                };
                let src = |o: &crate::gfx10::Operand| match *o {
                    crate::gfx10::Operand::Scalar { code, .. } => {
                        i.read(Reg::S(code)).is_some_and(valid)
                    }
                    crate::gfx10::Operand::Const(128) | crate::gfx10::Operand::Literal(0) => true,
                    _ => false,
                };
                let ok = match (&i.fields, i.name()) {
                    (Fields::Sop { src: ops, .. }, "s_mov_b32" | "s_andn2_b32") => {
                        ops.first().is_some_and(src)
                    }
                    (Fields::Sop { src: ops, .. }, "s_and_b32") => ops.iter().any(src),
                    (Fields::Sop { .. }, "s_and_saveexec_b32") => {
                        i.read(Reg::S(EXEC)).is_some_and(valid)
                    }
                    (Fields::Valu(_), name) if name.starts_with("v_cmp") => {
                        i.read(Reg::S(EXEC)).is_some_and(valid)
                    }
                    _ => false,
                };
                !ok
            })
            .collect();
        if remove.is_empty() {
            if !execs.iter().all(|v| valid(*v)) {
                return None;
            }
            break;
        }
        for v in remove {
            proven.remove(&v);
        }
    }
    let mut after = HashSet::new();
    let mut todo = vec![r.exit_block];
    while let Some(b) = todo.pop() {
        if after.insert(b) {
            todo.extend(p.blocks[b].exit.successors());
        }
    }
    let cross_lane_use = |reg: Reg| {
        after.iter().any(|&b| {
            p.blocks[b]
                .insts
                .iter()
                .any(|i| lift::reads_across_lanes(i) && i.read(reg).is_some())
        })
    };
    let mut inactive = Vec::new();
    for out in &r.outputs {
        let reg = regs.get(&out.value)?;
        if out.output == RayOutput::Zero && lane_writes.contains(reg) && !cross_lane_use(*reg) {
            // The live-out proof established constant zero or absence of any
            // observable post-loop use, including the WRITELANE destination.
            continue;
        }
        if matches!(reg, Reg::V(_)) && !lane_writes.contains(reg) {
            inactive.push((out.value, entry_value(p, r, *reg)?));
        } else {
            // Shared scalar words and WRITELANE results need an independent
            // value proof. A per-lane snapshot cannot reconstruct those.

            return None;
        }
    }
    Some(inactive)
}

fn every_entry_lane_traces(x: &Parts, r: &RayLoop) -> bool {
    // Untouched paths still execute the guest load. A sparse/inactive lane
    // may retain a guest pointer in a removed region. Only specialize loads
    // when every guest lane reaching the lifted region traces.
    let reach = x.st.reach[r.entry_block];
    let Some(exec) = entry_exec(x.p, x.st, r) else {
        return false;
    };
    let sparse = match r.active_ray_mask {
        Some(v) => x.st.masks.get(&v).copied(),
        None => Some(Bool::TRUE),
    };
    // (the deep search: a reach over many masks runs out of the usual one, and the
    // answer then is "may not trace", which drops every lift of the program)
    !PAIRED.get()
        && !x.st.bools.meet_deep(&[(reach, true), (exec, false)])
        && sparse.is_some_and(|mask| !x.st.bools.meet_deep(&[(reach, true), (mask, false)]))
}

fn isolated_metadata_safe(x: &Parts, r: &RayLoop, kept_inactive: bool) -> bool {
    if !kept_inactive && !every_entry_lane_traces(x, r) {
        return false;
    }
    // An untouched traversal could have produced a new pointer between the
    // query and a getter. Earlier and bypassed software traversals retain
    // their real pointers and execute the original load.
    let mut before = HashSet::new();
    let mut todo = Vec::new();
    for &((b, i), _) in &r.committed_meta_loads {
        if !matches!(x.p.blocks[b].insts[i].fields, Fields::Flat { .. }) {
            return false;
        }
        todo.push(b);
    }
    let mut after = HashSet::new();
    let mut work = vec![r.exit_block];
    while let Some(b) = work.pop() {
        if after.insert(b) {
            work.extend(x.p.blocks[b].exit.successors())
        }
    }
    while let Some(b) = todo.pop() {
        if after.contains(&b) && before.insert(b) {
            todo.extend(&x.p.blocks[b].preds)
        }
    }
    !x.res.bvh.iter().any(|&((b, _), _)| before.contains(&b))
}

fn paired_safe(
    x: &Parts,
    region: &RayLoop,
    widened: bool,
    inactive: &mut HashMap<Value, Value>,
) -> bool {
    if matches!(region.kind, RayLoopKind::AnyHit(_)) {
        return false;
    }
    let p = x.p;
    let h = region.entry_block;
    let first = (region.template == lift::RayTemplate::Bvh64)
        .then(|| {
            p.blocks[h]
                .insts
                .iter()
                .position(|i| i.name() == "image_bvh64_intersect_ray")
        })
        .flatten();
    if widened && first.is_none() {
        return false;
    }
    let Some(incoming) = entry_exec(p, x.st, region) else {
        return false;
    };
    let mut save_inactive = widened;
    let blocks = || std::iter::once(h).chain(region.skipped_blocks.iter().copied());
    for b in blocks() {
        for (j, i) in p.blocks[b].insts.iter().enumerate() {
            if region.template == lift::RayTemplate::Bvh32SharedTlas
                && matches!(i.name(), "s_and_b32" | "s_and_b64")
                && i.reads
                    .iter()
                    .any(|(r, _)| matches!(r,Reg::S(n) if *n==EXEC||*n==EXEC+1))
            {
                return false;
            }
            let (lo, hi) = (i.write(Reg::S(EXEC)), i.write(Reg::S(EXEC + 1)));
            if lo.is_none() && hi.is_none() {
                continue;
            }
            if first.is_none_or(|pos| b == h && j < pos) {
                return false;
            }
            save_inactive = true;
            // A disabled lane must stay disabled throughout the removed CFG.
            // CMPX and AND_SAVEEXEC only intersect the current EXEC.
            if incoming != Bool::TRUE
                && !i.name().starts_with("v_cmpx_")
                && i.name() != "s_and_saveexec_b64"
                && !lo
                    .zip(hi)
                    .and_then(|(l, r)| x.st.mask_bits(l, Some(r)))
                    .is_some_and(|m| !x.st.bools.meet(&[(m, true), (incoming, false)]))
            {
                return false;
            }
        }
    }
    if save_inactive && incoming != Bool::TRUE {
        // WRITELANE ignores EXEC. Scalar live-outs also need a wave-wide proof.
        let mut registers = HashMap::new();
        for b in blocks() {
            for ph in &p.blocks[b].phis {
                registers.insert(ph.value, ph.reg);
            }
            for i in &p.blocks[b].insts {
                if i.name() == "v_writelane_b32" {
                    return false;
                }
                registers.extend(i.writes.iter().map(|&(r, v)| (v, r)));
            }
        }
        for out in &region.outputs {
            let Some(&reg @ Reg::V(_)) = registers.get(&out.value) else {
                return false;
            };
            let Some(old) = entry_value(p, region, reg) else {
                return false;
            };
            inactive.insert(out.value, old);
        }
    }
    true
}

/// Read a register on external edges only, before any loop backedge.
fn entry_value(p: &Program, rl: &RayLoop, reg: Reg) -> Option<Value> {
    let internal = |b: usize| {
        b == rl.entry_block
            || rl.skipped_blocks.contains(&b)
            || matches!(&rl.kind, RayLoopKind::AnyHit(ah) if ah.body_blocks.contains(&b))
    };

    let initial = || p.inputs.iter().find(|(r, _)| *r == reg).map(|&(_, v)| v);
    let mut value = if rl.entry_block == 0 { initial() } else { None };
    let mut work: Vec<_> = p.blocks[rl.entry_block]
        .preds
        .iter()
        .copied()
        .filter(|&b| !internal(b))
        .collect();
    let mut seen = HashSet::new();
    while let Some(b) = work.pop() {
        if !seen.insert(b) {
            continue;
        }
        let bb = &p.blocks[b];
        let def = bb
            .insts
            .iter()
            .rev()
            .find_map(|i| i.write(reg))
            .or_else(|| bb.phis.iter().find(|ph| ph.reg == reg).map(|ph| ph.value));
        if let Some(v) = def.or_else(|| (b == 0).then(initial).flatten()) {
            if value.replace(v).is_some_and(|other| other != v) {
                return None;
            }
        } else {
            work.extend(&bb.preds);
        }
    }
    value
}

/// EXEC on the edges entering the guest loop, before its own back-edge masks.
fn entry_exec(p: &Program, st: &Structured, rl: &RayLoop) -> Option<Bool> {
    let lo = entry_value(p, rl, Reg::S(EXEC))?;
    let hi = if p.wave64 {
        Some(entry_value(p, rl, Reg::S(EXEC + 1))?)
    } else {
        None
    };
    st.mask_bits(lo, hi)
}

/// A query and its optional opaque pre-pass. Never shared between lo and hi.
#[derive(Clone, Copy)]
struct Queries {
    rq: RayQuery,
    /// The opaque pass of a two-pass AnyHit group, or (`front`) the front-face
    /// trace of a checked front/back-tracking member.
    opaque: Option<RayQuery>,
    front: bool,
    flags: u32,
    opaque_flags: u32,
}

#[derive(Default)]
pub(super) struct RayState {
    groups: Vec<Vec<Queries>>,
    pending: HashMap<usize, PendingAnyHit>,
    pub(super) candidates: HashMap<Value, (usize, RayQuery, CandidateInput)>,
    pub(super) cache: lift::CandidateCache,
    // At a merge, the last trace may have been inactive or bypassed. On
    // those paths even CommittedStatus on the uninitialized handle is invalid.
    valid: HashMap<(usize, RayQuery), V>,
    valid_phis: Vec<(usize, RayQuery, V)>,
    // (`VICTORY_NATIVE_RT_NORMALS=1`) The view-heap slot of the top level a query last
    // traced, as `valid`; and per guest block the synthetic vertices made in it.
    slots: HashMap<(usize, RayQuery), V>,
    slot_phis: Vec<(usize, RayQuery, V)>,
    vertices: HashMap<(usize, usize, bool), Vec<V>>,
}

fn is_lds_memory_inst(i: &Inst) -> bool {
    (matches!(i.fields, Fields::Ds { .. })
        && !(i.name().starts_with("ds_swizzle") || i.name().contains("permute")))
        || matches!(
            i.fields,
            Fields::Buffer { lds: true, .. } | Fields::Flat { lds: true, .. }
        )
}

/// An external reader may observe a removed traversal store from another lane or
/// wave. Reject the whole candidate in that case. Read-only traversal only makes
/// outside stores dead if no remaining instruction can observe them.
///
/// `alike`: every guard of `fast_edges` decides the same way, each time it is reached (several
/// shared-form versions, `LiftPlan::admit_impl`). A wave then runs either no lifted traversal
/// (nothing is removed for it: the outside stores stay while a software copy reads) or no
/// software copy, so a reader only the software sides reach observes nothing removed; the
/// readers a wave can reach over the fast edges alone are checked as ever.
fn dead_bvh_lds_writes(
    p: &Program,
    ray_entries: &HashMap<usize, usize>,
    ray_skipped: &HashSet<usize>,
    single_wave: bool,
    fast_edges: &[(usize, usize)],
    alike: bool,
) -> Result<Option<HashSet<Site>>, &'static str> {
    if ray_entries.is_empty() {
        return Ok(None);
    }
    let mut used = false;
    let mut writes = HashSet::new();
    let mut readers = HashMap::new();
    let mut dead_writes = HashSet::new();
    for (b, blk) in p.blocks.iter().enumerate() {
        let inside = ray_entries.contains_key(&b) || ray_skipped.contains(&b);
        for (i, inst) in blk
            .insts
            .iter()
            .enumerate()
            .filter(|(_, inst)| is_lds_memory_inst(inst))
        {
            if inside {
                // Global data share and ordered/counter DS operations carry state
                // beyond one group's local traversal stack.
                if matches!(inst.fields, Fields::Ds { gds: true, .. })
                    || !(inst.name().starts_with("ds_read")
                        || inst.name().starts_with("ds_write")
                        || inst.name() == "ds_wrxchg_rtn_b32")
                {
                    return Err(inst.name());
                }
                used = true;
                if !inst.name().starts_with("ds_read") {
                    writes.insert(b);
                }
            } else if inst.name().starts_with("ds_write")
                && inst.writes.is_empty()
                && !matches!(inst.fields, Fields::Ds { gds: true, .. })
            {
                dead_writes.insert((b, i));
            } else {
                readers.insert(b, inst.name());
            }
        }
    }
    if !writes.is_empty() && !readers.is_empty() {
        // Independently scheduled waves can observe the removed stores in any
        // order. Within one wave, a reader must finish before the store and
        // be unreachable from it, including on the next iteration.
        if !single_wave {
            return Err("shared LDS across waves");
        }
        let order = crate::ir::reverse_postorder(&p.blocks);
        let mut index = vec![usize::MAX; p.blocks.len()];
        for (i, &b) in order.iter().enumerate() {
            index[b] = i;
        }
        let dom = crate::ir::idoms(&p.blocks, &order, &index);
        let mut later = HashSet::new();
        let mut work: Vec<_> = writes.iter().copied().collect();
        while let Some(b) = work.pop() {
            if later.insert(b) {
                work.extend(p.blocks[b].exit.successors());
            }
        }
        // A single wave takes the scalar root/work decision together. Check
        // the original memory ordering on that fast path; the slow path alone
        // executes its guest copy. A reentrant dispatch cannot use this fact.
        let mut possible = HashSet::new();
        let successors = |b: usize| {
            fast_edges
                .iter()
                .find(|(guard, _)| *guard == b)
                .map_or_else(|| p.blocks[b].exit.successors(), |&(_, next)| vec![next])
        };
        if !fast_edges.is_empty() && alike {
            let mut work = vec![0];
            while let Some(b) = work.pop() {
                if possible.insert(b) {
                    work.extend(successors(b));
                }
            }
        } else if !fast_edges.is_empty() {
            if ray_entries.len() != 1 {
                return Err("multiple shared LDS versions");
            }
            let guards: HashSet<_> = fast_edges.iter().map(|&(b, _)| b).collect();
            let mut slow_seen = HashSet::new();
            let mut slow_work: Vec<_> = fast_edges
                .iter()
                .filter_map(|&(b, chosen)| match p.blocks[b].exit {
                    Exit::Branch { taken, not_taken } => {
                        Some(if taken == chosen { not_taken } else { taken })
                    }
                    _ => None,
                })
                .collect();
            while let Some(b) = slow_work.pop() {
                if slow_seen.insert(b) {
                    slow_work.extend(p.blocks[b].exit.successors());
                }
            }
            if !guards.is_disjoint(&later) || !guards.is_disjoint(&slow_seen) {
                return Err("reentrant shared LDS version");
            }
            let mut work = vec![0];
            while let Some(b) = work.pop() {
                if possible.insert(b) {
                    work.extend(successors(b));
                }
            }
        }
        for (&reader, &op) in &readers {
            if !fast_edges.is_empty() && !possible.contains(&reader) {
                continue;
            }

            if later.contains(&reader)
                || !PAIRED.get()
                    && writes.iter().any(|&b| {
                        let mut joins = HashSet::new();
                        let mut at = b;
                        loop {
                            joins.insert(at);
                            if at == 0 {
                                break;
                            }
                            if dom[at] == usize::MAX || dom[at] == at {
                                return true;
                            }
                            at = dom[at];
                        }
                        // An optional earlier reader can rejoin the wave before a
                        // later traversal. Every continuation of this reader must
                        // pass a dominator of the store (including the reader itself).
                        let mut seen = HashSet::new();
                        let mut work = vec![reader];
                        while let Some(at) = work.pop() {
                            if joins.contains(&at) || !seen.insert(at) {
                                continue;
                            }
                            let succ = successors(at);
                            if succ.is_empty() {
                                return true;
                            }
                            work.extend(succ);
                        }
                        false
                    })
            {
                if std::env::var_os("VICTORY_WAVE_WHY").is_some() {
                    let at = |b: usize| format!("B{b}@{:#x}", p.blocks[b].offset);
                    let mut w: Vec<_> = writes.iter().map(|&b| at(b)).collect();
                    w.sort();
                    eprintln!(
                        "RayQuery LDS: {op} in {} (after a removed write: {}) observes the lifted writes in [{}] [{}]",
                        at(reader),
                        later.contains(&reader),
                        w.join(", "),
                        rt_label()
                    );
                }
                return Err(op);
            }
        }
    }
    Ok((used && readers.is_empty()).then_some(dead_writes))
}

impl Lower<'_> {
    pub(super) fn allocate_queries(&mut self) {
        let loops = &self.lift.loops;
        let Some(last) = loops.iter().map(|r| r.rq_group).max() else {
            return;
        };
        for group in 0..=last {
            let members = || loops.iter().filter(|r| r.rq_group == group);
            let base = members()
                .map(|r| lift::effective_const_ray_flags(r).unwrap_or(0))
                .reduce(|a, b| a & b)
                .expect("dense query groups");
            let two =
                super::super::native_rt_two_pass() && members().all(lift::is_two_pass_eligible);
            let flags = if two {
                base | lift::ray_flag::CULL_OPAQUE
            } else {
                base
            };
            // A checked front/back-tracking member traces its front faces on a second
            // query, so that the first keeps the committed back face the code after
            // the loop reads (`emit_trace_body`).
            let front = !two
                && lift::front_back_checked()
                && members().any(lift::is_front_back_two_pass_eligible);
            let opaque_flags = if front { base } else { base | lift::ray_flag::CULL_NON_OPAQUE };
            let lanes = 1; // (no paired form here: one query per host lane)
            self.rays.groups.push(
                (0..lanes)
                    .map(|_| Queries {
                        rq: RayQuery::allocate(&mut self.s, flags),
                        opaque: (two || front).then(|| RayQuery::allocate(&mut self.s, opaque_flags)),
                        front,
                        flags,
                        opaque_flags,
                    })
                    .collect(),
            );
        }
    }

    pub(super) fn lift_ray_loop(&mut self, idx: usize) -> Result<(), Stop> {
        let rl = &self.lift.loops[idx];
        let exit = self.block[rl.exit_block].expect("lifted loop exit");
        // (VIctory-RTX runs a second traversal for the upper virtual lane of
        // its paired form; this tree has none)
        self.tail[rl.exit_pred] = Some(self.lift_lane(idx, exit)?);
        Ok(())
    }

    fn lift_lane(&mut self, idx: usize, exit: usize) -> Result<usize, Stop> {
        let rl = &self.lift.loops[idx];
        let offset = self.x.p.blocks[rl.entry_block].offset;
        let q = self.rays.groups[rl.rq_group][0];
        if std::env::var_os("VICTORY_WAVE_WHY").is_some() {
            let kind = match &rl.kind {
                RayLoopKind::OpaqueOnly => "opaque".to_owned(),
                RayLoopKind::FrontBackTrack { .. } => "front-back".to_owned(),
                RayLoopKind::AnyHit(ah) => {
                    let at = |b: usize| self.x.p.blocks[b].offset;
                    let mut body: Vec<_> = ah.body_blocks.iter().map(|&b| format!("{:#x}", at(b))).collect();
                    body.sort();
                    format!(
                        "AnyHit (accept first {}, {} state values, body {:#x}..{:#x} [{}])",
                        ah.accept_first_hit,
                        ah.state_vars.len(),
                        at(ah.entry_block),
                        at(ah.tail_block),
                        body.join(" ")
                    )
                }
            };
            let flags = match rl.ray_flags {
                RayInput::Const(f) => format!("{f:#x}"),
                _ => "dynamic".to_owned(),
            };
            let mask = match rl.instance_mask {
                RayInput::Const(m) => format!("{m:#x}"),
                RayInput::Val(v) => format!("value {v:?}"),
                RayInput::ShiftedMask(v) => format!("value {v:?} >> 24"),
            };
            eprintln!(
                "RayQuery loop at {offset:#x}: {kind}, instance mask {mask}, top level {:?}, ray flags {flags}, query flags {:#x}, two-pass {} [{}]",
                rl.tlas_load,
                q.flags,
                q.opaque.is_some(),
                rt_label()
            );
        }
        let resolve = |this: &mut Self, input: RayInput| match input {
            RayInput::Const(k) => Ok(this.s.m.i32(k)),
            RayInput::Val(v) | RayInput::ShiftedMask(v) => {
                this.i32_of(v).map_err(|w| unsupported(offset, w))
            }
        };
        let tlas_src = Source::Loaded {
            load: rl.tlas_load,
            first: 0,
        };
        let tlas = self
            .handle(rl.tlas_load, &tlas_src, false, (16, 0))
            .map_err(|w| unsupported(offset, w))?;
        // The hit normals of this query group are found by the top level's heap slot.
        let slot = if self.lift.meta.values().any(|m| {
            m.loop_idx == rl.rq_group && matches!(m.kind, RayMetaKind::HitVertex { .. })
        }) {
            Some(self.heap_index(rl.tlas_load, 0, false).map_err(|w| unsupported(offset, w))?)
        } else {
            None
        };
        let incoming = entry_exec(self.x.p, self.x.st, rl)
            .ok_or_else(|| unsupported(offset, "unresolved RayQuery entry EXEC"))?;
        let sparse = rl
            .active_ray_mask
            .map(|value| {
                self.x
                    .st
                    .masks
                    .get(&value)
                    .copied()
                    .ok_or_else(|| unsupported(offset, "unresolved active RayQuery lane mask"))
            })
            .transpose()?;
        // (VIctory-RTX starts from its counted paired dispatch's launch
        // predicate; here lanes past a count of threads have left already)
        let mut active_ray: Option<V> = None;
        for mask in [Some(incoming), sparse].into_iter().flatten() {
            if mask != Bool::TRUE {
                let lane = self
                    .boolean(mask, self.cur)
                    .map_err(|w| unsupported(offset, w))?;
                active_ray = Some(match active_ray {
                    Some(previous) => self.s.m.bin(self.cur, Bin::And, previous, lane),
                    None => lane,
                });
            }
        }
        let origin = [
            resolve(self, rl.origin[0])?,
            resolve(self, rl.origin[1])?,
            resolve(self, rl.origin[2])?,
        ];
        let t_min = rl.t_min.map(|i| resolve(self, i)).transpose()?;
        let dir = [
            resolve(self, rl.dir[0])?,
            resolve(self, rl.dir[1])?,
            resolve(self, rl.dir[2])?,
        ];
        let t_max = resolve(self, rl.t_max)?;
        let mut dynamic = |input| match input {
            RayInput::Const(_) => Ok(None),
            other => resolve(self, other).map(Some),
        };
        let instance_mask = dynamic(rl.instance_mask)?;
        let ray_flags = dynamic(rl.ray_flags)?;
        let init_min_front_t = match rl.kind {
            RayLoopKind::FrontBackTrack { init_min_front_t } => {
                Some(resolve(self, init_min_front_t)?)
            }
            _ => None,
        };
        let mut anyhit_inits = Vec::new();
        let mut anyhit_entry_dxil = None;
        let mut fallbacks = HashMap::new();
        if let RayLoopKind::AnyHit(ah) = &rl.kind {
            for sv in &ah.state_vars {
                anyhit_inits.push(resolve(self, sv.init)?);
            }
            anyhit_entry_dxil = Some(self.block[ah.entry_block].expect("anyhit entry"));
            for &(_, ci) in &ah.inputs {
                if let CandidateInput::CopyOf(pre) = ci {
                    fallbacks.insert(pre, self.i32_of(pre).map_err(|w| unsupported(offset, w))?);
                }
            }
        }
        for out in &rl.outputs {
            let copy = match out.output {
                RayOutput::CopyOf(pre) => Some(pre),
                _ => None,
            };
            for v in out.fallback.into_iter().chain(copy) {
                if let std::collections::hash_map::Entry::Vacant(entry) = fallbacks.entry(v) {
                    entry.insert(self.i32_of(v).map_err(|w| unsupported(offset, w))?);
                }
            }
        }
        let mut inactive = HashMap::new();
        for out in &rl.outputs {
            if let Some(&old) = self.lift.inactive.get(&out.value) {
                inactive.insert(
                    out.value,
                    self.i32_of(old).map_err(|w| unsupported(offset, w))?,
                );
            }
        }
        let inputs = ResolvedRayInputs {
            inactive,
            rq: q.rq,
            // (the front-face query is for the front/back-tracking members alone)
            rq_opaque: if q.front && !matches!(rl.kind, RayLoopKind::FrontBackTrack { .. }) {
                None
            } else {
                q.opaque
            },
            tlas,
            active_ray,
            origin,
            t_min,
            dir,
            t_max,
            instance_mask,
            ray_flags,
            group_const_flags: q.flags,
            group_opaque_const_flags: q.opaque_flags,
            init_min_front_t,
            anyhit_inits,
            anyhit_entry_dxil,
            fallbacks,
        };

        let emitted = lift::emit_ray_loop(&mut self.s, self.cur, exit, rl, &inputs);
        for (val, dxil_v) in emitted.outs {
            self.vals.insert(val, Val::I32(dxil_v));
        }
        if let RayLoopKind::AnyHit(ah) = &rl.kind
            && let Some(pending) = emitted.pending_anyhit
        {
            let rq = q.rq;
            for &(val_id, ci) in &ah.inputs {
                if matches!(
                    ci,
                    CandidateInput::RayT | CandidateInput::Bary(_) | CandidateInput::FrontFace
                ) {
                    self.rays
                        .candidates
                        .insert(val_id, (pending.anyhit_bridge_blk, rq, ci));
                }
            }
            for &(atom_v, const_b) in &ah.const_lane_atoms {
                let bv = self.s.m.bool(const_b);
                self.lane_bits.insert(atom_v, bv);
            }
            self.tail[ah.opacity_block] = Some(pending.anyhit_bridge_blk);
            self.rays.pending.insert(idx, pending);
        }
        let ran = active_ray.unwrap_or_else(|| self.s.m.bool(true));
        self.rays.valid.insert((emitted.tail, q.rq), ran);
        if let Some(slot) = slot {
            self.rays.slots.insert((emitted.tail, q.rq), slot);
        }
        Ok(emitted.tail)
    }

    pub(super) fn finish_anyhit(&mut self, idx: usize) -> Result<(), Stop> {
        let RayLoopKind::AnyHit(ah) = &self.lift.loops[idx].kind else {
            unreachable!()
        };
        let offset = self.x.p.blocks[ah.tail_block].offset;
        let pending = self.rays.pending.remove(&idx).expect("pending AnyHit");
        let mut accept = match self.x.st.masks.get(&ah.accept_mask).copied() {
            Some(bm) => self
                .boolean(bm, self.cur)
                .map_err(|w| unsupported(offset, w))?,
            None => self
                .lane_bits
                .get(&ah.accept_mask)
                .copied()
                .ok_or_else(|| unsupported(offset, "any-hit accept mask"))?,
        };
        if ah.accept_invert {
            let t = self.s.m.bool(true);
            accept = self.s.m.bin(self.cur, Bin::Xor, accept, t);
        }
        let mut next_vals = Vec::with_capacity(ah.state_vars.len());
        for sv in &ah.state_vars {
            next_vals.push(self.i32_of(sv.next).map_err(|w| unsupported(offset, w))?);
        }
        let tail_blk = self.cur;
        self.s.m.terminate(
            tail_blk,
            Term::CondBr(accept, pending.do_commit_blk, pending.latch_blk),
        );
        for k in 0..ah.state_vars.len() {
            let back_val = if let Some(cb) = pending.cand_check_blk {
                self.s.m.set_phi(
                    pending.latch_phis[k],
                    vec![
                        (pending.state_phis[k], cb),
                        (next_vals[k], tail_blk),
                        (next_vals[k], pending.do_commit_blk),
                    ],
                );
                pending.latch_phis[k]
            } else {
                next_vals[k]
            };
            self.s.m.set_phi(
                pending.state_phis[k],
                vec![
                    (pending.init_vals[k], pending.start_blk),
                    (back_val, pending.latch_blk),
                ],
            );
        }
        Ok(())
    }
    pub(super) fn completed_timeout(&mut self, site: Site, guest: V) -> V {
        let Some(&group) = self.lift.timeouts.get(&site) else {
            return guest;
        };
        let rq = self.rays.groups[group][0].rq;
        let traced = self.query_flag(self.cur, rq);
        let no = self.s.m.bool(false);
        self.s.m.select(self.cur, traced, no, guest)
    }
    fn query_flag(&mut self, block: usize, rq: RayQuery) -> V {
        if block == 0 {
            return self.s.m.bool(false);
        }
        *self.rays.valid.entry((block, rq)).or_insert_with(|| {
            let phi = self.s.m.phi(block, self.s.t.i1);
            self.rays.valid_phis.push((block, rq, phi));
            phi
        })
    }

    fn query_slot(&mut self, block: usize, rq: RayQuery) -> V {
        if block == 0 {
            return self.s.m.i32(0);
        }
        *self.rays.slots.entry((block, rq)).or_insert_with(|| {
            let phi = self.s.m.phi(block, self.s.t.i32);
            self.rays.slot_phis.push((block, rq, phi));
            phi
        })
    }

    pub(super) fn finish_query_validity(&mut self) {
        if self.rays.valid_phis.is_empty() && self.rays.slot_phis.is_empty() {
            return;
        }
        let preds = self.s.m.predecessors();
        while let Some((b, rq, phi)) = self.rays.slot_phis.pop() {
            let incoming = preds[b]
                .iter()
                .map(|&p| (self.query_slot(p, rq), p))
                .collect();
            self.s.m.set_phi(phi, incoming);
        }
        while let Some((b, rq, phi)) = self.rays.valid_phis.pop() {
            let incoming = preds[b]
                .iter()
                .map(|&p| (self.query_flag(p, rq), p))
                .collect();
            self.s.m.set_phi(phi, incoming);
        }
    }

    pub(super) fn ray_metadata(
        &mut self,
        b: usize,
        i: usize,
        meta: RayMetaLoad,
    ) -> Result<(), Stop> {
        if meta.candidate || !self.lift.guest_metadata_fallback {
            return self.native_metadata(b, i, meta);
        }
        let inst = &self.x.p.blocks[b].insts[i];
        let q = self.rays.groups[meta.loop_idx][0];
        let traced = self.query_flag(self.cur, q.rq);
        let (guest, native, done) = (
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
        );
        self.s
            .m
            .terminate(self.cur, Term::CondBr(traced, native, guest));
        self.cur = guest;
        self.flat(inst, b, i)
            .map_err(|w| unsupported(inst.machine.offset, w))?;
        let words = |l: &mut Self| {
            inst.writes
                .iter()
                .map(|&(_, v)| l.i32_of(v).map_err(|w| unsupported(inst.machine.offset, w)))
                .collect::<Result<Vec<_>, _>>()
        };
        let guest_words = words(self)?;
        let from_guest = self.cur;
        self.s.m.terminate(from_guest, Term::Br(done));
        self.cur = native;
        self.native_metadata(b, i, meta)?;
        let native_words = words(self)?;
        let from_native = self.cur;
        self.s.m.terminate(from_native, Term::Br(done));
        self.cur = done;
        for ((&(_, v), g), n) in inst.writes.iter().zip(guest_words).zip(native_words) {
            let phi = self.s.m.phi(done, self.s.t.i32);
            self.s
                .m
                .set_phi(phi, vec![(g, from_guest), (n, from_native)]);
            self.vals.insert(v, Val::I32(phi));
        }
        Ok(())
    }
    fn native_metadata(&mut self, b: usize, i: usize, meta: RayMetaLoad) -> Result<(), Stop> {
        let inst = &self.x.p.blocks[b].insts[i];
        let guard = self
            .guard(b, i) // (no partial final group kept for barriers here: memory_guard == guard)
            .map_err(|w| unsupported(inst.machine.offset, w))?;
        let q = self.rays.groups[meta.loop_idx][0];
        let n = inst.writes.len();
        // Scalar DXR state queries replace exactly one guest dword. Matrix
        // loads may span rows but cannot cross the 3x4 transform into the ID.
        let width_ok = match meta.kind {
            RayMetaKind::BlasBaseZero => true,
            RayMetaKind::HitVertex { .. } => n == 3,
            RayMetaKind::ObjectToWorld(offset) => {
                offset.is_multiple_of(4) && (offset as usize / 4).saturating_add(n) <= 12
            }
            _ => n == 1,
        };
        if !width_ok {
            return Err(unsupported(
                inst.machine.offset,
                "ambiguous RayQuery metadata width",
            ));
        }
        let zero = self.s.m.i32(0);
        // A vertex of the hit (`lift::normal`): `Pk` is zero; `Pi` and `Pj` are made
        // together, once per guest block (its three loads run for the same lanes).
        let vertex = match meta.kind {
            RayMetaKind::HitVertex { role, negate } => Some((role, negate)),
            _ => None,
        };
        let width_ok = width_ok && vertex.is_none_or(|_| n == 3 && guard.is_none());
        if !width_ok {
            return Err(unsupported(inst.machine.offset, "ambiguous RayQuery vertex load"));
        }
        let made = vertex.and_then(|(_, negate)| self.rays.vertices.get(&(b, meta.loop_idx, negate)).cloned());
        let slot = match vertex {
            Some((role, _)) if role != 0 && made.is_none() => Some(self.query_slot(self.cur, q.rq)),
            _ => None,
        };
        let n = if vertex.is_some() { 6 } else { n };
        let vals = if matches!(
            meta.kind,
            RayMetaKind::BlasBaseZero | RayMetaKind::TriRotationZero | RayMetaKind::BlasHeaderZero | RayMetaKind::HitVertex { role: 0, .. }
        ) {
            vec![zero; n]
        } else if let Some(made) = made {
            made
        } else {
            let done = self.s.m.new_block();
            let mut edges = Vec::new();
            let can_read = if meta.candidate {
                guard
            } else {
                let valid = self.query_flag(self.cur, q.rq);
                Some(if let Some(g) = guard {
                    self.s.m.bin(self.cur, Bin::And, valid, g)
                } else {
                    valid
                })
            };
            if let Some(g) = can_read {
                let active = self.s.m.new_block();
                self.s.m.terminate(self.cur, Term::CondBr(g, active, done));
                edges.push((vec![zero; n], self.cur));
                self.cur = active;
            }
            if meta.candidate {
                let words =
                    lift::emit_ray_meta_load(&mut self.s, self.cur, q.rq, true, meta.kind, n);
                edges.push((words, self.cur));
            } else {
                for rq in std::iter::once(q.rq).chain(q.opaque) {
                    let hit = self.s.m.new_block();
                    let next = self.s.m.new_block();
                    let status = rq.status(&mut self.s, self.cur);
                    let one = self.s.m.i32(1);
                    let tri = self.s.m.cmp(self.cur, pred::EQ, status, one);
                    self.s.m.terminate(self.cur, Term::CondBr(tri, hit, next));
                    let words = match (vertex, slot) {
                        (Some((_, negate)), Some(slot)) => {
                            lift::normal::emit_vertices(&mut self.s, hit, rq, slot, negate).to_vec()
                        }
                        _ => lift::emit_ray_meta_load(&mut self.s, hit, rq, false, meta.kind, n),
                    };
                    self.s.m.terminate(hit, Term::Br(done));
                    edges.push((words, hit));
                    self.cur = next;
                }
                edges.push((vec![zero; n], self.cur));
            }
            self.s.m.terminate(self.cur, Term::Br(done));
            self.cur = done;
            (0..n)
                .map(|k| {
                    let phi = self.s.m.phi(done, self.s.t.i32);
                    self.s
                        .m
                        .set_phi(phi, edges.iter().map(|(v, at)| (v[k], *at)).collect());
                    phi
                })
                .collect()
        };
        let vals = match vertex {
            Some((role, negate)) => {
                // (kept only where this block's later loads are dominated by these values)
                if role != 0 && !self.lift.guest_metadata_fallback {
                    self.rays.vertices.insert((b, meta.loop_idx, negate), vals.clone());
                }
                vals[if role == 2 { 3 } else { 0 }..][..3].to_vec()
            }
            None => vals,
        };
        for (&(reg, _), x) in inst.writes.iter().zip(vals) {
            self.write(inst, reg, x, guard);
        }
        Ok(())
    }
}

// VIctory-RTX's `rayquery_paired_tests.rs`, for this tree's form of wave64 programs.
#[cfg(all(test, windows))]
#[path = "rayquery_wave64_tests.rs"]
mod wave64_tests;

// Several traversals sharing one per-lane LDS stack, lifted together.
#[cfg(all(test, windows))]
#[path = "rayquery_multi_tests.rs"]
mod multi_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_lds_read_preserves_pretrace_stack_writes() {
        // Two IR blocks: preheader stack sentinel and a traversal stack pop.
        let mut words = vec![
            0xd834_0000u32,
            0x100,
            0xbf82_0000,
            0xd8d8_0000,
            0x0200_0000,
            0xbf81_0000,
        ];
        let make = |words: &[u32]| {
            let code = words
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>();
            crate::ir::build(&code, false, 8).unwrap()
        };
        let entries = HashMap::from([(1, 0)]);
        let skipped = HashSet::new();
        assert_eq!(
            dead_bvh_lds_writes(&make(&words), &entries, &skipped, false, &[], false),
            Ok(Some(HashSet::from([(0, 0)])))
        );
        words.splice(2..2, [0xd8d8_0000, 0x0200_0000]); // add a read outside the lifted region
        assert_eq!(
            dead_bvh_lds_writes(&make(&words), &entries, &skipped, false, &[], false),
            Ok(None)
        );
        // The same externally visible read also observes a traversal store:
        // software must execute the region, even if the value is read by another lane.
        words.splice(5..5, [0xd834_0000, 0x100]);
        assert_eq!(
            dead_bvh_lds_writes(&make(&words), &entries, &skipped, false, &[], false),
            Err("shared LDS across waves")
        );
        assert_eq!(
            dead_bvh_lds_writes(&make(&words), &entries, &skipped, true, &[], false),
            Ok(None)
        );
        // A read after the store remains observable even in one physical wave.
        words.splice(
            words.len() - 1..words.len() - 1,
            [0xbf82_0000, 0xd8d8_0000, 0x0200_0000],
        );
        assert_eq!(
            dead_bvh_lds_writes(&make(&words), &entries, &skipped, true, &[], false),
            Err("ds_read_b32")
        );
    }
    #[test]
    fn several_shared_versions_need_guards_that_decide_alike() {
        // Two versions in a row: a scalar guard, the lifted traversal (a stack store), its
        // software copy (a stack read), then the same again.
        let version = [
            0xbf84_0003u32, // s_cbranch_scc0 -> the software copy
            0xd834_0000,
            0x100, // ds_write_b32 (lifted)
            0xbf82_0002, // s_branch -> behind the copy
            0xd8d8_0000,
            0x0200_0000, // ds_read_b32 (software copy)
        ];
        let make = |tail: &[u32]| {
            let words: Vec<u32> = version.iter().chain(&version).chain(tail).copied().collect();
            let code = words.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
            crate::ir::build(&code, false, 8).unwrap()
        };
        let p = make(&[0xbf81_0000]);
        let at = |offset: usize| p.blocks.iter().position(|b| b.offset == offset).unwrap();
        let (g1, f1, g2, f2) = (at(0), at(4), at(24), at(28));
        let entries = HashMap::from([(f1, 0), (f2, 1)]);
        let skipped = HashSet::new();
        let fast = [(g1, f1), (g2, f2)];
        // The second copy's read could follow the first lifted traversal's removed store.
        assert_eq!(
            dead_bvh_lds_writes(&p, &entries, &skipped, true, &fast, false),
            Err("multiple shared LDS versions")
        );
        // Guards that decide alike: a wave runs no copy after a lifted traversal. The copies
        // still read, so nothing outside is removed.
        assert_eq!(dead_bvh_lds_writes(&p, &entries, &skipped, true, &fast, true), Ok(None));
        // Not across waves, which meet in no order.
        assert_eq!(
            dead_bvh_lds_writes(&p, &entries, &skipped, false, &fast, true),
            Err("shared LDS across waves")
        );
        // A read every wave reaches behind the lifted traversals still observes their stores.
        let p = make(&[0xd8d8_0000, 0x0200_0000, 0xbf81_0000]);
        assert_eq!(
            dead_bvh_lds_writes(&p, &entries, &skipped, true, &fast, true),
            Err("ds_read_b32")
        );
    }
}
