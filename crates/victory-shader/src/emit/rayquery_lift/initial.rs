//! A bounded first-iteration proof. Keep the guest prefix instructions; prune
//! an edge only when no incoming lane/root/limit case can take it.
use super::*;
use crate::ir::RayPrefix;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fact {
    Unknown,
    Int(u32),
    // The incoming EXEC mask, as a mask (never an integer value).
    Incoming,
    Outside,    // bitwise complement of the incoming EXEC mask
    Root(bool), // signed root > 0
}
use Fact::{Incoming, Int, Root, Unknown};

struct First<'a, 'p> {
    a: &'a Analyzer<'p>,
    nodes: &'a HashSet<usize>,
    root: Value,
    incoming: Value,
    /// wave64: the incoming EXEC's high word (the same fact as the low one: the model's wave
    /// is uniform, its two halves alike)
    incoming_hi: Option<Value>,
    lane: u32,
    positive: bool,
    live: bool,
    limit: bool,
    words: HashMap<Value, Fact>,
}

impl First<'_, '_> {
    fn word(&self, v: Value, depth: u32) -> Fact {
        if depth > 16 {
            return Unknown;
        }
        if let Some(&x) = self.words.get(&v) {
            return x;
        }
        if v == self.incoming || Some(v) == self.incoming_hi {
            return if self.live { Incoming } else { Int(0) };
        }
        if v == self.root {
            return Root(self.positive);
        }
        let Some(((b, i), inst)) = self.a.def_inst(v) else {
            return Unknown;
        };
        if self.nodes.contains(&b) || self.a.st.guards[b][i].is_some() || !address::plain(inst) {
            return Unknown;
        }
        // (wave64: a mask pair copied before the loop, e.g. `s_mov_b64 s[50:51], exec`)
        if self.a.p.wave64
            && inst.name() == "s_mov_b64"
            && let Some(src) = first_src_operand(inst)
            && let [(_, lo), (_, hi)] = inst.writes[..]
        {
            return if v == lo {
                self.operand(inst, src, depth + 1)
            } else if v == hi {
                self.operand_hi(inst, src, depth + 1)
            } else {
                Unknown
            };
        }
        if inst.writes.first().map(|r| r.1) != Some(v) {
            return Unknown;
        }
        let operand = |op: &Operand| self.operand(inst, op, depth + 1);
        match inst.name() {
            "s_mov_b32" | "v_mov_b32" => first_src_operand(inst).map_or(Unknown, operand),
            "s_movk_i32" => {
                if let Fields::Sop { imm: Some(k), .. } = inst.fields {
                    Int(k as i16 as i32 as u32)
                } else {
                    Unknown
                }
            }
            // (wave64: the lanes below this one in the low half, all 32 for a lane of the
            // high half; `v_mbcnt_hi` adds those below it in the high half)
            "v_mbcnt_lo_u32_b32"
                if two_src_operands(inst)
                    .is_some_and(|(m, k)| operand(m) == Int(u32::MAX) && operand(k) == Int(0)) =>
            {
                Int(self.lane.min(32))
            }
            "v_mbcnt_hi_u32_b32" if self.a.p.wave64 => match two_src_operands(inst) {
                Some((m, k)) if operand(m) == Int(u32::MAX) => match operand(k) {
                    Int(x) => Int(x.wrapping_add(self.lane.saturating_sub(32))),
                    _ => Unknown,
                },
                _ => Unknown,
            },
            "v_lshlrev_b32" => {
                if let Some((k, src)) = two_src_operands(inst)
                    && let (Int(k), Int(x)) = (operand(k), operand(src))
                {
                    Int(x.wrapping_shl(k))
                } else {
                    Unknown
                }
            }
            _ => Unknown,
        }
    }
    fn operand(&self, i: &Inst, op: &Operand, depth: u32) -> Fact {
        match Word::operand(i, op) {
            Some(Word::Imm(k)) => Int(k),
            Some(Word::Ssa(v)) => self.word(v, depth),
            None => Unknown,
        }
    }
    fn mask(&self, f: Fact) -> Option<bool> {
        match f {
            Int(0) => Some(false),
            Incoming => Some(true),
            Int(u32::MAX) => Some(true),
            _ => None,
        }
    }
    fn lane_mask(&self, on: bool) -> Fact {
        if on && self.live { Incoming } else { Int(0) }
    }
    /// The high word of a 64-bit operand: a register pair's second register, an integer
    /// constant sign-extended; anything else unknown.
    fn operand_hi(&self, i: &Inst, op: &Operand, depth: u32) -> Fact {
        match *op {
            Operand::Scalar { dwords: 2, .. } | Operand::Vector { dwords: 2, .. } => {
                super::entry::upper_operand(i, op).map_or(Unknown, |v| self.word(v, depth))
            }
            Operand::Scalar { code, .. } if code == NULL => Int(0),
            Operand::Const(128..=192) => Int(0),
            Operand::Const(193..=208) => Int(u32::MAX),
            _ => Unknown,
        }
    }

    /// One instruction's result word (and the condition a compare sets) by the 32-bit
    /// rules; a wave64 64-bit scalar operation runs them once a half (`narrow`).
    #[allow(clippy::too_many_arguments)]
    fn eval(
        &self,
        i: &Inst,
        name: &str,
        (a, b, c): (Fact, Fact, Fact),
        exec: Option<Fact>,
        scc: Option<Fact>,
        dispatch: bool,
        pop: bool,
    ) -> (Fact, Option<bool>) {
        let mut condition = None;
        let val = if !address::plain(i) {
            Unknown
        } else {
            match (name, a, b, c) {
                ("s_mov_b32" | "v_mov_b32", a, _, _) => a,
                ("s_add_i32" | "s_add_u32" | "v_add_nc_u32", Int(a), Int(b), _) => {
                    Int(a.wrapping_add(b))
                }
                ("v_and_b32" | "s_and_b32", Int(a), Int(b), _) => Int(a & b),
                ("v_lshrrev_b32", Int(n), Int(x), _) => Int(x.wrapping_shr(n)),
                ("v_bfe_u32", Int(x), Int(k), Int(n)) => {
                    Int((x >> (k & 31)) & ((1u32 << (n & 31)) - 1))
                }
                ("s_xor_b32", Int(a), Int(b), _) => Int(a ^ b),
                ("s_xor_b32", Incoming, Int(u32::MAX), _) => Fact::Outside,
                ("s_and_saveexec_b32", Fact::Outside, _, _) if exec == Some(Incoming) => Int(0),
                ("s_andn2_b32", a, b, _) if a != Unknown && a == b => Int(0),
                ("s_andn2_b32", a, Int(0), _) => a,
                ("s_and_b32", a, b, _) if a != Unknown && a == b => a,
                ("s_and_b32", Int(0), _, _) | ("s_and_b32", _, Int(0), _) => Int(0),
                ("s_cselect_b32", a, b, _) => match scc {
                    Some(Int(1)) => a,
                    Some(Int(0)) => b,
                    _ if a == b => a,
                    _ => Unknown,
                },
                ("v_cndmask_b32", a, b, m) => match self.mask(m) {
                    Some(true) => b,
                    Some(false) => a,
                    None if a == b => a,
                    _ => Unknown,
                },
                ("s_cmpk_lt_u32", Int(a), _, _)
                    if let Fields::Sop { imm: Some(k), .. } = i.fields =>
                {
                    condition = Some(a < u32::from(k));
                    Unknown
                }
                ("s_cmpk_gt_u32", Int(a), _, _)
                    if let Fields::Sop { imm: Some(k), .. } = i.fields =>
                {
                    condition = Some(a > u32::from(k));
                    Unknown
                }
                ("s_cmp_le_u32", Int(a), Int(b), _) => {
                    condition = Some(a <= b);
                    Unknown
                }
                (name, _, _, _) if dispatch && name.starts_with("s_cmp") => {
                    condition = Some(self.limit);
                    Unknown
                }
                ("v_cmpx_gt_i32", Int(1), Root(p), _) => self.lane_mask(!p),
                ("v_cmpx_gt_i32", Int(a), Int(b), _) => self.lane_mask((a as i32) > (b as i32)),
                ("v_cmpx_lt_i32", Int(a), Int(b), _) => self.lane_mask((a as i32) < (b as i32)),
                ("v_cmp_gt_u32" | "v_cmpx_gt_u32", Int(a), Int(b), _) => self.lane_mask(a > b),
                ("v_cmp_eq_u32" | "v_cmpx_eq_u32", Int(a), Int(b), _) => self.lane_mask(a == b),
                ("v_cmp_ne_u32" | "v_cmpx_ne_u32", Int(a), Int(b), _) => self.lane_mask(a != b),
                ("s_and_saveexec_b32", Int(u32::MAX), _, _) => exec.unwrap_or(Unknown),
                ("s_and_saveexec_b32", a, _, _) => a,
                _ if pop => Int(u32::MAX),
                _ => Unknown,
            }
        };
        (val, condition)
    }

    fn run_inst(&mut self, i: &Inst, dispatch: bool, pop: bool) -> Option<()> {
        // wave64: every mask is a pair of words. The model's wave is uniform (each lane in
        // the same case, which the enumeration over the lanes checks), so both halves of a
        // mask carry the same fact; a pair whose halves differ is unknown. A 64-bit scalar
        // operation is run on each half with the 32-bit rules.
        let wide = self.a.p.wave64;
        let fact = |r: Reg| i.read(r).map(|v| self.word(v, 0));
        let exec_lo = fact(Reg::S(EXEC));
        let exec_hi = if wide { fact(Reg::S(EXEC + 1)) } else { exec_lo };
        let exec = if exec_lo == exec_hi { exec_lo } else { Some(Unknown) };
        let pair = |op: &Operand| matches!(op, Operand::Scalar { dwords: 2, .. });
        let narrow = match i.name() {
            n if !wide || !matches!(i.fields, Fields::Sop { .. }) => n,
            "s_mov_b64" => "s_mov_b32",
            "s_and_b64" => "s_and_b32",
            "s_andn2_b64" => "s_andn2_b32",
            "s_xor_b64" => "s_xor_b32",
            "s_cselect_b64" => "s_cselect_b32",
            "s_and_saveexec_b64" => "s_and_saveexec_b32",
            n => n,
        };
        let split = wide && narrow != i.name();
        let ops = match &i.fields {
            Fields::Valu(f) => f.src.as_slice(),
            Fields::Sop { src, .. } => src.as_slice(),
            _ => &[],
        };
        let lo = |n: usize| {
            ops.get(n).map_or(Unknown, |o| {
                let x = self.operand(i, o, 0);
                // (a VALU reading a wave64 lane mask: its two words must agree)
                if wide && !split && pair(o) && self.operand_hi(i, o, 0) != x {
                    Unknown
                } else {
                    x
                }
            })
        };
        let hi = |n: usize| ops.get(n).map_or(Unknown, |o| self.operand_hi(i, o, 0));
        let scc = i.read(Reg::Scc).map(|v| self.word(v, 0));
        let (val, condition) =
            self.eval(i, narrow, (lo(0), lo(1), lo(2)), exec_lo, scc, dispatch, pop);
        let val_hi = if split {
            self.eval(i, narrow, (hi(0), hi(1), hi(2)), exec_hi, scc, dispatch, pop).0
        } else {
            val
        };
        let dst = match &i.fields {
            Fields::Sop { dst, .. } => *dst,
            Fields::Valu(f) => f.dst,
            _ => None,
        };
        let is_exec = |r: Reg| r == Reg::S(EXEC) || wide && r == Reg::S(EXEC + 1);
        // The register is a 64-bit result's high word.
        let high = |r: Reg| {
            wide && (r == Reg::S(EXEC + 1)
                || matches!(dst, Some(Operand::Scalar { code, dwords: 2 })
                    if r == Reg::S(code.wrapping_add(1))))
        };
        let either = |x: Option<bool>, y: Option<bool>| Some(x? || y?);
        for (idx, &(reg, w)) in i.writes.iter().enumerate() {
            let (v, ex) = if high(reg) {
                (val_hi, exec_hi)
            } else {
                (val, exec_lo)
            };
            let mut x = if reg == Reg::Scc {
                let truth = condition.or_else(|| match narrow {
                    "s_andn2_b32" | "s_and_b32" => either(self.mask(val), self.mask(val_hi)),
                    "s_and_saveexec_b32" => either(
                        Some(self.mask(val)? && self.mask(exec_lo?)?),
                        Some(self.mask(val_hi)? && self.mask(exec_hi?)?),
                    ),
                    _ => None,
                });
                truth.map_or(Unknown, |c| Int(u32::from(c)))
            } else if narrow == "s_and_saveexec_b32" && !is_exec(reg) {
                ex.unwrap_or(Unknown)
            } else if idx == 0 || high(reg) || narrow == "s_and_saveexec_b32" && is_exec(reg) {
                v
            } else {
                Unknown
            };
            // Lane transfers ignore EXEC. No result of an unmodelled cross-lane
            // operation may become a known zero when the mask is empty.
            if (i.name().starts_with("v_read") || i.name() == "v_writelane_b32")
                && !matches!(reg, Reg::V(_))
            {
                x = Unknown;
            } else if matches!(i.fields, Fields::Valu(_) | Fields::Ds { .. })
                || narrow == "s_and_saveexec_b32" && is_exec(reg)
            {
                let gate = if matches!(reg, Reg::V(_)) { exec } else { ex };
                let enabled = gate.and_then(|v| self.mask(v));
                let old = if matches!(reg, Reg::V(_)) {
                    i.read(reg).map_or(Unknown, |v| self.word(v, 0))
                } else {
                    Int(0)
                };
                x = match enabled {
                    Some(true) => x,
                    Some(false) => old,
                    None if x == old => x,
                    None => Unknown,
                };
            }
            self.words.insert(w, x);
        }
        Some(())
    }
}

fn lds(i: &Inst) -> bool {
    matches!(
        i.fields,
        Fields::Ds { .. } | Fields::Flat { lds: true, .. } | Fields::Buffer { lds: true, .. }
    )
}
fn ds_operands(i: &Inst) -> Option<(Value, Value, u16)> {
    let Fields::Ds {
        gds: false,
        addr: Some(addr),
        ref data,
        offset0,
        offset1,
        ..
    } = i.fields
    else {
        return None;
    };
    Some((
        operand_val(i, &addr)?,
        operand_val(i, data.first()?)?,
        u16::from_le_bytes([offset0, offset1]),
    ))
}

pub(super) fn prefix(
    a: &Analyzer<'_>,
    entry: (usize, usize),
    d: usize,
    bvh: usize,
    root: Value,
    nodes: &HashSet<usize>,
    threads: u32,
) -> Option<RayPrefix> {
    let (pre, h) = entry;
    let at = a.p.blocks[h].offset;
    let why = |what: &str| super::why::<()>(None, || format!("loop B{h}@{at:#x}: root-dispatch peel: {what}"));
    // A different console wave of the group could run past its push before this pop. One
    // console wave is fine, a wave64 one too: it runs on a 32-lane host as two host waves,
    // a console lane a thread, and each lane's sentinel slot is its own (checked below over
    // all 64 lanes), so what the pop reads is the lane's own sentinel, as on the console
    // (where the 64 lanes write and pop in step). Only the first pop is replaced; the
    // rest of the traversal keeps its guest stack or is lifted whole.
    let wave = if a.p.wave64 { 64 } else { 32 };
    if threads == 0 || threads > wave {
        why(&format!("{threads} threads: more than one console wave of {wave}"));
        return None;
    }
    let first_exec = |r: Reg| a.p.blocks[h].insts.iter().find_map(|i| i.read(r));
    let on_entry = |v: Value| match a.defs[v.0 as usize] {
        Some(Def::Phi(b, k)) if b == h => a.p.blocks[h]
            .preds
            .iter()
            .position(|&x| x == pre)
            .map(|n| a.p.blocks[h].phis[k].args[n]),
        Some(_) => Some(v),
        None => None,
    };
    let incoming = on_entry(first_exec(Reg::S(EXEC))?)?;
    let incoming_hi = if a.p.wave64 {
        Some(on_entry(first_exec(Reg::S(EXEC + 1))?)?)
    } else {
        None
    };
    let Some(init) = a.p.blocks[pre].insts.iter().rev().find(|i| lds(i)) else {
        why("no LDS sentinel write in the preheader");
        return None;
    };
    if init.name() != "ds_write_b32"
        || init.read(Reg::S(EXEC)) != Some(incoming)
        || a.p.wave64 && init.read(Reg::S(EXEC + 1)) != incoming_hi
    {
        why("the preheader's last LDS operation is not the sentinel write under the incoming EXEC");
        return None;
    }
    let (stack, data, offset) = ds_operands(init)?;
    if a.p.blocks[d]
        .insts
        .iter()
        .filter(|i| i.name().starts_with("s_cmp"))
        .count()
        > 1
    {
        why("more than one scalar compare in the dispatch block");
        return None;
    }
    // One lane's first iteration in one case: its EXEC and branch decisions, the edges it
    // takes, its sentinel pop.
    type Walk = (Vec<(usize, usize, bool)>, Vec<(usize, usize)>, Option<(usize, usize)>);
    let walk = |f: &mut First, addr: u32| -> Result<Walk, String> {
        let (lane, positive, limit, live) = (f.lane, f.positive, f.limit, f.live);
        let case = || format!("lane {lane} positive {positive} limit {limit} live {live}");
        let (mut pred, mut b) = (pre, h);
        let mut path = Vec::new();
        let mut popped = None;
        let mut decisions = Vec::new();
        let mut taken = Vec::new();
        while nodes.contains(&b) && b != bvh {
            if path.contains(&b) || path.len() >= 16 {
                return Err("the prefix path loops or is longer than 16 blocks".into());
            }
            path.push(b);
            let bb = &a.p.blocks[b];
            let edge = bb.preds.iter().position(|&x| x == pred).ok_or("no edge")?;
            for ph in &bb.phis {
                let x = f.word(ph.args[edge], 0);
                f.words.insert(ph.value, x);
            }
            for (j, i) in bb.insts.iter().enumerate() {
                let pop = lds(i);
                if pop {
                    if popped.is_some() || i.name() != "ds_wrxchg_rtn_b32" {
                        return Err(
                            "an LDS operation in the prefix other than the one sentinel pop".into(),
                        );
                    }
                    let (s, v, k) = ds_operands(i).ok_or("an unknown pop")?;
                    if !matches!(f.word(s, 0), Int(x) if x.checked_add(u32::from(k)) == Some(addr))
                        || f.word(v, 0) != Int(u32::MAX)
                    {
                        return Err("the pop reads another slot than the lane's sentinel".into());
                    }
                    popped = Some((b, j));
                }
                f.run_inst(i, b == d, pop).ok_or("an instruction not run")?;
                if let Some(v) = i.write(Reg::S(EXEC)) {
                    let x = f.word(v, 0);
                    let hi = if a.p.wave64 {
                        i.write(Reg::S(EXEC + 1)).map_or(Unknown, |v| f.word(v, 0))
                    } else {
                        x
                    };
                    if !matches!(x, Incoming | Int(0)) || hi != x {
                        return Err(format!(
                            "EXEC at {:#x} not the incoming mask or empty ({})",
                            i.machine.offset,
                            case()
                        ));
                    }
                    decisions.push((b, j, x == Incoming));
                }
            }
            let next = match bb.exit {
                Exit::Jump(x) => x,
                Exit::Branch { taken, not_taken } => {
                    let last = bb.insts.last().ok_or("an empty block")?;
                    let yes = match last.name() {
                        "s_cbranch_execz" => {
                            let on = |r: Reg| f.mask(f.word(last.read(r)?, 0));
                            let lo = on(Reg::S(EXEC));
                            let hi = if a.p.wave64 { on(Reg::S(EXEC + 1)) } else { lo };
                            let (Some(lo), Some(hi)) = (lo, hi) else {
                                return Err(format!(
                                    "EXEC unknown at the branch {:#x} ({})",
                                    last.machine.offset,
                                    case()
                                ));
                            };
                            !(lo || hi)
                        }
                        "s_cbranch_scc1" => {
                            let scc = last.read(Reg::Scc).map_or(Unknown, |v| f.word(v, 0));
                            if !matches!(scc, Int(0 | 1)) {
                                return Err(format!(
                                    "SCC unknown at the branch {:#x} ({})",
                                    last.machine.offset,
                                    case()
                                ));
                            }
                            scc == Int(1)
                        }
                        _ => return Err("a branch other than execz/scc1 in the prefix".into()),
                    };
                    if yes { taken } else { not_taken }
                }
                _ => return Err("an exit other than a jump or branch in the prefix".into()),
            };
            taken.push((b, next));
            decisions.push((b, next, false));
            pred = b;
            b = next;
        }
        if b == bvh && (!positive || !live || path != [h, d]) {
            return Err(format!(
                "the intersection is reached other than by a live lane with a positive root \
                 through the header and dispatch ({})",
                case()
            ));
        }
        Ok((decisions, taken, popped))
    };
    let mut edges = BTreeMap::<usize, Vec<usize>>::new();
    let mut sentinel_pop = None;
    // Each lane gets a different sentinel slot. Enumerate the low stack-index
    // bits rather than assuming mbcnt is a group-wide thread number.
    let mut slots = HashSet::new();
    let mut uniform = HashMap::new();
    let mut upper_differs = None;
    for lane in 0..wave {
        for positive in [false, true] {
            for limit in [false, true] {
                for live in [false, true] {
                    let mut f = First {
                        a,
                        nodes,
                        root,
                        incoming,
                        incoming_hi,
                        lane,
                        positive,
                        live,
                        limit,
                        words: HashMap::new(),
                    };
                    let Int(base) = f.word(stack, 0) else {
                        why("the sentinel address is not a known per-lane constant");
                        return None;
                    };
                    if f.word(data, 0) != Int(u32::MAX) || base % 4 != 0 {
                        why("the sentinel is not -1 or its address not dword aligned");
                        return None;
                    }
                    let addr = base.checked_add(u32::from(offset))?;
                    if !positive && !limit && !live && !slots.insert(addr) {
                        why("two lanes share a sentinel slot");
                        return None;
                    }
                    // A wave64 null root (the TLAS root word not positive: no structure) on
                    // lanes 32-63. The title's wave64 traversals read the stack depth from
                    // bit 7 of the per-lane stack pointer (lane * 4, 256 bytes a level), so
                    // for those lanes the sentinel pop reads as a return to an outer level
                    // and they go on from a node read out of the TLAS header, where lanes
                    // 0-31 finish with no hit. The root is one word read from one scalar
                    // address (`root_dispatch`), so a wave has a null root in all its lanes
                    // or in none: the upper half is then taken along the lower half's proven
                    // path (no hit), the one place the peel departs from the console's walk.
                    let quirk = a.p.wave64 && !positive && lane >= 32;
                    let key = (positive, limit, live);
                    let (decisions, taken, popped) = match walk(&mut f, addr) {
                        Ok(w) if quirk && uniform.get(&key) != Some(&w.0) => {
                            upper_differs.get_or_insert(format!("lane {lane}: another scalar path"));
                            continue;
                        }
                        Err(e) if quirk => {
                            upper_differs.get_or_insert(e);
                            continue;
                        }
                        Ok(w) => w,
                        Err(e) => {
                            why(&e);
                            return None;
                        }
                    };
                    // A scalar branch observes the entire wave. A set of independent
                    // per-lane paths would not prove what happens in a mixed wave.
                    if let Some(prev) = uniform.get(&key) {
                        if prev != &decisions {
                            why("the lanes of one case take different scalar paths (the wave would not be uniform)");
                            return None;
                        }
                    } else {
                        uniform.insert(key, decisions);
                    }
                    if let Some(p) = popped
                        && sentinel_pop.replace(p).is_some_and(|prev| prev != p)
                    {
                        why("sentinel pops at two places");
                        return None;
                    }
                    for (b, next) in taken {
                        let nexts = edges.entry(b).or_default();
                        if !nexts.contains(&next) {
                            nexts.push(next)
                        }
                    }
                }
            }
        }
    }
    if let Some(e) = upper_differs
        && std::env::var_os("VICTORY_WAVE_WHY").is_some()
    {
        eprintln!(
            "RayQuery peel: loop B{h}@{at:#x}: wave64 null root, lanes 32-63 taken along lanes 0-31's path ({e}) [{}]",
            super::super::lower::rt_label()
        );
    }
    Some(RayPrefix {
        preheader: pre,
        header: h,
        edges,
        sentinel_pop,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_root_and_zero_limit_retain_their_guest_exits() {
        let words = [
            0xbe8c_037e, // s12 = incoming EXEC
            0xd765_0002,
            0x0001_00c1,                               // mbcnt(-1,0)
            (0x1a << 25) | (2 << 17) | (2 << 9) | 130, // v2 = lane * 4
            0x7e02_02c1,
            0xd834_0000,
            0x0000_0102, // per-lane sentinel
            0xbf82_0000, // preheader -> header
            0x7c00_0000 | (0x94 << 17) | 129,
            0xbf88_0002, // root <= 0
            0xbe88_0380,
            0xbf82_0008, // null root returns guest status 0
            0xbefe_030c,
            0xbf0b_8001, // restore EXEC, compare limit <= 0
            0x857e_0c80,
            0xbf88_0002, // s_cselect_b32 exec,0,s12; execz
            0xbe88_0382,
            0xbf82_fff6, // reached intersection, loop back
            0xbe88_0381,
            0xbf82_0000, // skipped traversal returns timeout 1
            0xbf81_0000u32,
        ];
        let bytes = words
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        let p = crate::ir::build(&bytes, false, 4).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        let res = Resources::default();
        let scalar = HashMap::new();
        let a = Analyzer::new(&p, &st, &res, &scalar);
        let root = p.blocks[1].insts[0].read(Reg::V(0)).unwrap();
        let plan = prefix(&a, (0, 1), 3, 4, root, &HashSet::from([1, 3, 4]), 32).unwrap();
        let q = crate::ir::peel_ray_dispatch(&p, &[plan]).unwrap();
        let Exit::Jump(h) = q.blocks[0].exit else {
            panic!("missing peeled header")
        };
        let Exit::Branch {
            taken: d,
            not_taken: null,
        } = q.blocks[h].exit
        else {
            panic!("lost root branch")
        };
        let Exit::Branch {
            taken: timeout,
            not_taken: trace,
        } = q.blocks[d].exit
        else {
            panic!("lost limit branch")
        };
        assert_eq!((null, timeout, trace), (2, 5, 4));
        assert_eq!(
            q.blocks[null].insts[0].machine.words,
            p.blocks[2].insts[0].machine.words
        );
        assert_eq!(
            q.blocks[timeout].insts[0].machine.words,
            p.blocks[5].insts[0].machine.words
        );
    }

    /// The wave64 form of the program above (64-bit EXEC copies and selects, the lane
    /// number `mbcnt_hi(-1, mbcnt_lo(-1, 0))`): peeled the same way for a group of 64, one
    /// console wave; refused for a group of two console waves, and when the sentinel slot is
    /// `mbcnt_lo * 4` alone (lanes 32-63 would share one slot).
    #[test]
    fn wave64_root_dispatch_peels_for_one_console_wave() {
        let program = |hi: bool| {
            let mut words = vec![0xbe8c_047e, 0xd765_0002, 0x0001_00c1]; // s[12:13] = exec; mbcnt_lo
            if hi {
                words.extend([0xd766_0002, 0x0002_04c1]); // v2 = mbcnt_hi(-1, v2)
            }
            words.extend([
                (0x1a << 25) | (2 << 17) | (2 << 9) | 130, // v2 = lane * 4
                0x7e02_02c1,
                0xd834_0000,
                0x0000_0102, // per-lane sentinel
                0xbf82_0000, // preheader -> header
                0x7c00_0000 | (0x94 << 17) | 129,
                0xbf88_0002, // root <= 0
                0xbe88_0380,
                0xbf82_0008, // null root returns guest status 0
                0xbefe_040c, // s_mov_b64 exec, s[12:13]
                0xbf0b_8001, // compare limit <= 0
                0x85fe_0c80, // s_cselect_b64 exec, 0, s[12:13]
                0xbf88_0002, // execz
                0xbe88_0382,
                0xbf82_fff6, // reached intersection, loop back
                0xbe88_0381,
                0xbf82_0000, // skipped traversal returns timeout 1
                0xbf81_0000u32,
            ]);
            let bytes = words.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>();
            crate::ir::build(&bytes, true, 4).unwrap()
        };
        let p = program(true);
        let st = crate::structure::structure(&p).unwrap();
        let res = Resources::default();
        let scalar = HashMap::new();
        let a = Analyzer::new(&p, &st, &res, &scalar);
        let root = p.blocks[1].insts[0].read(Reg::V(0)).unwrap();
        let nodes = HashSet::from([1, 3, 4]);
        assert!(prefix(&a, (0, 1), 3, 4, root, &nodes, 128).is_none());
        let plan = prefix(&a, (0, 1), 3, 4, root, &nodes, 64).unwrap();
        assert_eq!(plan.edges[&1].len(), 2, "both root branches stay");
        assert_eq!(plan.edges[&3].len(), 2, "both limit branches stay");
        let q = crate::ir::peel_ray_dispatch(&p, &[plan]).unwrap();
        let Exit::Jump(h) = q.blocks[0].exit else {
            panic!("missing peeled header")
        };
        let Exit::Branch { taken: d, not_taken: null } = q.blocks[h].exit else {
            panic!("lost root branch")
        };
        let Exit::Branch { taken: timeout, not_taken: trace } = q.blocks[d].exit else {
            panic!("lost limit branch")
        };
        assert_eq!((null, timeout, trace), (2, 5, 4));

        let p = program(false);
        let st = crate::structure::structure(&p).unwrap();
        let a = Analyzer::new(&p, &st, &res, &scalar);
        let root = p.blocks[1].insts[0].read(Reg::V(0)).unwrap();
        assert!(prefix(&a, (0, 1), 3, 4, root, &nodes, 64).is_none(), "shared sentinel slot");
    }
}
