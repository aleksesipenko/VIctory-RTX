//! The geometric normal of the committed triangle (`VICTORY_NATIVE_RT_NORMALS=1`).
//!
//! After a traversal the reflection traces read the hit triangle's three vertices from the
//! title's BVH and compute `n = normalize(cross(normalize(Pi - Pk), normalize(Pj - Pk)))`.
//! An inline ray query has no vertices; the host keeps one unit normal per triangle
//! ([`super::super::shader::SLOT_HIT_NORMALS`]). This module proves that the block is that
//! computation and nothing else, so that the three vertex loads can give `Pk = 0`,
//! `Pi = t1`, `Pj = t2` with `t1`, `t2` unit, orthogonal and `cross(t1, t2)` the host's
//! normal: the title's own arithmetic then returns it.
//!
//! What is proven ([`Analyzer::normal_blocks`]), with `H` the BLAS header's dword 15 and
//! `m` the lane bit of `0x00ffffff < H`:
//! - `H` is read by that compare alone, where `m` is false; replaced by 0 it makes `m`
//!   false in every lane, and every statement below is about the program under `!m`;
//! - the blocks only `m` lanes run (the vertex scaling, the constant matrix) write nothing
//!   that is read outside them, except where it joins a value of the normal's own
//!   computation, and no later lane condition depends on them;
//! - every value that depends on a vertex dword is a node of the expression above for one
//!   assignment of the three loads to `Pi`, `Pj`, `Pk` (sums and products compared up to
//!   order), up to its three results, or is unread;
//! - the result is multiplied by a select of +1.0 / -1.0 on the hit kind `0xfe`: the
//!   title's factor for a front face, which the supplied normal is given too.
//!
//! The slot's rotation byte and all that derives from it or from the slot may only build
//! the three vertex addresses (`BvhTag::Junk` in the metadata analysis).

use super::super::bitcode::{Attr, Tag};
use super::super::shader::{HIT_NORMAL_NONE, SLOT_HIT_NORMALS, SLOT_HIT_TABLES, SLOT_STRIDES_COUNT};
use super::*;

/// Plain per-lane integer arithmetic with one VGPR result and no mask: a result of scratch
/// is scratch whatever the other operands are.
pub(super) fn junk_op(inst: &Inst) -> bool {
    matches!(
        inst.name(),
        "v_lshlrev_b32" | "v_lshrrev_b32" | "v_and_b32" | "v_or_b32" | "v_or3_b32" | "v_add_nc_u32" | "v_bfe_u32" | "v_mul_u32_u24"
    ) && address::plain(inst)
        && matches!(inst.writes.as_slice(), [(Reg::V(_), _)])
}

/// The unit normal a packed dword holds (`victory-gpu`'s `dxr/normal.hlsl`).
#[cfg(test)]
pub(crate) fn unpack(word: u32) -> [f32; 3] {
    let e = [(word & 0xffff) as f32 / 32767.0 - 1.0, (word >> 16) as f32 / 32767.0 - 1.0];
    let mut n = [e[0], e[1], 1.0 - e[0].abs() - e[1].abs()];
    if n[2] < 0.0 {
        let sign = |v: f32| if v >= 0.0 { 1.0 } else { -1.0 };
        n = [(1.0 - e[1].abs()) * sign(e[0]), (1.0 - e[0].abs()) * sign(e[1]), n[2]];
    }
    let r = 1.0 / (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    [n[0] * r, n[1] * r, n[2] * r]
}

/// `t1`, `t2`: unit, orthogonal, `cross(t1, t2) = n` for a unit `n`, without a branch
/// (Duff et al., "Building an Orthonormal Basis, Revisited"). What [`emit_vertices`] emits.
#[cfg(test)]
pub(crate) fn basis(n: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let sign = if n[2] >= 0.0 { 1.0f32 } else { -1.0 };
    let a = -1.0 / (sign + n[2]);
    let b = n[0] * n[1] * a;
    ([1.0 + sign * n[0] * n[0] * a, sign * b, -sign * n[0]], [b, sign + n[1] * n[1] * a, -n[1]])
}

/// The vertices of a committed triangle hit as the proven block reads them: `t1` (three
/// dwords, `Pi`) and `t2` (`Pj`) of the host's normal for the hit of `rq` on the top level at
/// view-heap slot `slot`, the normal turned over with `negate`; six zeros where the host
/// has no normal (`Pk` is zero always). Straight-line code in `block`.
pub(crate) fn emit_vertices(s: &mut Shader, block: usize, rq: RayQuery, slot: V, negate: bool) -> [V; 6] {
    let (i32t, f32t) = (s.t.i32, s.t.f32);
    let none = s.m.i32(HIT_NORMAL_NONE);
    let zero = s.m.i32(0);
    let tables = s.root_srv_handle(SLOT_HIT_TABLES);
    let pool = s.root_srv_handle(SLOT_HIT_NORMALS);
    let word = |s: &mut Shader, h: V, index: V| {
        let two = s.m.i32(2);
        let byte = s.m.bin(block, Bin::Shl, index, two);
        let (u, mask, align) = (s.m.undef(i32t), s.m.i8(1), s.m.i32(4));
        let r = s.op(block, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h, byte, u, mask, align]);
        let x = s.m.extract(block, r, 0);
        s.m.cast(block, Cast::Bitcast, x, i32t)
    };
    // Inside the table whatever the index: a root view has no bounds of its own.
    let last = s.m.i32(SLOT_STRIDES_COUNT - 1);
    let slot = s.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[slot, last]);
    s.m.tag(slot, Tag::Clamp);
    let table = word(s, tables, slot);
    let mut ok = s.m.cmp(block, pred::NE, table, none);
    // (an index of nothing reads dword 0, which both buffers have)
    let next = |s: &mut Shader, base: V, index: V, ok: &mut V| {
        let at = s.m.bin(block, Bin::Add, base, index);
        let at = s.m.select(block, *ok, at, zero);
        let w = word(s, pool, at);
        let some = s.m.cmp(block, pred::NE, w, none);
        *ok = s.m.bin(block, Bin::And, *ok, some);
        w
    };
    let instance = rq.integer(s, block, rq_op::COMMITTED_INSTANCE_INDEX);
    let slice = next(s, table, instance, &mut ok);
    let geometry = rq.integer(s, block, rq_op::COMMITTED_GEOMETRY_INDEX);
    let first = next(s, slice, geometry, &mut ok);
    let primitive = rq.integer(s, block, rq_op::COMMITTED_PRIMITIVE_INDEX);
    let start = s.m.bin(block, Bin::Add, slice, first);
    let packed = next(s, start, primitive, &mut ok);

    let (one, minus) = (s.m.f32(1.0f32.to_bits()), s.m.f32((-1.0f32).to_bits()));
    let fzero = s.m.f32(0);
    let mul = |s: &mut Shader, a: V, b: V| s.m.bin(block, Bin::Mul, a, b);
    let add = |s: &mut Shader, a: V, b: V| s.m.bin(block, Bin::Add, a, b);
    let sub = |s: &mut Shader, a: V, b: V| s.m.bin(block, Bin::Sub, a, b);
    let abs = |s: &mut Shader, a: V| s.op(block, "unary.f32", Attr::ReadNone, f32t, 6, &[a]);
    let sign = |s: &mut Shader, a: V| {
        let c = s.m.cmp(block, pred::OGE, a, fzero);
        s.m.select(block, c, one, minus)
    };
    let low = s.m.i32(0xffff);
    let sixteen = s.m.i32(16);
    let scale = s.m.f32(32767.0f32.to_bits());
    let half = |s: &mut Shader, bits: V| {
        let f = s.m.cast(block, Cast::UiToFp, bits, f32t);
        let f = s.m.bin(block, Bin::SDiv, f, scale);
        sub(s, f, one)
    };
    let lo = s.m.bin(block, Bin::And, packed, low);
    let hi = s.m.bin(block, Bin::LShr, packed, sixteen);
    let (ex, ey) = (half(s, lo), half(s, hi));
    let (ax, ay) = (abs(s, ex), abs(s, ey));
    let z = sub(s, one, ax);
    let z = sub(s, z, ay);
    let under = s.m.cmp(block, pred::OLT, z, fzero);
    let fold = |s: &mut Shader, other: V, own: V| {
        let m = sub(s, one, other);
        let sg = sign(s, own);
        let v = mul(s, m, sg);
        s.m.select(block, under, v, own)
    };
    let (x, y) = (fold(s, ay, ex), fold(s, ax, ey));
    let (xx, yy, zz) = (mul(s, x, x), mul(s, y, y), mul(s, z, z));
    let len = add(s, xx, yy);
    let len = add(s, len, zz);
    let len = s.op(block, "unary.f32", Attr::ReadNone, f32t, 24, &[len]);
    let r = s.m.bin(block, Bin::SDiv, if negate { minus } else { one }, len);
    let n = [mul(s, x, r), mul(s, y, r), mul(s, z, r)];
    // (`basis`)
    let sg = sign(s, n[2]);
    let d = add(s, sg, n[2]);
    let a = s.m.bin(block, Bin::SDiv, minus, d);
    let xy = mul(s, n[0], n[1]);
    let b = mul(s, xy, a);
    let sx = mul(s, sg, n[0]);
    let sxx = mul(s, sx, n[0]);
    let sxxa = mul(s, sxx, a);
    let t1x = add(s, one, sxxa);
    let t1y = mul(s, sg, b);
    let t1z = sub(s, fzero, sx);
    let yy = mul(s, n[1], n[1]);
    let yya = mul(s, yy, a);
    let t2y = add(s, sg, yya);
    let t2z = sub(s, fzero, n[1]);
    [t1x, t1y, t1z, b, t2y, t2z].map(|f| {
        let bits = s.m.cast(block, Cast::Bitcast, f, i32t);
        s.m.select(block, ok, bits, zero)
    })
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum Expr {
    /// Dword `1` of vertex load `0` (in instruction order).
    Leaf(u8, u8),
    Neg(u32),
    Rsq(u32),
    Mul(u32, u32),
    Sum(Vec<u32>),
}

/// Hash-consed float expressions; sums and products up to order, signs pulled outward.
#[derive(Default)]
struct Arena {
    nodes: Vec<Expr>,
    ids: HashMap<Expr, u32>,
}

impl Arena {
    fn id(&mut self, e: Expr) -> u32 {
        if let Some(&i) = self.ids.get(&e) {
            return i;
        }
        self.nodes.push(e.clone());
        self.ids.insert(e, self.nodes.len() as u32 - 1);
        self.nodes.len() as u32 - 1
    }
    fn neg(&mut self, x: u32) -> u32 {
        match self.nodes[x as usize].clone() {
            Expr::Neg(y) => y,
            Expr::Sum(terms) => {
                let terms = terms.into_iter().map(|t| self.neg(t)).collect();
                self.sum(terms)
            }
            _ => self.id(Expr::Neg(x)),
        }
    }
    fn mul(&mut self, a: u32, b: u32) -> u32 {
        let strip = |s: &Self, x: u32| match s.nodes[x as usize] {
            Expr::Neg(y) => (y, true),
            _ => (x, false),
        };
        let ((a, na), (b, nb)) = (strip(self, a), strip(self, b));
        let m = self.id(Expr::Mul(a.min(b), a.max(b)));
        if na != nb { self.neg(m) } else { m }
    }
    fn sum(&mut self, terms: Vec<u32>) -> u32 {
        let mut flat = Vec::new();
        for t in terms {
            match &self.nodes[t as usize] {
                Expr::Sum(inner) => flat.extend(inner.iter().copied()),
                _ => flat.push(t),
            }
        }
        flat.sort_unstable();
        self.id(Expr::Sum(flat))
    }
    fn rsq(&mut self, x: u32) -> u32 {
        self.id(Expr::Rsq(x))
    }
    /// `normalize(cross(normalize(Pi - Pk), normalize(Pj - Pk)))` for loads `i`, `j`, `k`.
    fn expected(&mut self, [i, j, k]: [u8; 3]) -> [u32; 3] {
        let unit = |s: &mut Self, v: [u32; 3]| {
            let sq = v.map(|c| s.mul(c, c));
            let len = s.sum(sq.to_vec());
            let r = s.rsq(len);
            v.map(|c| s.mul(c, r))
        };
        let edge = |s: &mut Self, from: u8| {
            [0u8, 1, 2].map(|c| {
                let (p, q) = (s.id(Expr::Leaf(from, c)), s.id(Expr::Leaf(k, c)));
                let q = s.neg(q);
                s.sum(vec![p, q])
            })
        };
        let (a, b) = (edge(self, i), edge(self, j));
        let (a, b) = (unit(self, a), unit(self, b));
        let cross = [(1, 2), (2, 0), (0, 1)].map(|(u, v)| {
            let (p, q) = (self.mul(a[u], b[v]), self.mul(a[v], b[u]));
            let q = self.neg(q);
            self.sum(vec![p, q])
        });
        unit(self, cross)
    }
    fn closure(&self, roots: &[u32]) -> HashSet<u32> {
        let mut seen = HashSet::new();
        let mut work = roots.to_vec();
        while let Some(x) = work.pop() {
            if !seen.insert(x) {
                continue;
            }
            match &self.nodes[x as usize] {
                Expr::Leaf(..) => {}
                Expr::Neg(y) | Expr::Rsq(y) => work.push(*y),
                Expr::Mul(a, b) => work.extend([*a, *b]),
                Expr::Sum(t) => work.extend(t.iter().copied()),
            }
        }
        seen
    }
}

/// What a value is, as an expression of the vertex dwords, in the lanes `facts` hold in.
struct Eval<'x, 'a> {
    a: &'x Analyzer<'a>,
    scope: &'x HashSet<usize>,
    facts: Vec<(Bool, bool)>,
    leaves: HashMap<Value, (u8, u8)>,
    arena: Arena,
    memo: HashMap<Value, Option<u32>>,
}

impl Eval<'_, '_> {
    fn feasible(&self, b: usize, guard: Option<Bool>) -> bool {
        let mut all = self.facts.clone();
        all.push((self.a.st.reach[b], true));
        all.extend(guard.map(|g| (g, true)));
        self.a.bools_meet(&all)
    }

    fn eval(&mut self, v: Value, depth: u32) -> Option<u32> {
        if let Some(&(l, c)) = self.leaves.get(&v) {
            return Some(self.arena.id(Expr::Leaf(l, c)));
        }
        if let Some(&known) = self.memo.get(&v) {
            return known;
        }
        if depth > 96 {
            return None;
        }
        self.memo.insert(v, None);
        let found = self.compute(v, depth);
        self.memo.insert(v, found);
        found
    }

    fn compute(&mut self, v: Value, depth: u32) -> Option<u32> {
        let a = self.a;
        match a.defs.get(v.0 as usize).copied().flatten()? {
            Def::Phi(b, i) if self.scope.contains(&b) => {
                let mut out = None;
                for (&p, &arg) in a.p.blocks[b].preds.iter().zip(&a.p.blocks[b].phis[i].args) {
                    if !a.bools_meet(&a.edge_facts(p, b, &self.facts)) {
                        continue;
                    }
                    let id = self.eval(arg, depth + 1)?;
                    if out.replace(id).is_some_and(|o| o != id) {
                        return None;
                    }
                }
                out
            }
            Def::Inst(b, i) if self.scope.contains(&b) => {
                let inst = &a.p.blocks[b].insts[i];
                let guard = a.st.guards[b][i];
                let Fields::Valu(f) = &inst.fields else {
                    return None;
                };
                let reg = a.value_reg(v)?;
                if !self.feasible(b, None) {
                    return None;
                }
                if !self.feasible(b, guard) {
                    // A masked write no lane runs: the word before it.
                    return self.eval(inst.read(reg)?, depth + 1);
                }
                if guard.is_some()
                    || f.abs != 0
                    || f.opsel != 0
                    || f.clamp
                    || f.omod != 0
                    || f.sdwa.is_some()
                    || f.dpp.is_some()
                    || !matches!(inst.writes.as_slice(), [(Reg::V(_), _)])
                {
                    return None;
                }
                let n = inst.name();
                let count = match n {
                    "v_mov_b32" | "v_rsq_f32" => 1,
                    "v_sub_f32" | "v_subrev_f32" | "v_add_f32" | "v_mul_f32" | "v_mac_f32" => 2,
                    "v_mad_f32" => 3,
                    _ => return None,
                };
                if f.src.len() < count || n == "v_mov_b32" && f.neg != 0 {
                    return None;
                }
                let mut x = Vec::with_capacity(count);
                for k in 0..count {
                    let id = self.eval(operand_val(inst, &f.src[k])?, depth + 1)?;
                    x.push(if f.neg >> k & 1 == 1 { self.arena.neg(id) } else { id });
                }
                let ar = &mut self.arena;
                Some(match n {
                    "v_mov_b32" => x[0],
                    "v_rsq_f32" => ar.rsq(x[0]),
                    "v_sub_f32" => {
                        let m = ar.neg(x[1]);
                        ar.sum(vec![x[0], m])
                    }
                    "v_subrev_f32" => {
                        let m = ar.neg(x[0]);
                        ar.sum(vec![x[1], m])
                    }
                    "v_add_f32" => ar.sum(vec![x[0], x[1]]),
                    "v_mul_f32" => ar.mul(x[0], x[1]),
                    "v_mad_f32" => {
                        let m = ar.mul(x[0], x[1]);
                        ar.sum(vec![m, x[2]])
                    }
                    _ => {
                        let m = self.arena.mul(x[0], x[1]);
                        let old = self.eval(inst.read(reg)?, depth + 1)?;
                        self.arena.sum(vec![old, m])
                    }
                })
            }
            _ => None,
        }
    }
}

const ONE: u32 = 0x3f80_0000;
const MINUS_ONE: u32 = 0xbf80_0000;

impl Analyzer<'_> {
    /// `v` (met in block `b`) has no reader the lowering keeps.
    pub(super) fn normal_scratch_dead(
        &self,
        v: Value,
        b: usize,
        collapsed_exit: Option<(usize, usize, &HashSet<usize>)>,
        lifted: &[RayLoop],
        lifted_blocks: &HashSet<usize>,
    ) -> bool {
        let Some((_, _, loop_all)) = collapsed_exit else {
            return false;
        };
        let reach = self.st.reach[b];
        self.post_uses_from(v, reach, vec![(reach, true)], loop_all, lifted, lifted_blocks, |_, _| false)
    }

    /// Proves every geometric-normal block among `loads` (module comment) and gives its
    /// vertex loads their roles; `Err`: what was not as described.
    pub(super) fn normal_blocks(
        &self,
        scope: &HashSet<usize>,
        loads: &mut HashMap<Site, RayMetaKind>,
        collapsed_exit: Option<(usize, usize, &HashSet<usize>)>,
        lifted: &[RayLoop],
        lifted_blocks: &HashSet<usize>,
    ) -> Result<(), String> {
        let Some((_, _, loop_all)) = collapsed_exit else {
            return Err("not behind a traversal's exit".into());
        };
        let mut blocks: Vec<usize> = loads
            .iter()
            .filter(|(_, k)| matches!(k, RayMetaKind::HitVertex { .. } | RayMetaKind::BlasHeaderZero))
            .map(|(s, _)| s.0)
            .collect();
        blocks.sort_unstable();
        blocks.dedup();
        for b in blocks {
            let of = |want: fn(&RayMetaKind) -> bool| {
                let mut at: Vec<usize> = loads.iter().filter(|(s, k)| s.0 == b && want(k)).map(|(s, _)| s.1).collect();
                at.sort_unstable();
                at
            };
            let vertices = of(|k| matches!(k, RayMetaKind::HitVertex { .. }));
            let header = of(|k| matches!(k, RayMetaKind::BlasHeaderZero));
            let at = self.p.blocks[b].offset;
            let (&[v0, v1, v2], &[h]) = (vertices.as_slice(), header.as_slice()) else {
                return Err(format!("B{b}@{at:#x} has {} vertex loads and {} header loads", vertices.len(), header.len()));
            };
            if [v0, v1, v2, h].iter().any(|&i| self.st.guards[b][i].is_some()) {
                return Err(format!("B{b}@{at:#x}: a predicated load"));
            }
            let insts = &self.p.blocks[b].insts;
            let head = insts[h].writes[0].1;
            // The one reader of the header dword: `0x00ffffff < H`.
            let mut compares = self.uses[head.0 as usize].iter().filter_map(|&(ub, j)| {
                let j = j.filter(|_| ub == b)?;
                let c = &insts[j];
                let (x, y) = two_src_operands(c)?;
                (c.name() == "v_cmp_lt_u32"
                    && address::plain(c)
                    && self.st.guards[b][j].is_none()
                    && const_operand(x) == Some(0x00ff_ffff)
                    && operand_val(c, y) == Some(head))
                .then_some(j)
            });
            let (Some(cmp), None) = (compares.next(), compares.next()) else {
                return Err(format!("B{b}@{at:#x}: the header dword is not tested once against 0x00ffffff"));
            };
            let Some(&m) = self.st.masks.get(&insts[cmp].writes[0].1) else {
                return Err(format!("B{b}@{at:#x}: the header test is not a lane mask"));
            };
            let reach = self.st.reach[b];
            let facts = vec![(m, false)];
            if !self.bools_meet(&[(reach, true), (m, false)]) || !self.bools_meet(&[(reach, true), (m, true)]) {
                return Err(format!("B{b}@{at:#x}: the header test is decided before it"));
            }
            if !self.post_uses_from(head, reach, vec![(reach, true), (m, false)], loop_all, lifted, lifted_blocks, |site, _| site == (b, cmp)) {
                return Err(format!("B{b}@{at:#x}: the header dword is read beside its test"));
            }
            // The blocks only `m` lanes run.
            let dead: HashSet<usize> =
                scope.iter().copied().filter(|&x| !self.bools_meet(&[(self.st.reach[x], true), (m, false)])).collect();
            if !self.has_no_forbidden_side_effects(&dead) {
                return Err(format!("B{b}@{at:#x}: a store in the scaled path"));
            }

            let mut ev = Eval { a: self, scope, facts: facts.clone(), leaves: HashMap::new(), arena: Arena::default(), memo: HashMap::new() };
            for (l, &j) in [v0, v1, v2].iter().enumerate() {
                let [x, y, z] = insts[j].writes.as_slice() else {
                    return Err(format!("B{b}@{at:#x}: a vertex load of {} dwords", insts[j].writes.len()));
                };
                for (c, w) in [x, y, z].into_iter().enumerate() {
                    ev.leaves.insert(w.1, (l as u8, c as u8));
                }
            }
            // The three results: products that are the expression, for one assignment.
            let mut order: Vec<usize> = scope.iter().copied().filter(|x| !dead.contains(x)).collect();
            order.sort_unstable();
            let mut products: Vec<(Value, u32)> = Vec::new();
            for &x in &order {
                for inst in &self.p.blocks[x].insts {
                    if inst.name() == "v_mul_f32"
                        && let Some(&(_, w)) = inst.writes.first()
                        && let Some(id) = ev.eval(w, 0)
                    {
                        products.push((w, id));
                    }
                }
            }
            let mut found = None;
            for perm in [[0u8, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
                let roots = ev.arena.expected(perm);
                if roots.iter().all(|r| products.iter().any(|p| p.1 == *r)) && found.replace((perm, roots)).is_some() {
                    return Err(format!("B{b}@{at:#x}: two assignments of the vertices fit"));
                }
            }
            let Some((perm, roots)) = found else {
                return Err(format!("B{b}@{at:#x}: no normalize(cross(normalize(Pi - Pk), normalize(Pj - Pk))) of the three loads"));
            };
            let mut nodes = ev.arena.closure(&roots);
            // (a sum on its way: some of the terms of a sum of the expression)
            let sums: Vec<Vec<u32>> = nodes
                .iter()
                .filter_map(|&x| match &ev.arena.nodes[x as usize] {
                    Expr::Sum(t) => Some(t.clone()),
                    _ => None,
                })
                .collect();
            for (x, e) in ev.arena.nodes.iter().enumerate() {
                if let Expr::Sum(part) = e
                    && sums.iter().any(|whole| {
                        let mut rest = whole.clone();
                        part.iter().all(|t| rest.iter().position(|r| r == t).map(|at| rest.swap_remove(at)).is_some())
                    })
                {
                    nodes.insert(x as u32);
                }
            }
            let unread = |q: Value, at: usize, strict: bool| {
                let r = self.st.reach[at];
                let start = if strict { vec![(r, true), (m, false)] } else { vec![(r, true)] };
                self.post_uses_from(q, r, start, loop_all, lifted, lifted_blocks, |site, _| !strict && dead.contains(&site.0))
            };
            // Whatever depends on a vertex dword is of the expression, up to its results.
            let mut work: Vec<Value> = ev.leaves.keys().copied().collect();
            let mut seen: HashSet<Value> = work.iter().copied().collect();
            while let Some(v) = work.pop() {
                if ev.eval(v, 0).is_some_and(|id| roots.contains(&id)) {
                    continue;
                }
                for &(ub, site) in &self.uses[v.0 as usize] {
                    if !scope.contains(&ub) {
                        continue;
                    }
                    let mut next = Vec::new();
                    match site {
                        None => {
                            for phi in &self.p.blocks[ub].phis {
                                if self.p.blocks[ub]
                                    .preds
                                    .iter()
                                    .zip(&phi.args)
                                    .any(|(&p, &arg)| arg == v && self.bools_meet(&self.edge_facts(p, ub, &facts)))
                                {
                                    next.push((phi.value, true));
                                }
                            }
                        }
                        Some(j) => {
                            let inst = &self.p.blocks[ub].insts[j];
                            let guard = self.st.guards[ub][j];
                            if !ev.feasible(ub, guard) {
                                continue;
                            }
                            let ops = operand_reads(self.p, inst);
                            if inst.reads.iter().any(|&(r, rv)| rv == v && ops.contains(&r)) {
                                next.extend(inst.writes.iter().map(|w| (w.1, false)));
                                if inst.writes.is_empty() {
                                    return Err(format!("a vertex is read at {:#x} ({})", inst.machine.offset, inst.name()));
                                }
                            } else if guard.is_some() {
                                next.extend(inst.reads.iter().filter(|r| r.1 == v).filter_map(|r| inst.write(r.0)).map(|w| (w, true)));
                            }
                        }
                    }
                    for (w, may_be_unread) in next {
                        if ev.eval(w, 0).is_some_and(|id| nodes.contains(&id)) {
                            if seen.insert(w) {
                                work.push(w);
                            }
                        } else if !(may_be_unread && unread(w, ub, true)) {
                            return Err(format!("{} depends on a vertex and is not of the normal", self.describe(w)));
                        }
                    }
                }
            }
            // What the `m` blocks write is read in them alone, or joins a value of the
            // expression (which the lowering then has without them).
            let mut written: HashSet<Value> = HashSet::new();
            for &x in &dead {
                for inst in &self.p.blocks[x].insts {
                    for &(_, w) in &inst.writes {
                        written.insert(w);
                        for &(ub, site) in &self.uses[w.0 as usize] {
                            if dead.contains(&ub) || !scope.contains(&ub) {
                                continue;
                            }
                            let joined: Vec<Value> = match site {
                                None => self.p.blocks[ub].phis.iter().filter(|p| p.args.contains(&w)).map(|p| p.value).collect(),
                                Some(j) => {
                                    let user = &self.p.blocks[ub].insts[j];
                                    let ops = operand_reads(self.p, user);
                                    if user.reads.iter().any(|&(r, rv)| rv == w && ops.contains(&r)) {
                                        return Err(format!("{} of the scaled path is read at {:#x}", self.describe(w), user.machine.offset));
                                    }
                                    if self.st.guards[ub][j].is_none() {
                                        continue;
                                    }
                                    user.reads.iter().filter(|r| r.1 == w).filter_map(|r| user.write(r.0)).collect()
                                }
                            };
                            for q in joined {
                                if !ev.eval(q, 0).is_some_and(|id| nodes.contains(&id)) && !unread(q, ub, false) {
                                    return Err(format!("{} of the scaled path is read behind {}", self.describe(w), self.describe(q)));
                                }
                            }
                        }
                    }
                }
            }
            // No lane condition outside them is made of their masks.
            loop {
                let n = written.len();
                for (&pv, args) in &self.st.phi_masks {
                    if args.iter().any(|&mb| self.st.bools.support(mb).into_iter().filter_map(atom_value).any(|v| written.contains(&v))) {
                        written.insert(pv);
                    }
                }
                if written.len() == n {
                    break;
                }
            }
            let mut checked: HashSet<Bool> = HashSet::new();
            for &x in &order {
                for cond in std::iter::once(self.st.reach[x]).chain(self.st.guards[x].iter().flatten().copied()) {
                    if checked.insert(cond)
                        && self.st.bools.support(cond).into_iter().filter_map(atom_value).any(|v| written.contains(&v))
                    {
                        return Err(format!("B{x}@{:#x} runs by a mask of the scaled path", self.p.blocks[x].offset));
                    }
                }
            }
            // The title's factor for a front face.
            let mut linear: HashSet<Value> = products.iter().filter(|p| roots.contains(&p.1)).map(|p| p.0).collect();
            let mut work: Vec<Value> = linear.iter().copied().collect();
            while let Some(v) = work.pop() {
                if linear.len() > 4096 {
                    break;
                }
                for &(ub, site) in &self.uses[v.0 as usize] {
                    if !scope.contains(&ub) {
                        continue;
                    }
                    let out: Vec<Value> = match site {
                        None => self.p.blocks[ub].phis.iter().filter(|p| p.args.contains(&v)).map(|p| p.value).collect(),
                        Some(j) => {
                            let inst = &self.p.blocks[ub].insts[j];
                            if !matches!(inst.name(), "v_mov_b32" | "v_mul_f32" | "v_mac_f32" | "v_mad_f32" | "v_add_f32" | "v_sub_f32") {
                                continue;
                            }
                            inst.writes.iter().map(|w| w.1).collect()
                        }
                    };
                    for w in out {
                        if linear.insert(w) {
                            work.push(w);
                        }
                    }
                }
            }
            let mut front: Option<bool> = None;
            for &x in &order {
                for inst in &self.p.blocks[x].insts {
                    let Fields::Valu(f) = &inst.fields else { continue };
                    let [no, yes, mask] = f.src.as_slice() else { continue };
                    if inst.name() != "v_cndmask_b32" || !address::plain(inst) {
                        continue;
                    }
                    let positive = match (const_operand(no), const_operand(yes)) {
                        (Some(MINUS_ONE), Some(ONE)) => true,
                        (Some(ONE), Some(MINUS_ONE)) => false,
                        _ => continue,
                    };
                    let kind = operand_val(inst, mask).and_then(|mv| self.def_inst(mv)).is_some_and(|(_, c)| {
                        c.name() == "v_cmp_eq_u32" && address::plain(c) && has_const_operand(c, 0xfe)
                    });
                    let Some(&(_, sel)) = inst.writes.first() else { continue };
                    let scales = self.uses[sel.0 as usize].iter().any(|&(ub, j)| {
                        j.is_some_and(|j| {
                            let user = &self.p.blocks[ub].insts[j];
                            user.name() == "v_mul_f32" && other_val_arg(user, sel).is_some_and(|o| linear.contains(&o))
                        })
                    });
                    if kind && scales && front.replace(positive).is_some_and(|p| p != positive) {
                        return Err(format!("B{b}@{at:#x}: two signs for a front face"));
                    }
                }
            }
            let Some(front) = front else {
                return Err(format!("B{b}@{at:#x}: the normal is not multiplied by a sign of the hit kind"));
            };
            let negate = !front ^ self.normal_flip;
            why(None::<()>, || {
                format!(
                    "geometric normal at B{b}@{at:#x}: Pi, Pj, Pk are vertex loads {perm:?} (in order), front-face factor {}, supplied {}",
                    if front { "+1" } else { "-1" },
                    if negate { "-n" } else { "+n" }
                )
            });
            for (role, load) in [(1u8, perm[0]), (2, perm[1]), (0, perm[2])] {
                loads.insert((b, [v0, v1, v2][load as usize]), RayMetaKind::HitVertex { role, negate });
            }
        }
        if loads.values().any(|k| matches!(k, RayMetaKind::HitVertex { role: u8::MAX, .. })) {
            return Err("a vertex load outside a proven block".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    }
    fn unit(a: [f32; 3]) -> [f32; 3] {
        let r = 1.0 / (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
        a.map(|c| c * r)
    }

    /// The title's arithmetic over the synthetic vertices (`Pk = 0`, `Pi = t1`, `Pj = t2`)
    /// gives the normal back, for every packed word of a coarse sweep and the poles.
    #[test]
    fn the_titles_arithmetic_over_the_basis_returns_the_normal() {
        let mut worst = 0.0f32;
        let mut words: Vec<u32> = Vec::new();
        for x in (0..=65534u32).step_by(257) {
            for y in (0..=65534u32).step_by(257) {
                words.push(x | y << 16);
            }
        }
        words.extend([0, 65534, 65534 << 16, 65534 | 65534 << 16, 32767 | 32767 << 16, 32767, 32767 << 16]);
        for w in words {
            let n = unpack(w);
            assert!((n[0] * n[0] + n[1] * n[1] + n[2] * n[2] - 1.0).abs() < 1e-5, "{w:#x}: {n:?}");
            let (t1, t2) = basis(n);
            let zero = [0.0f32; 3];
            let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
            let got = unit(cross(unit(sub(t1, zero)), unit(sub(t2, zero))));
            for c in 0..3 {
                assert!(got[c].is_finite(), "{w:#x}: {got:?}");
                worst = worst.max((got[c] - n[c]).abs());
            }
        }
        assert!(worst < 2e-6, "{worst}");
    }

    /// The expression is found whatever the order of sums and products, and each
    /// assignment of the loads has its own.
    #[test]
    fn the_expression_tells_the_roles_apart() {
        let mut a = Arena::default();
        let all = [[0u8, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]].map(|p| a.expected(p));
        for (i, x) in all.iter().enumerate() {
            for y in &all[i + 1..] {
                assert_ne!(x, y);
                assert!(x.iter().all(|r| !y.contains(r)));
            }
        }
        // (a - b) built as -(b - a), products the other way round: the same node
        let (p, q) = (a.id(Expr::Leaf(0, 0)), a.id(Expr::Leaf(1, 0)));
        let nq = a.neg(q);
        let d = a.sum(vec![p, nq]);
        let np = a.neg(p);
        let e = a.sum(vec![q, np]);
        assert_eq!(a.neg(e), d);
        assert_eq!(a.mul(d, p), a.mul(p, d));
        // a sign comes out of a product (not out of a sum: such a form is not matched)
        let (m, pd) = (a.mul(np, d), a.mul(p, d));
        assert_eq!(m, a.neg(pd));
    }
}
