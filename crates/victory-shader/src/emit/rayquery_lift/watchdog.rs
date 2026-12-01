//! Only hide a completed traversal's software step count if every observable
//! use is the very unsigned timeout test that terminates the guest traversal.
use super::*;

impl Analyzer<'_> {
    pub(super) fn completed_watchdog(
        &self,
        root: Value,
        nodes: &HashSet<usize>,
        removed: &HashSet<usize>,
        header: usize,
    ) -> Option<Vec<Site>> {
        let Some(reg @ Reg::V(_)) = self.value_reg(root) else {
            return None;
        };
        let mut todo = vec![root];
        let mut family = HashSet::new();
        let (mut init, mut increment) = (false, false);
        while let Some(v) = todo.pop() {
            if !family.insert(v) {
                continue;
            }
            let def = self.defs[v.0 as usize]?;
            match def {
                Def::Phi(b, k) if nodes.contains(&b) => {
                    let ph = &self.p.blocks[b].phis[k];
                    if ph.reg != reg {
                        return None;
                    }
                    for (&pred, &arg) in self.p.blocks[b].preds.iter().zip(&ph.args) {
                        if b == header && !nodes.contains(&pred) {
                            if self.eval_const(arg, 0) != Some(0) {
                                return None;
                            }
                            init = true;
                        } else {
                            todo.push(arg)
                        }
                    }
                }
                Def::Inst(b, j) if nodes.contains(&b) => {
                    let i = &self.p.blocks[b].insts[j];
                    if !address::plain(i)
                        || i.write(reg) != Some(v)
                        || i.writes.first().map(|w| w.1) != Some(v)
                    {
                        return None;
                    }
                    let src = match i.name() {
                        "v_add_nc_u32" | "v_add_co_u32" => {
                            increment = true;
                            other_val_from_const_op(i, 1)
                        }
                        "v_mov_b32" => single_reg_src(i),
                        _ => return None,
                    };
                    let src = src?;
                    todo.push(src);
                    if self.st.guards[b][j].is_some() {
                        let old = i.read(reg)?;
                        todo.push(old)
                    }
                }
                _ if self.eval_const(v, 0) == Some(0) => {}
                _ => return None,
            }
        }
        if !init || !increment {
            return None;
        }
        let mut limits = HashSet::new();
        for &b in nodes {
            let bb = &self.p.blocks[b];
            if bb.insts.last().is_none_or(|i| i.name() != "s_cbranch_scc1") {
                continue;
            }
            if let Some((count, limit, strict)) = self.latch_limit(b)
                && family.contains(&count)
            {
                limits.insert((limit, strict));
            }
        }
        if limits.is_empty() {
            return None;
        }

        let mut compared = false;
        let mut dynamic = Vec::new();
        let valid =
            self.post_uses_match(root, removed, header, &self.with_lifted.0, &self.with_lifted.1, |(b, j), v| {
                let Some((count, limit, strict)) =
                    self.watchdog_compare(&self.p.blocks[b].insts[j])
                else {
                    return false;
                };
                if count != v || !limits.contains(&(limit, strict)) {
                    return false;
                }
                if !strict && !matches!(limit, Word::Imm(k) if k != 0) {
                    if self.post_path.is_none() || !self.native_count(v, &family, nodes, 0) {
                        return false;
                    }
                    if !dynamic.contains(&(b, j)) {
                        dynamic.push((b, j));
                    }
                }
                compared = true;
                true
            });
        (valid && compared).then_some(dynamic)
    }

    /// A per-lane copy of the wave's step count: every definition of the register in
    /// the traversal is `v_mov_b32 v, s` of a scalar counted up by one a pass from zero
    /// (each lane that is in a pass takes the pass's number), the traversal's own latch
    /// tests that scalar against a limit, and after the traversal the copy is read only
    /// by the unsigned test `limit <= copy` (or `<`; with an immediate also
    /// `limit - 1 < copy`) against that limit: "this lane's traversal ran out of steps". A hardware traversal runs to its end, so the lanes it
    /// traced take a count of zero: the test then says what the guest's says of a
    /// traversal that ended within its steps (and, as the guest, "ran out" for a limit
    /// of zero). Lanes that did not trace keep their word (`CompletedWatchdog` is only
    /// admitted where they do), which may be another traversal's count.
    pub(super) fn step_count_copy(
        &self,
        root: Value,
        nodes: &HashSet<usize>,
        removed: &HashSet<usize>,
        header: usize,
    ) -> bool {
        let Some(reg @ Reg::V(_)) = self.value_reg(root) else {
            return false;
        };
        let mut todo = vec![root];
        let mut family = HashSet::new();
        let mut counts = HashSet::new();
        while let Some(v) = todo.pop() {
            if !family.insert(v) {
                continue;
            }
            match self.defs[v.0 as usize] {
                Some(Def::Phi(b, k)) if nodes.contains(&b) => {
                    let ph = &self.p.blocks[b].phis[k];
                    if ph.reg != reg {
                        return false;
                    }
                    for (&pred, &arg) in self.p.blocks[b].preds.iter().zip(&ph.args) {
                        // What the register held before: of lanes that are in no pass.
                        if !(b == header && !nodes.contains(&pred)) {
                            todo.push(arg)
                        }
                    }
                }
                Some(Def::Inst(b, j)) if nodes.contains(&b) => {
                    let i = &self.p.blocks[b].insts[j];
                    if i.name() != "v_mov_b32"
                        || !address::plain(i)
                        || i.writes.first().copied() != Some((reg, v))
                    {
                        return false;
                    }
                    let Some(src) = single_reg_src(i) else {
                        return false;
                    };
                    if !matches!(self.value_reg(src), Some(Reg::S(_))) {
                        return false;
                    }
                    counts.insert(src);
                    if self.st.guards[b][j].is_some() {
                        let Some(old) = i.read(reg) else {
                            return false;
                        };
                        todo.push(old)
                    }
                }
                // Defined before the traversal (or in its peeled first pass).
                _ => {}
            }
        }
        if counts.is_empty() || !counts.iter().all(|&c| self.counts_passes(c, &mut HashSet::new(), 0)) {
            return false;
        }
        // The limit the traversal's own step test has.
        let mut limits = HashSet::new();
        for &b in nodes {
            for i in &self.p.blocks[b].insts {
                if matches!(i.name(), "s_cmp_gt_u32" | "s_cmp_le_u32")
                    && address::plain(i)
                    && let Some((limit, count)) = two_src_operands(i)
                    && operand_val(i, count).is_some_and(|c| counts.contains(&c))
                    && let Some(limit) = Word::operand(i, limit)
                {
                    limits.insert(self.copy_word(limit));
                }
                // `count < k` / `count >= k` against an immediate: the same test.
                if matches!(i.name(), "s_cmpk_lt_u32" | "s_cmpk_ge_u32")
                    && let Fields::Sop { src, imm: Some(k), .. } = &i.fields
                    && src.first().and_then(|c| operand_val(i, c)).is_some_and(|c| counts.contains(&c))
                {
                    limits.insert(Word::Imm(u32::from(*k)));
                }
            }
        }
        if limits.is_empty() {
            return false;
        }
        let mut compared = false;
        let valid = self.post_uses_match(root, removed, header, &self.with_lifted.0, &self.with_lifted.1, |(b, j), v| {
            let Some((count, limit, strict)) = self.watchdog_compare(&self.p.blocks[b].insts[j]) else {
                return false;
            };
            // `k < copy` is `k + 1 <= copy`.
            let next = match (strict, limit) {
                (true, Word::Imm(k)) => k.checked_add(1).map(Word::Imm),
                _ => None,
            };
            if count != v || !(limits.contains(&limit) || next.is_some_and(|n| limits.contains(&n))) {
                return false;
            }
            compared = true;
            true
        });
        valid && compared
    }

    /// A scalar that is the number of the pass: zero, or one more than such a number
    /// (`s_add_i32 s, s, 1`, not predicated), or a join of such.
    fn counts_passes(&self, v: Value, seen: &mut HashSet<Value>, depth: usize) -> bool {
        if depth > 16 {
            return false;
        }
        if !seen.insert(v) || self.eval_const(v, 0) == Some(0) {
            return true;
        }
        match self.defs[v.0 as usize] {
            Some(Def::Phi(b, k)) => {
                let ph = &self.p.blocks[b].phis[k];
                matches!(ph.reg, Reg::S(_)) && ph.args.iter().all(|&a| self.counts_passes(a, seen, depth + 1))
            }
            Some(Def::Inst(b, j)) => {
                let i = &self.p.blocks[b].insts[j];
                matches!(i.name(), "s_add_i32" | "s_add_u32")
                    && address::plain(i)
                    && self.st.guards[b][j].is_none()
                    && i.writes.first().map(|w| w.1) == Some(v)
                    && other_val_from_const_op(i, 1).is_some_and(|src| self.counts_passes(src, seen, depth + 1))
            }
            _ => false,
        }
    }

    pub(super) fn latch_limit(&self, b: usize) -> Option<(Value, Word, bool)> {
        let insts = &self.p.blocks[b].insts;
        let [prefix @ .., join, save, left, branch] = insts.as_slice() else {
            return None;
        };
        if join.name() != "s_or_b32"
            || save.name() != "s_and_saveexec_b32"
            || left.name() != "s_andn2_b32"
            || branch.name() != "s_cbranch_scc1"
            || first_src_operand(save).and_then(|op| operand_val(save, op))
                != Some(join.writes.first()?.1)
            || save.write(Reg::S(EXEC)) != left.read(Reg::S(EXEC))
            || left.write(Reg::Scc) != branch.read(Reg::Scc)
        {
            return None;
        }
        let exec = save.read(Reg::S(EXEC))?;
        let same = |i: &Inst| address::plain(i) && i.read(Reg::S(EXEC)) == Some(exec);
        let (cmp, empty, done, limit) = match prefix {
            [.., cmp, empty, flag] if flag.name() == "v_cndmask_b32" => {
                let (z, ones, m) = select_operands(flag)?;
                if !same(flag)
                    || const_operand(z) != Some(0)
                    || const_operand(ones) != Some(u32::MAX)
                    || operand_val(flag, m) != Some(cmp.writes.first()?.1)
                {
                    return None;
                }
                (
                    cmp,
                    empty,
                    cmp.writes.first()?.1,
                    self.watchdog_compare(cmp)?,
                )
            }
            [.., cmp, select, empty, exit]
                if cmp.name() == "v_cmp_gt_u32" && exit.name() == "v_cmp_ne_u32" =>
            {
                // status' = count < cap ? status : 0. Only state 3
                // continues; expiration therefore removes the lane from work.
                let (cap, count) = two_src_operands(cmp)?;
                let cap = const_operand(cap)?.checked_sub(1)?;
                let (z, status, mask) = select_operands(select)?;
                if !same(select)
                    || !same(exit)
                    || const_operand(z) != Some(0)
                    || operand_val(select, status).is_none()
                    || operand_val(select, mask) != Some(cmp.writes.first()?.1)
                    || other_val_from_const_op(exit, 3) != Some(select.writes.first()?.1)
                {
                    return None;
                }
                (
                    cmp,
                    empty,
                    exit.writes.first()?.1,
                    (operand_val(cmp, count)?, Word::Imm(cap), true),
                )
            }
            _ => return None,
        };
        let empty_mask = empty.writes.first()?.1;
        let (a, c) = two_src_operands(join)?;
        let operands = (operand_val(join, a)?, operand_val(join, c)?);
        (same(cmp)
            && same(empty)
            && empty.name() == "v_cmp_gt_i32"
            && (operands == (empty_mask, done) || operands == (done, empty_mask))
            && self.watchdog_backedge(b, empty, save, left))
        .then_some(limit)
    }

    fn watchdog_backedge(&self, latch: usize, empty: &Inst, save: &Inst, left: &Inst) -> bool {
        if self.p.wave64 {
            return false;
        }
        let Exit::Branch {
            taken: resume,
            not_taken: leave,
        } = self.p.blocks[latch].exit
        else {
            return false;
        };
        let resume_block = &self.p.blocks[resume];
        let Exit::Jump(h) = resume_block.exit else {
            return false;
        };
        let header = &self.p.blocks[h];
        let [enable] = resume_block.insts.as_slice() else {
            return false;
        };
        if resume_block.preds != [latch]
            || !self.dominates(h, latch)
            || header.preds.len() != 2
            || enable.name() != "s_and_b32"
        {
            return false;
        }
        let Some(back) = header.preds.iter().position(|&p| p == resume) else {
            return false;
        };
        if self.dominates(h, header.preds[1 - back]) {
            return false;
        }
        // remaining = previous_work & !finished_exec. The next iteration
        // must read that remaining work, including as the next loop PHI.
        let Some((before, finished)) = two_src_operands(left) else {
            return false;
        };
        let (Some(previous), Some(finished)) =
            (operand_val(left, before), operand_val(left, finished))
        else {
            return false;
        };
        let Some(&(reg, remaining)) = left.writes.first() else {
            return false;
        };
        if reg == Reg::S(EXEC)
            || self.value_reg(previous) != Some(reg)
            || Some(finished) != save.write(Reg::S(EXEC))
            || !header
                .phis
                .iter()
                .any(|p| p.value == previous && p.args[back] == remaining)
        {
            return false;
        }
        let Some(&(saved_reg, saved)) = save.writes.first() else {
            return false;
        };
        if saved_reg == Reg::S(EXEC)
            || !enable.reads.iter().any(|&(_, v)| v == saved)
            || !enable.reads.iter().any(|&(_, v)| v == remaining)
        {
            return false;
        }
        let Some(next_exec) = enable.write(Reg::S(EXEC)) else {
            return false;
        };
        let Some(image) = header
            .insts
            .iter()
            .find(|i| i.name() == "image_bvh_intersect_ray")
        else {
            return false;
        };
        let Some(node) = image_addr_values(image).and_then(|v| v.first().copied()) else {
            return false;
        };
        let Some((one, next_node)) = two_src_operands(empty) else {
            return false;
        };
        let Some(first_work) = header
            .phis
            .iter()
            .find(|p| p.value == previous)
            .map(|p| p.args[1 - back])
        else {
            return false;
        };
        let Some(exec_phi) = header
            .phis
            .iter()
            .find(|p| Some(p.value) == image.read(Reg::S(EXEC)))
        else {
            return false;
        };
        let Some(latch_exec) = save.read(Reg::S(EXEC)) else {
            return false;
        };
        if const_operand(one) != Some(1)
            || !header
                .phis
                .iter()
                .any(|p| p.value == node && Some(p.args[back]) == operand_val(empty, next_node))
            || exec_phi.args[back] != next_exec
            || !self.same_work_mask(first_work, exec_phi.args[1 - back])
            || !self.same_work_mask(latch_exec, exec_phi.value)
        {
            return false;
        }
        // The fallthrough must leave the natural loop. If it can get back
        // to the latch without re-entering the header, it is another iteration.
        let mut seen = HashSet::from([h]);
        let mut work = vec![resume];
        while let Some(b) = work.pop() {
            if b == leave {
                return false;
            }
            if seen.insert(b) {
                work.extend(&self.p.blocks[b].preds)
            }
        }
        leave != h
            && seen.iter().all(|&b| {
                b == latch
                    || self.p.blocks[b]
                        .exit
                        .successors()
                        .iter()
                        .all(|s| seen.contains(s))
            })
    }

    // Saving EXEC copies its old value into the explicit destination.
    // The header may have distinct PHIs for work and EXEC; compare their
    // *preheader* inputs, not the values carried on the backedge.
    fn same_work_mask(&self, a: Value, b: Value) -> bool {
        let source = |mut v: Value| {
            for _ in 0..32 {
                match self.copy_word(Word::Ssa(v)) {
                    Word::Imm(k) => return Word::Imm(k),
                    Word::Ssa(x) => v = x,
                }
                let Some((_, i)) = self.def_inst(v) else {
                    break;
                };
                if !i.name().ends_with("saveexec_b32")
                    || !matches!(i.writes.first(),Some((Reg::S(s),w)) if *s!=EXEC && *w==v)
                {
                    break;
                }
                let Some(old) = i.read(Reg::S(EXEC)) else {
                    break;
                };
                v = old;
            }
            Word::Ssa(v)
        };
        source(a) == source(b)
            || matches!((self.st.mask_bits(a,None),self.st.mask_bits(b,None)),(Some(a),Some(b)) if a==b)
    }

    fn native_count(
        &self,
        v: Value,
        family: &HashSet<Value>,
        nodes: &HashSet<usize>,
        depth: usize,
    ) -> bool {
        // Only values produced inside the native traversal carry its
        // provenance. A preheader zero can also reach this PHI on a guest path.
        if family.contains(&v) && self.def_block(v).is_some_and(|b| nodes.contains(&b)) {
            return true;
        }
        if depth >= 32 {
            return false;
        }
        match self.defs[v.0 as usize] {
            Some(Def::Phi(b, k)) => {
                let mut args = self.p.blocks[b]
                    .preds
                    .iter()
                    .zip(&self.p.blocks[b].phis[k].args)
                    .filter(|(p, _)| self.native_edge(b, **p))
                    .peekable();
                args.peek().is_some()
                    && args.all(|(_, a)| self.native_count(*a, family, nodes, depth + 1))
            }
            Some(Def::Inst(b, k)) => {
                let i = &self.p.blocks[b].insts[k];
                i.name() == "v_mov_b32"
                    && address::plain(i)
                    && self.st.guards[b][k].is_none()
                    && single_reg_src(i)
                        .is_some_and(|a| self.native_count(a, family, nodes, depth + 1))
            }
            _ => false,
        }
    }

    /// The peeled entry has two copies of the same dispatch: one outside
    /// the hardware loop and one on its backedge. Verify that the scalar
    /// step test both sets this flag and clears the dispatch state before
    /// the next intersection. Arbitrary flags derived from a counter do
    /// not have this property.
    pub(super) fn completed_flag(&self, v: Value, nodes: &HashSet<usize>, header: usize) -> bool {
        let h = &self.p.blocks[header];
        if !h
            .insts
            .iter()
            .any(|i| i.name() == "image_bvh64_intersect_ray")
        {
            return false;
        }
        let mut incoming = h.preds.iter().filter(|p| !nodes.contains(p));
        let Some(&pre) = incoming.next() else {
            return false;
        };
        if incoming.next().is_some() {
            return false;
        }
        let Some(&d) = h
            .preds
            .iter()
            .find(|p| nodes.contains(p) && self.p.blocks[**p].offset == self.p.blocks[pre].offset)
        else {
            return false;
        };
        let Some(reg @ Reg::V(_)) = self.value_reg(v) else {
            return false;
        };
        let bb = &self.p.blocks[d];
        let external = &self.p.blocks[pre];
        if external.insts.len() != bb.insts.len()
            || external
                .insts
                .iter()
                .zip(&bb.insts)
                .any(|(a, b)| a.machine.words != b.machine.words)
            || !matches!(external.exit,Exit::Branch{not_taken,..} if not_taken==header)
        {
            return false;
        }
        let Some(flag) = bb.insts.iter().find(|i| {
            i.write(reg).is_some()
                && select_operands(i).is_some_and(|(a, b, _)| {
                    const_operand(a) == Some(0) && const_operand(b) == Some(u32::MAX)
                })
        }) else {
            return false;
        };
        let mut seen = HashSet::new();
        let mut todo = vec![v];
        let mut flag_seen = false;
        while let Some(x) = todo.pop() {
            if !seen.insert(x) {
                continue;
            }
            if seen.len() > 512 {
                return false;
            }
            match self.defs[x.0 as usize] {
                Some(Def::Inst(b, i))
                    if (b == d || b == pre)
                        && self.p.blocks[b].insts[i].machine.offset == flag.machine.offset
                        && self.p.blocks[b].insts[i].write(reg) == Some(x) =>
                {
                    flag_seen = true;
                }
                Some(Def::Phi(b, i)) if nodes.contains(&b) => {
                    todo.extend(&self.p.blocks[b].phis[i].args)
                }
                Some(Def::Inst(b, i))
                    if nodes.contains(&b)
                        && self.p.blocks[b].insts[i].name() == "v_mov_b32"
                        && self.st.guards[b][i].is_none()
                        && address::plain(&self.p.blocks[b].insts[i]) =>
                {
                    let src = single_reg_src(&self.p.blocks[b].insts[i]);
                    if let Some(src) = src {
                        todo.push(src)
                    } else if self.eval_const(x, 0) != Some(0) {
                        return false;
                    }
                }
                _ if self.eval_const(x, 0) == Some(0) => {}
                _ => return false,
            }
        }
        if !flag_seen {
            return false;
        }
        if !matches!(bb.exit,Exit::Branch{not_taken,..} if not_taken==header)
            || bb
                .insts
                .last()
                .is_none_or(|i| i.name() != "s_cbranch_execz")
        {
            return false;
        }
        let Some((gate, status, exec)) = self.traversal_state_gate(d) else {
            return false;
        };
        let Some(((b, _), clear)) = self.def_inst(status) else {
            return false;
        };
        let Some((_, zero, mask)) = select_operands(clear) else {
            return false;
        };
        if b != d || const_operand(zero) != Some(0) {
            return false;
        }
        let Some(((b, _), disabled)) = operand_val(clear, mask).and_then(|v| self.def_inst(v))
        else {
            return false;
        };
        let Some((on, off)) = two_src_operands(disabled) else {
            return false;
        };
        if b != d
            || disabled.name()
                != if self.p.wave64 {
                    "s_cselect_b64"
                } else {
                    "s_cselect_b32"
                }
        {
            return false;
        }
        let expires_when =
            if operand_val(disabled, on) == Some(exec) && const_operand(off) == Some(0) {
                true
            } else if operand_val(disabled, off) == Some(exec) && const_operand(on) == Some(0) {
                false
            } else {
                return false;
            };
        let Some(scc) = disabled.read(Reg::Scc) else {
            return false;
        };
        let Some(((b, _), cmp)) = self.def_inst(scc) else {
            return false;
        };
        let Some((count, limit_ok)) = (match (&cmp.fields, cmp.name(), expires_when) {
            (
                Fields::Sop {
                    src, imm: Some(k), ..
                },
                "s_cmpk_gt_u32",
                true,
            )
            | (
                Fields::Sop {
                    src, imm: Some(k), ..
                },
                "s_cmpk_lt_u32",
                false,
            ) => Some((src.first(), *k >= 65534)),
            (Fields::Sop { src, .. }, "s_cmp_le_u32", true) => Some((
                src.get(1),
                src.first().is_some_and(|x| {
                    Word::operand(cmp, x).is_some_and(|w| match w {
                        Word::Imm(_) => true,
                        Word::Ssa(v) => self.def_block(v).is_some_and(|b| !nodes.contains(&b)),
                    })
                }),
            )),
            (Fields::Sop { src, .. }, "s_cmp_eq_u32", true)
                if src.get(1).and_then(const_operand) == Some(u32::MAX) =>
            {
                Some((src.first(), true))
            }
            _ => None,
        }) else {
            return false;
        };
        let Some(((ib, _), inc)) = count
            .and_then(|x| operand_val(cmp, x))
            .and_then(|v| self.def_inst(v))
        else {
            return false;
        };
        if b != d
            || ib != d
            || !limit_ok
            || !matches!(inc.name(), "s_add_i32" | "s_add_u32")
            || !other_val_from_const_op(inc, 1)
                .is_some_and(|v| self.value_reg(v) == inc.writes.first().map(|w| w.0))
        {
            return false;
        }
        let Some(&(step_reg, _)) = inc.writes.first() else {
            return false;
        };
        if nodes.iter().copied().any(|b| {
            self.p.blocks[b]
                .insts
                .iter()
                .any(|i| i.machine.offset != inc.machine.offset && i.write(step_reg).is_some())
        }) {
            return false;
        }
        let Some((z, ones, cond)) = select_operands(flag) else {
            return false;
        };
        if const_operand(z) != Some(0) || const_operand(ones) != Some(u32::MAX) {
            return false;
        }
        let Some(((b, _), eq)) = operand_val(flag, cond).and_then(|v| self.def_inst(v)) else {
            return false;
        };
        if b != d || eq.name() != "v_cmp_eq_u32" {
            return false;
        }
        let Some(((b, _), and)) = other_val_from_const_op(eq, 1).and_then(|v| self.def_inst(v))
        else {
            return false;
        };
        if b != d || and.name() != "v_and_b32" {
            return false;
        }
        let Some(((b, _), bit)) = other_val_from_const_op(and, 1).and_then(|v| self.def_inst(v))
        else {
            return false;
        };
        let Some((a, c)) = two_src_operands(bit) else {
            return false;
        };
        b == d
            && bit.name() == "s_cselect_b32"
            && bit.read(Reg::Scc) == Some(scc)
            && (const_operand(a), const_operand(c))
                == if expires_when {
                    (Some(1), Some(0))
                } else {
                    (Some(0), Some(1))
                }
            && [gate, clear, flag, eq, and]
                .iter()
                .all(|i| i.read(Reg::S(EXEC)) == Some(exec) && address::plain(i))
            && (!self.p.wave64 || {
                // Both guest mask dwords must reach every consumer unchanged.
                let high = gate.read(Reg::S(EXEC + 1));
                high.is_some()
                    && [clear, flag, eq, and]
                        .iter()
                        .all(|i| i.read(Reg::S(EXEC + 1)) == high)
                    && disabled.read(Reg::S(EXEC + 1)) == high
                    && Self::mask_pair_feeds(disabled, clear)
                    && Self::mask_pair_feeds(eq, flag)
            })
    }

    fn mask_pair_feeds(def: &Inst, use_i: &Inst) -> bool {
        let Some(&(Reg::S(reg), lo)) = def.writes.first() else {
            return false;
        };
        use_i.read(Reg::S(reg)) == Some(lo)
            && reg.checked_add(1).is_some_and(|r| {
                def.write(Reg::S(r))
                    .is_some_and(|hi| use_i.read(Reg::S(r)) == Some(hi))
            })
    }

    /// Both encodings enter the intersection for states 3 and 4. Clearing
    /// the state to zero on timeout must close the actual EXEC gate.
    fn traversal_state_gate(&self, d: usize) -> Option<(&Inst, Value, Value)> {
        let last = self.p.blocks[d].insts.iter().rev().nth(1)?;
        let wide = self.p.wave64;
        let gate = if last.name()
            == if wide {
                "s_and_saveexec_b64"
            } else {
                "s_and_saveexec_b32"
            } {
            let v = operand_val(last, first_src_operand(last)?)?;
            let ((b, _), cmp) = self.def_inst(v)?;
            if b != d
                || cmp.name() != "v_cmp_gt_u32"
                || (wide && !Self::mask_pair_feeds(cmp, last))
                || last.read(Reg::S(EXEC)) != cmp.read(Reg::S(EXEC))
                || (wide && last.read(Reg::S(EXEC + 1)) != cmp.read(Reg::S(EXEC + 1)))
            {
                return None;
            }
            cmp
        } else {
            last
        };
        let exec = gate.read(Reg::S(EXEC))?;
        if !address::plain(gate) {
            return None;
        }
        let (target, op) = two_src_operands(gate)?;
        let ((b, _), norm) = self.def_inst(operand_val(gate, op)?)?;
        let same = |i: &Inst| {
            address::plain(i)
                && i.read(Reg::S(EXEC)) == Some(exec)
                && (!wide || i.read(Reg::S(EXEC + 1)) == gate.read(Reg::S(EXEC + 1)))
        };
        if b != d || !same(norm) {
            return None;
        }
        let status = match (gate.name(), const_operand(target), norm.name()) {
            ("v_cmp_gt_u32", Some(2), "v_add_nc_u32") => {
                other_val_from_const_op(norm, 0u32.wrapping_sub(3))?
            }
            ("v_cmpx_eq_u32", Some(3), "v_cndmask_b32") => {
                let (s, three, mask) = select_operands(norm)?;
                let s = operand_val(norm, s)?;
                let ((b, _), cmp) = self.def_inst(operand_val(norm, mask)?)?;
                if b != d
                    || !same(cmp)
                    || cmp.name() != "v_cmp_eq_u32"
                    || const_operand(three) != Some(3)
                    || other_val_from_const_op(cmp, 4) != Some(s)
                    || (wide && !Self::mask_pair_feeds(cmp, norm))
                {
                    return None;
                }
                s
            }
            _ => return None,
        };
        Some((gate, status, exec))
    }

    fn watchdog_compare(&self, i: &Inst) -> Option<(Value, Word, bool)> {
        if !address::plain(i) {
            return None;
        }
        let (limit, count) = two_src_operands(i)?;
        let strict = match i.name() {
            "v_cmp_lt_u32" => true,
            "v_cmp_le_u32" => false,
            _ => return None,
        };
        Some((
            operand_val(i, count)?,
            self.copy_word(Word::operand(i, limit)?),
            strict,
        ))
    }
}

fn select_operands(i: &Inst) -> Option<(&Operand, &Operand, &Operand)> {
    let Fields::Valu(f) = &i.fields else {
        return None;
    };
    let [a, b, c] = f.src.as_slice() else {
        return None;
    };
    (i.name() == "v_cndmask_b32" && address::plain(i)).then_some((a, b, c))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_watchdog_that_removes_work_from_the_backedge_can_hide_a_count() {
        let sop2 = |op: u32, d: u32, a: u32, b: u32| 0x8000_0000 | op << 23 | d << 16 | b << 8 | a;
        let vop2 = |op: u32, d: u32, a: u32, b: u32| op << 25 | d << 17 | b << 9 | a;
        // Both latches compare the externally observed 1 < count. Changing the
        // cap to three or preserving state 3 on expiry must keep the guest count.
        for (initial, left, cap, expired, expected) in [
            (126u32, 8, None, 128, true),
            (126, 126, None, 128, false),
            (128, 8, None, 128, false),
            (126, 8, Some(2), 128, true),
            (126, 8, Some(3), 128, false),
            (126, 8, Some(2), 131, false),
        ] {
            let mut words = vec![
                0x7e08_0280,
                0xbe88_0300 | initial,
                0x7e04_0206,
                0xbf82_0001,           // count=0, work=EXEC, node=s6
                sop2(0x0e, 126, 9, 8), // resume: EXEC=saved & remaining
            ];
            let image = words.len();
            words.extend([
                0xf198_9f07,
                0x0003_0802,
                0x0504_0302,
                0x0908_0706,
                0x000c_0b0a,
            ]);
            words.extend([0x7e04_0308, vop2(0x25, 4, 129, 4)]); // next node, ++count
            if let Some(cap) = cap {
                words.extend([
                    0x7c00_0000 | (0xc4 << 17) | (4 << 9) | (128 + cap),
                    0xd501_0003,
                    expired | (261 << 9) | (106 << 18), // count < cap ? v5 : expired
                    0xd484_000b,
                    129 | (258 << 9), // s11 = 1 > next_node
                    0x7c00_0000 | (0xc5 << 17) | (3 << 9) | 131, // selected status != 3
                ]);
            } else {
                words.extend([
                    0x7c00_0000 | (0xc1 << 17) | (4 << 9) | 129, // timeout = 1 < count
                    0xd484_000b,
                    129 | (258 << 9),
                    0xd501_0003,
                    128 | (193 << 9) | (106 << 18), // flag = timeout ? -1 : 0
                ]);
            }
            words.extend([
                sop2(0x10, 10, 106, 11),
                0xbe89_3c0a,              // union, save EXEC
                sop2(0x14, 8, left, 126), // work & !finished, or the incorrect EXEC & !EXEC
            ]);
            let delta = 4i32 - words.len() as i32 - 1;
            words.push(0xbf85_0000 | u32::from(delta as i16 as u16));
            words.extend([0x7c00_0000 | (0xc1 << 17) | (4 << 9) | 129, 0xbf81_0000]);
            let bytes = words
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>();
            let p = crate::ir::build(&bytes, false, 64).unwrap();
            let st = crate::structure::structure(&p).unwrap();
            let res = Resources::default();
            let scalar = HashMap::new();
            let a = Analyzer::new(&p, &st, &res, &scalar);
            let h = p.blocks.iter().position(|b| b.offset == image * 4).unwrap();
            assert_eq!(p.blocks[h].insts[0].name(), "image_bvh_intersect_ray");
            let count = p.blocks[h]
                .insts
                .iter()
                .find(|i| i.name() == "v_add_nc_u32")
                .unwrap()
                .write(Reg::V(4))
                .unwrap();
            let nodes = HashSet::from([1, h]);
            assert_eq!(
                a.completed_watchdog(count, &nodes, &nodes, h).is_some(),
                expected
            );
        }
    }

    /// A loop whose header copies the wave's pass number into `v4` (`s8`, counted up by
    /// `step` from zero and tested against `s9` at the latch) and what follows it.
    fn count_copy(step: u32, after: &[u32]) -> Vec<u8> {
        let sop2 = |op: u32, d: u32, a: u32, b: u32| 0x8000_0000 | op << 23 | d << 16 | b << 8 | a;
        let mut words = vec![
            0xbe88_0380,                // s_mov_b32 s8, 0
            sop2(2, 8, 8, 128 + step),  // s_add_i32 s8, s8, step
            0x7e08_0208,                // v_mov_b32 v4, s8
            0xbf08_0809,                // s_cmp_gt_u32 s9, s8
            0xbf85_0000 | 0xfffc,       // s_cbranch_scc1 to the add
        ];
        words.extend_from_slice(after);
        words.push(0xbf81_0000);
        words.into_iter().flat_map(u32::to_le_bytes).collect()
    }

    #[test]
    fn a_lanes_copy_of_the_pass_number_is_hidden_only_from_the_step_test() {
        // limit <= copy against the latch's limit (s9), another limit (s10), a count that
        // steps by two, and the copy read as data besides.
        let le = |limit: u32| 0x7c00_0000 | (0xc3 << 17) | (4 << 9) | limit;
        let add = 0x25 << 25 | 5 << 17 | (256 + 4) << 9 | (256 + 4); // v_add_nc_u32 v5, v4, v4
        for (step, after, expected) in [
            (1u32, vec![le(9)], true),
            (1, vec![le(10)], false),
            (2, vec![le(9)], false),
            (1, vec![le(9), add], false),
            (1, vec![], false),
        ] {
            let bytes = count_copy(step, &after);
            let p = crate::ir::build(&bytes, false, 64).unwrap();
            let st = crate::structure::structure(&p).unwrap();
            let res = Resources::default();
            let scalar = HashMap::new();
            let a = Analyzer::new(&p, &st, &res, &scalar);
            let h = p.blocks.iter().position(|b| b.offset == 4).unwrap();
            let names: Vec<&str> = p.blocks[h].insts.iter().map(|i| i.name()).collect();
            assert_eq!(names, ["s_add_i32", "v_mov_b32", "s_cmp_gt_u32", "s_cbranch_scc1"]);
            if let Some(first) = after.first().filter(|w| **w != add) {
                let _ = first;
                let next = p.blocks.iter().position(|b| b.offset == 20).unwrap();
                assert_eq!(p.blocks[next].insts[0].name(), "v_cmp_le_u32");
            }
            let copy = p.blocks[h].insts[1].write(Reg::V(4)).unwrap();
            let nodes = HashSet::from([h]);
            assert_eq!(a.step_count_copy(copy, &nodes, &nodes, h), expected, "step {step} after {after:x?}");
            // The rule for a per-lane counter does not take it (no VGPR increment).
            assert!(a.completed_watchdog(copy, &nodes, &nodes, h).is_none());
        }
    }

    #[test]
    fn a_step_test_against_an_immediate_hides_the_count_from_the_same_test_only() {
        // The latch `s_cmpk_lt_u32 s8, 5` (go on while the count is below five) and after
        // the loop `4 < copy` (the same test), `5 <= copy`, and tests against other numbers.
        let cmp = |op: u32, k: u32| 0x7c00_0000 | (op << 17) | (4 << 9) | (128 + k);
        let (lt, le) = (0xc1, 0xc3);
        for (after, expected) in [
            (cmp(lt, 4), true),
            (cmp(le, 5), true),
            (cmp(lt, 3), false),
            (cmp(le, 4), false),
            (cmp(le, 6), false),
        ] {
            let words = [
                0xbe88_0380u32,                              // s_mov_b32 s8, 0
                0x8000_0000 | 2 << 23 | 8 << 16 | 129 << 8 | 8, // s_add_i32 s8, s8, 1
                0x7e08_0208,                                 // v_mov_b32 v4, s8
                0xb000_0000 | 0xd << 23 | 8 << 16 | 5,       // s_cmpk_lt_u32 s8, 5
                0xbf85_0000 | 0xfffc,                        // s_cbranch_scc1 to the add
                after,
                0xbf81_0000,
            ];
            let bytes: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
            let p = crate::ir::build(&bytes, false, 64).unwrap();
            let st = crate::structure::structure(&p).unwrap();
            let res = Resources::default();
            let scalar = HashMap::new();
            let a = Analyzer::new(&p, &st, &res, &scalar);
            let h = p.blocks.iter().position(|b| b.offset == 4).unwrap();
            let names: Vec<&str> = p.blocks[h].insts.iter().map(|i| i.name()).collect();
            assert_eq!(names, ["s_add_i32", "v_mov_b32", "s_cmpk_lt_u32", "s_cbranch_scc1"]);
            let next = p.blocks.iter().position(|b| b.offset == 20).unwrap();
            assert!(matches!(p.blocks[next].insts[0].name(), "v_cmp_lt_u32" | "v_cmp_le_u32"));
            let copy = p.blocks[h].insts[1].write(Reg::V(4)).unwrap();
            let nodes = HashSet::from([h]);
            assert_eq!(a.step_count_copy(copy, &nodes, &nodes, h), expected, "after {after:#x}");
        }
    }

    #[test]
    fn a_node_joined_behind_a_loop_has_to_come_from_a_lifted_traversal() {
        let words = [
            0x7e02_0280u32, // v_mov_b32 v1, 0
            0x7e04_0206,    // v_mov_b32 v2, s6
            0x7e06_0302,    // v_mov_b32 v3, v2
            0x25 << 25 | 5 << 17 | (256 + 3) << 9 | (256 + 3), // v_add_nc_u32 v5, v3, v3
            0xbf81_0000,
        ];
        let bytes: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        let p = crate::ir::build(&bytes, false, 64).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        let res = Resources::default();
        let scalar = HashMap::new();
        let a = Analyzer::new(&p, &st, &res, &scalar);
        let i = &p.blocks[0].insts;
        assert_eq!(i[3].name(), "v_add_nc_u32");
        let (zero, node, copy, sum) = (
            i[0].write(Reg::V(1)).unwrap(),
            i[1].write(Reg::V(2)).unwrap(),
            i[2].write(Reg::V(3)).unwrap(),
            i[3].write(Reg::V(5)).unwrap(),
        );
        let roots = HashSet::from([node]);
        let elsewhere = |v, roots: &HashSet<Value>| a.committed_elsewhere(v, roots, &mut HashSet::new(), 0);
        // No node, the other traversal's node and a copy of it; not a value made of it,
        // and not the copy when no lifted traversal leaves the node.
        assert!(elsewhere(zero, &roots));
        assert!(elsewhere(node, &roots));
        assert!(elsewhere(copy, &roots));
        assert!(!elsewhere(sum, &roots));
        assert!(!elsewhere(copy, &HashSet::new()));
        // Read outside the loop's blocks (here: none of the program's) or only inside.
        assert!(a.joins_to_read_outside(&[copy], &HashSet::new()));
        assert!(!a.joins_to_read_outside(&[copy], &HashSet::from([0])));
        assert!(!a.joins_to_read_outside(&[sum], &HashSet::new()));
        // Another candidate loop's descriptor word counts only while the uses after the
        // loops are looked at, and only as the same word.
        a.tlas_words.borrow_mut().extend([(node, 0), (copy, 0), (sum, 1)]);
        assert!(a.tlas_word(node, node));
        assert!(!a.tlas_word(copy, node));
        a.any_tlas.set(true);
        assert!(a.tlas_word(copy, node));
        assert!(!a.tlas_word(sum, node));
        assert!(!a.tlas_word(zero, node));
    }
}
