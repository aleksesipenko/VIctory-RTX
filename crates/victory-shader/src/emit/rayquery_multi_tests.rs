//! Several traversals in a row sharing one per-lane LDS stack (the title's
//! `CS_PPR_Raytrace`, `CS_ScreenProbes_TraceRays_BVH_*`, `CS_DeferredGather_*`,
//! `CS_TraceShadowRays_Fullres` shape): before each traversal a -1 sentinel is written at the
//! lane's stack slot, the traversal pops it (`ds_wrxchg_rtn_b32`), and the stack pointer it
//! leaves is the address of the next traversal's sentinel. Lifted together, no LDS reader is
//! left outside the lifted traversals, so the sentinel stores are dead and the stack pointer a
//! traversal leaves may take any value (`RayLoop::stack_stores`); a reader left anywhere (or
//! one traversal kept in software) refuses the whole plan. The recognized regions are injected
//! at the matcher/lowerer boundary (as in `rayquery_wave64_tests.rs`), lowered, and on the RTX
//! 4090 every lane's results of all three traversals are compared with what the software
//! traversal of the same scene gives (closest hit, its t and barycentrics, or the miss).
use super::*;
use crate::emit::{
    host::{Host, enable_debug_layer},
    rayquery_tests::{Bindings, InstanceSpec, TriangleGeom, run_scene},
    validator::Validator,
};
use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
use crate::{io, ir, resource, structure};
use lift::{RayOutputBinding, RayTemplate};
use windows::Win32::Graphics::Direct3D12::D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;

/// The stack pointer register (lane * 4) and the sentinel's register (-1).
const SP: u32 = 20;
const M1: u32 = 19;

fn native(body: &[u32]) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
    ];
    words.extend_from_slice(body);
    words.push(0xBF81_0000); // s_endpgm
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 24,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1 | 1 << 15, // 5 user SGPRs, 512 bytes of LDS
            threads: [32, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

struct Fixture {
    native: NativeProgram,
    p: ir::Program,
    st: structure::Structured,
    io: io::Io,
    res: resource::Resources,
}

/// Blocks: 0 set-up and the first sentinel, 1 traversal 0, 2 the second sentinel, 3 traversal
/// 1, 4 the third sentinel, 5 traversal 2, 6 the stores. `reader`: block 6 also reads the
/// lane's stack slot (an LDS reader outside the traversals).
fn fixture(reader: bool) -> Fixture {
    let mov = |dst: u32, src: u32| 0x7e00_0200 | dst << 17 | src;
    let cvt = |dst: u32, src: u32| 0x7e00_0c00 | dst << 17 | (256 + src);
    let op = |op: u32, dst: u32, a: u32, b: u32| op << 25 | dst << 17 | b << 9 | a;
    let jump = 0xbf82_0000; // s_branch to the next instruction: a block boundary
    let sentinel = [0xd834_0000, M1 << 8 | SP]; // ds_write_b32 v20, v19
    let pop = [0xd8b4_0000, SP << 24 | M1 << 8 | SP]; // ds_wrxchg_rtn_b32 v20, v20, v19
    let mut code = vec![
        // s_load_dwordx4 s[12:15], s[4:5], 32 (the TLAS, the heap's second slot).
        0x3d << 26 | 2 << 18 | 12 << 6 | 2,
        125 << 25 | 32,
        cvt(16, 0),
        op(3, 16, 255, 16),
        0.25f32.to_bits(), // origin.x = lane + .25
        op(3, 17, 255, 16),
        40.0f32.to_bits(), // the third ray's origin.x: past the geometry
        mov(18, 255),
        10.0f32.to_bits(), // tMax of the first and third ray
        mov(14, 255),
        1.5f32.to_bits(),     // tMax of the second ray
        op(0x1a, SP, 130, 0), // v20 = lane * 4: the lane's stack slot
        mov(M1, 193),         // v19 = -1
        op(0x1a, 15, 134, 0), // v15 = lane * 64: the lane's row
    ];
    for k in 0..3u32 {
        code.extend(sentinel);
        code.push(jump);
        code.extend(pop);
        for reg in 1 + 4 * k..=4 + 4 * k {
            code.push(mov(reg, 128));
        }
        code.push(jump);
    }
    for reg in 1..=12u32 {
        code.extend([0xe070_1000 | (4 * (reg - 1)), 0x8002_0000 | reg << 8 | 15]);
    }
    if reader {
        code.extend([0xd8d8_0000, 13 << 24 | SP]); // ds_read_b32 v13, v20
        code.extend([0xe070_1000 | 48, 0x8002_0000 | 13 << 8 | 15]);
    }
    let native = native(&code);
    let p = ir::build(&native.code, false, native.vgprs).unwrap();
    assert_eq!(p.blocks.len(), 7);
    let st = structure::structure(&p).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    Fixture {
        native,
        p,
        st,
        io,
        res,
    }
}

impl Fixture {
    fn parts(&self) -> Parts<'_> {
        Parts {
            native: &self.native,
            p: &self.p,
            st: &self.st,
            io: &self.io,
            res: &self.res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        }
    }

    /// The region the matcher hands over for traversal `k` (block 1 + 2k): its four ray
    /// results, and the stack pointer it leaves, taken as any value because it only
    /// addresses the next sentinel.
    fn region(&self, k: usize) -> RayLoop {
        let p = &self.p;
        let written = |block: usize, reg| p.blocks[block].insts.iter().rev().find_map(|i| i.write(reg)).unwrap();
        let pre = |r| RayInput::Val(written(0, Reg::V(r)));
        let tmax = written(0, Reg::V(if k == 1 { 14 } else { 18 }));
        let tlas = p.blocks[0].insts.iter().position(|i| i.write(Reg::S(12)).is_some()).unwrap();
        let b = 1 + 2 * k;
        let outputs = [
            RayOutput::CommittedStatusTriNode,
            RayOutput::CommittedRayT,
            RayOutput::CommittedBary(0),
            RayOutput::CommittedBary(1),
        ];
        let mut bindings: Vec<_> = outputs
            .into_iter()
            .enumerate()
            .map(|(i, output)| RayOutputBinding {
                value: written(b, Reg::V(1 + 4 * k as u8 + i as u8)),
                output,
                fallback: (output == RayOutput::CommittedRayT).then_some(tmax),
            })
            .collect();
        bindings.push(RayOutputBinding {
            value: written(b, Reg::V(SP as u8)),
            output: RayOutput::Zero,
            fallback: None,
        });
        RayLoop {
            rq_group: k,
            entry_block: b,
            exit_pred: b,
            exit_block: b + 1,
            skipped_blocks: vec![],
            template: RayTemplate::Bvh64,
            kind: RayLoopKind::OpaqueOnly,
            tlas_load: (0, tlas),
            active_ray_mask: None,
            origin: [pre(if k == 2 { 17 } else { 16 }), RayInput::Const(0.25f32.to_bits()), RayInput::Const(0)],
            dir: [RayInput::Const(0), RayInput::Const(0), RayInput::Const(1.0f32.to_bits())],
            t_min: None,
            t_max: RayInput::Val(tmax),
            instance_mask: RayInput::Const(1),
            ray_flags: RayInput::Const(0),
            outputs: bindings,
            completed_timeouts: vec![],
            post_roots: vec![],
            foreign_nodes: vec![],
            foreign_words: vec![],
            own_words: vec![],
            // (the next traversal's sentinel: the first instruction of block b + 1)
            stack_stores: if k < 2 { vec![(b + 1, 0)] } else { vec![] },
            dead_exit_masks: vec![],
            shared_entry: None,
            committed_meta_loads: vec![],
        }
    }

    fn regions(&self) -> Vec<RayLoop> {
        (0..3).map(|k| self.region(k)).collect()
    }
}

#[test]
fn lifting_every_traversal_removes_the_shared_stack_sentinels() {
    let f = fixture(false);
    let plan = LiftPlan::admit(&f.parts(), f.regions(), false);
    assert_eq!(plan.entries.len(), 3, "all three traversals are lifted");
    assert!(plan.dead_lds);
    // The set-up's and the two later sentinels: no LDS store is left.
    let sentinels: HashSet<Site> = [(0, f.p.blocks[0].insts.len() - 2), (2, 0), (4, 0)].into();
    for s in &sentinels {
        assert_eq!(f.p.blocks[s.0].insts[s.1].name(), "ds_write_b32");
    }
    assert!(sentinels.is_subset(&plan.skip_insts), "{:?}", plan.skip_insts);
}

#[test]
fn a_reader_of_the_shared_stack_refuses_the_lift() {
    let f = fixture(true);
    let plan = LiftPlan::admit(&f.parts(), f.regions(), false);
    assert!(plan.entries.is_empty());
    assert!(plan.stack_refused);
}

#[test]
fn a_traversal_left_in_software_refuses_the_others_stack_values() {
    // The third traversal stays a software loop: its pop reads the stack, so the sentinel
    // the second one's stack pointer addresses stays and that pointer has to be the real one.
    let f = fixture(false);
    let plan = LiftPlan::admit(&f.parts(), f.regions()[..2].to_vec(), false);
    assert!(plan.entries.is_empty());
    assert!(plan.stack_refused);
    // Without a stack value taken as any value the two are admitted as before (the pops are
    // the readers' business: the ordering proof decides).
    let mut two = f.regions()[..2].to_vec();
    for r in &mut two {
        r.stack_stores.clear();
    }
    let plan = LiftPlan::admit(&f.parts(), two, false);
    assert!(!plan.stack_refused);
}

fn lowered() -> (Vec<u8>, usize) {
    let f = fixture(false);
    let parts = f.parts();
    let plan = LiftPlan::admit(&parts, f.regions(), false);
    assert_eq!(plan.entries.len(), 3);
    let bad = HashMap::new();
    let lowered = match Lower::new(&parts, &bad, &plan).run(false) {
        Ok(l) => l,
        Err(Stop::Fail(e)) => panic!("lowering: {e}"),
        Err(Stop::Retry(v, w)) => panic!("lowering: {v:?}: {w}"),
    };
    let n = lowered.user_data.iter().map(|d| d.index + 1).max().unwrap_or(0) as usize;
    (lowered.dxil, n)
}

#[test]
fn three_lifted_traversals_lower_and_validate() {
    let (mut dxil, _) = lowered();
    if let Ok(mut v) = Validator::load(Validator::default_path().as_deref()) {
        v.validate(&mut dxil).unwrap();
    }
}

#[test]
fn ada_three_traversals_sharing_an_lds_stack() {
    // D3D12 wants the debug layer before the first device; other tests make devices on
    // parallel threads, so this runs in a child process (as the wave64 parity test).
    const CHILD: &str = "VICTORY_TEST_MULTI_RAYQUERY_CHILD";
    let name = "ada_three_traversals_sharing_an_lds_stack";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", &format!("emit::lower::rayquery_lower::multi_tests::{name}"), "--nocapture"])
            .env(CHILD, "1")
            .output()
            .unwrap();
        let log = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success() && (log.contains("multi parity=32/32") || log.contains("skipped: no DXR 1.1")),
            "{log}"
        );
        eprintln!("{log}");
        return;
    }
    let require = std::env::var_os("VICTORY_REQUIRE_DXR_TESTS").is_some_and(|v| v == "1");
    if let Err(e) = enable_debug_layer() {
        if require {
            panic!("Windows Graphics Tools required: {e}");
        }
        eprintln!("skipped: no DXR 1.1 debug layer ({e})");
        return;
    }
    let host = match std::env::var("VICTORY_D3D12_ADAPTER") {
        Ok(name) if !name.trim().is_empty() => Host::on_adapter(name.trim()),
        _ => Host::new(false),
    };
    let host = match host {
        Ok(h) => h,
        Err(e) => {
            if require {
                panic!("DXR 1.1 hardware adapter required: {e}");
            }
            eprintln!("skipped: no DXR 1.1 hardware adapter ({e})");
            return;
        }
    };
    let mut o5 = windows::Win32::Graphics::Direct3D12::D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    // SAFETY: CheckFeatureSupport writes into o5 of the given byte size.
    let tier_ok = unsafe {
        host.device
            .CheckFeatureSupport(
                windows::Win32::Graphics::Direct3D12::D3D12_FEATURE_D3D12_OPTIONS5,
                (&raw mut o5).cast(),
                size_of_val(&o5) as u32,
            )
            .is_ok()
    } && o5.RaytracingTier.0 >= windows::Win32::Graphics::Direct3D12::D3D12_RAYTRACING_TIER_1_1.0;
    if !tier_ok {
        if require {
            panic!("adapter lacks DXR Tier 1.1");
        }
        eprintln!("skipped: no DXR 1.1 hardware adapter");
        return;
    }
    // Geometry g (0, 1): a triangle per prim (0..16) at x = 2 prim + g, z = 1 + (prim & 3).
    let verts = [0, 1].map(|g| {
        (0..16)
            .flat_map(|prim| {
                let x = (prim * 2 + g) as f32;
                let z = (1 + (prim & 3)) as f32;
                [[x, 0., z], [x + 1., 0., z], [x, 1., z]]
            })
            .collect::<Vec<_>>()
    });
    let geoms = verts.each_ref().map(|vertices| TriangleGeom {
        vertices,
        flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
    });
    let instances = [InstanceSpec {
        transform: [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.],
        instance_id: 17,
        instance_mask: 1,
        contrib: 0,
        flags: 0,
    }];
    let (mut dxil, n) = lowered();
    Validator::load(Validator::default_path().as_deref())
        .unwrap()
        .validate(&mut dxil)
        .unwrap();
    let words = run_scene(&host, &dxil, Bindings::Guest(vec![0; n.max(1)]), &geoms, &instances, 32 * 16).unwrap();
    // The software traversal of the same scene (`bvh` reference semantics): the ray at
    // x = lane + .25, y = .25 along +z meets only its own triangle (x0 = lane), at
    // t = 1 + ((lane >> 1) & 3), barycentrics (.25, .25); the third ray starts past the
    // geometry and misses.
    let mut hits = [0; 3];
    for lane in 0..32usize {
        let t = (1 + ((lane >> 1) & 3)) as f32;
        let mut want = Vec::new();
        for (k, tmax) in [10.0f32, 1.5, 10.0].into_iter().enumerate() {
            let hit = k != 2 && t <= tmax;
            hits[k] += u32::from(hit);
            let uv = if hit { 0.25f32.to_bits() } else { 0 };
            want.extend([u32::from(hit), if hit { t } else { tmax }.to_bits(), uv, uv]);
        }
        assert_eq!(&words[lane * 16..lane * 16 + 12], &want[..], "lane {lane}");
    }
    assert_eq!(hits, [32, 8, 0]);
    host.check_debug_errors().unwrap();
    eprintln!("multi parity=32/32 hits={hits:?} D3D12 errors/corruption=0");
}
