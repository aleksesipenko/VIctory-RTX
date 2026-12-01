use super::*;
use abi::{
    GuestBuildAsInputs, GuestGeometryDesc, GuestGeometryTrianglesDesc, GuestGeometryUnion,
    GuestPostbuildInfoDesc, GuestStreamDesc,
};
use windows::Win32::Graphics::Dxgi::{
    Common::*, CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIFactory4,
};

fn guest(dst: u64, kind: u32, count: u32, data: u64) -> GuestBatchedDesc2 {
    GuestBatchedDesc2 {
        desc: GuestBuildAsDesc {
            dest_va: dst,
            inputs: GuestBuildAsInputs {
                kind,
                flags: 0,
                num_descs: count,
                descs_layout: 0,
                ptr_or_va: data,
            },
            source_va: 0,
            scratch_va: 0,
        },
        num_postbuild_info_descs: 0,
        _pad: 0,
        postbuild_info_descs: 0,
        stream_desc: GuestStreamDesc {
            size_in_bytes: 0,
            data: 0,
        },
    }
}

fn triangle() -> GuestGeometryDesc {
    GuestGeometryDesc {
        kind: 0,
        flags: 1,
        data: GuestGeometryUnion {
            triangles: GuestGeometryTrianglesDesc {
                transform3x4: 0,
                index_format: DXGI_FORMAT_UNKNOWN.0 as u32,
                vertex_format: DXGI_FORMAT_R32G32B32_FLOAT.0 as u32,
                index_count: 0,
                vertex_count: 3,
                index_buffer: 0,
                vertex_buffer_va: 0x10_0000,
                vertex_buffer_stride: 12,
            },
        },
    }
}

#[test]
fn descriptor_batch_survives_reuse_and_rejects_each_bad_element() {
    let mut geom = triangle();
    let mut pointers = [&raw const geom as u64];
    let mut pb = GuestPostbuildInfoDesc {
        dest_buffer: 0xa000,
        info_type: 2,
        _pad: 0,
    };
    let mut e = guest(0x100, 1, 1, pointers.as_ptr() as u64);
    e.desc.inputs.descs_layout = 1;
    e.num_postbuild_info_descs = 1;
    e.postbuild_info_descs = &raw const pb as u64;
    let mut batch = [e, e];
    batch[1].desc.inputs.ptr_or_va = 0;
    let c = capture_build(2, batch.as_ptr());
    pointers[0] = 0;
    geom.flags = 0;
    pb.info_type = 99;
    std::hint::black_box((pointers, geom, pb));
    assert_eq!(c.count(), 2);
    let Op::Build(b) = &c.0[0] else { panic!() };
    let Ok(capture::Inputs::Blas(g)) = &b.inputs else {
        panic!()
    };
    assert!(matches!(g[..], [capture::Geometry::Triangles(1, _)]));
    assert_eq!(b.postbuild[0].info_type, 2);
    assert!(matches!(&c.0[1],Op::Build(b) if b.inputs.is_err()));
}

#[test]
fn rehydrate_uses_header_address_even_when_extra_is_zero() {
    let src = [0u32; 16];
    let mut extra = [0u32; 16];
    extra[0] = 0x0100_0006;
    let mut d = guest(0x100, 0, 0, 0).desc;
    d.source_va = src.as_ptr() as u64;
    for (p, want) in [
        (None, Some(0)),
        (Some(extra.as_ptr() as u64), Some(extra[0])),
        (Some(0), None),
    ] {
        let mut b = capture_rehydrate(
            1,
            &d,
            p.as_ref().map_or(std::ptr::null(), std::ptr::from_ref),
        );
        b.rehydrated(0x80070057u32 as i32);
        let Op::Build(op) = &b.0[0] else { panic!() };
        let r = op.rehydrate.as_ref().unwrap();
        assert_eq!(op.desc.source_va, d.source_va);
        assert_eq!(r.extra, p);
        assert_eq!(r.header.as_ref().ok().map(|h| h[0]), want);
        assert_eq!(r.hr, 0x80070057u32 as i32);
    }
}

#[test]
fn phase_two_budget_uses_the_smaller_ceiling() {
    let gib = 1 << 30;
    let mib = 1 << 20;
    assert_eq!(memory::limit(12800 << 20, 16 * gib), 12800 << 20);
    // The texture queue's line: the budget less 768 MiB or a twentieth,
    // never under 90 %.
    assert_eq!(memory::limit(12800 << 20, 8 * gib), 8 * gib - 768 * mib);
    assert_eq!(memory::limit(12800 << 20, 12 * gib), 12 * gib - 768 * mib);
    assert_eq!(memory::limit(u64::MAX, 24 * gib), 24 * gib - (24 * gib) / 20);
    assert_eq!(memory::limit(12800 << 20, gib / 2), gib / 200 * 90);
}

fn send(side: &Sidecar, captured: Captured, input: &ID3D12Resource) {
    let work = captured
        .0
        .into_iter()
        .map(|o| Work::bind(o, |_, _| Ok((input.clone(), 0))))
        .collect();
    side.execute(work);
}
fn finish(side: &Sidecar) {
    let mut e = side.lock();
    let n = e.next - 1;
    e.wait(n).unwrap();
}
fn instance(blas: u64) -> [u8; 64] {
    let mut a = [0; 64];
    for i in [0, 5, 10] {
        a[4 * i..4 * i + 4].copy_from_slice(&1.0f32.to_le_bytes());
    }
    a[48..52].copy_from_slice(&0xd5123456u32.to_le_bytes());
    a[52..56].copy_from_slice(&0x01765432u32.to_le_bytes());
    a[56..].copy_from_slice(&blas.to_le_bytes());
    a
}

#[test]
fn dxr_ada_debug_layer() {
    // D3D12's debug switch is process-wide and must precede device creation,
    // including under an unfiltered parallel cargo test run.
    const NAME: &str = "dxr::tests::dxr_ada_debug_layer";
    if std::env::var_os("VICTORY_TEST_ISOLATED_DXR").is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", NAME, "--nocapture"])
            .env("VICTORY_TEST_ISOLATED_DXR", "1")
            .status()
            .unwrap();
        assert!(status.success(), "isolated Ada gate failed");
        return;
    }
    let require = std::env::var_os("VICTORY_REQUIRE_DXR_TESTS").is_some_and(|v| v == "1");
    if let Err(e) = victory_shader::emit::host::enable_debug_layer() {
        if require {
            panic!("Windows Graphics Tools required: {e}");
        }
        eprintln!("skipping {NAME}: Windows Graphics Tools debug layer unavailable ({e})");
        return;
    }
    let h = match std::env::var("VICTORY_D3D12_ADAPTER") {
        Ok(name) if !name.trim().is_empty() => victory_shader::emit::host::Host::on_adapter(name.trim()),
        _ => victory_shader::emit::host::Host::new(false),
    };
    let h = match h {
        Ok(h) => h,
        Err(e) => {
            if require {
                panic!("DXR 1.1 hardware adapter required: {e}");
            }
            eprintln!("skipping {NAME}: no SM 6.6 hardware adapter ({e})");
            return;
        }
    };
    let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    let tier_ok = unsafe {
        h.device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS5,
                (&raw mut o5).cast(),
                size_of_val(&o5) as u32,
            )
            .is_ok()
    } && o5.RaytracingTier.0 >= D3D12_RAYTRACING_TIER_1_1.0;
    if !tier_ok {
        if require {
            panic!("adapter lacks DXR Tier 1.1");
        }
        eprintln!("skipping {NAME}: hardware adapter lacks DXR Tier 1.1");
        return;
    }
    let name = h.adapter_name().unwrap_or_else(|| "unknown".to_owned());
    let _info = h
        .device
        .cast::<ID3D12InfoQueue>()
        .expect("debug layer required");
    let (queue, adapter) = unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        (
            h.device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap(),
            factory
                .EnumAdapterByLuid(h.device.GetAdapterLuid())
                .unwrap(),
        )
    };
    let side = Sidecar::new(&h.device, &queue, Some(&adapter)).unwrap();
    let geom = triangle();
    let mut blas = guest(0x1000, 1, 1, &raw const geom as u64);
    blas.desc.inputs.flags = 1;
    let vb: Vec<_> = [0f32, 0., 0., 1., 0., 0., 0., 1., 0.]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let vertex = commands::upload(&mut side.lock().mem, &vb).unwrap();
    send(&side, capture_build(1, &blas), &vertex);
    send(&side, Captured::copy(0x2000, 0x1000, 1), &vertex); // query still pending is a valid case
    let mut bytes = Vec::from(instance(0x2000));
    bytes.extend_from_slice(&instance(0)); // legal inactive instance, including a nonzero mask
    let input = commands::upload(&mut side.lock().mem, &bytes).unwrap();
    let tlas = guest(0x3000, 0, 2, 0x30_0000);
    send(&side, capture_build(1, &tlas), &input);
    // Read back the production patcher's *output* independently; byte 56..64
    // of the live instance is the only field allowed to change.
    let (out, expected_va) = {
        let e = side.lock();
        let f = e.pending.back().unwrap();
        (f.patched[0].clone(), e.entries[&0x2000].storage.gpu)
    };
    let patched = read_patched(&side, &out, bytes.len());
    let mut expected = bytes.clone();
    expected[56..64].copy_from_slice(&expected_va.to_le_bytes());
    assert_eq!(patched, expected);
    finish(&side);
    let top = side.srv(0x3000).expect("complete TLAS");
    let empty = side.srv(0).expect("built empty TLAS");
    let heap: ID3D12DescriptorHeap = unsafe {
        h.device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 2,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .unwrap()
    };
    let at = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
    crate::descriptor::host::tlas_srv(&h.device, &top, at);
    let step = unsafe {
        h.device
            .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
    } as usize;
    crate::descriptor::host::tlas_srv(
        &h.device,
        &empty,
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: at.ptr + step },
    );
    {
        let e = side.lock();
        let s = &e.stats;
        assert_eq!(
            (
                s.input,
                s.built,
                s.failed,
                s.skipped,
                s.missing_blas,
                s.compacted,
                s.tlas
            ),
            (3, 3, 0, 0, 0, 1, 1)
        );
        eprintln!(
            "adapter={name} DXR>=1.1 dynamic_blas={} compacted={} tlas={} missing_blas=0 compacted_size={}B",
            s.dynamic,
            s.compacted,
            s.tlas,
            e.entries[&0x1000].compact_size.load(Relaxed)
        );
    }
    // Freeze actual GPU versions at this point; pre-existing BLAS/TLAS use DXR
    // serialization, including an address map for TLAS relocation.
    let dir = tempfile::tempdir().unwrap();
    let snapshot: Vec<_> = capture_build(1, &tlas)
        .0
        .into_iter()
        .map(|o| Work::bind(o, |_, _| Ok((input.clone(), 0))))
        .collect();
    packet::save(&mut side.lock(), &snapshot, dir.path(), 7, 2).unwrap();
    let mut files = 0;
    for file in std::fs::read_dir(dir.path().join("native-rt")).unwrap() {
        let data = std::fs::read(file.unwrap().path()).unwrap();
        let (body, digest) = data.split_at(data.len() - 32);
        assert_eq!(blake3::hash(body).as_bytes(), digest);
        if body.starts_with(b"VRTBATCH") {
            assert!(body.ends_with(&bytes));
        } else {
            assert_eq!(&body[..8], b"VRTSEEDS");
            assert_eq!(u64::from_le_bytes(body[16..24].try_into().unwrap()), 4);
        }
        files += 1;
    }
    assert_eq!(files, 2);
    assert_trace(&h, &side, &top, 0);
    // Rehydrate two real geometries in order. The first triangle is outside the
    // ray. Hardware must report geometry index 1 for the second triangle.
    let mut second = geom;
    unsafe {
        second.data.triangles.vertex_buffer_va += 0x10000;
    }
    let geoms = [geom, second];
    let header = [0x0100_0000u32; 16];
    let mut static_desc = guest(0x8000, 1, 2, geoms.as_ptr() as u64).desc;
    static_desc.source_va = header.as_ptr() as u64;
    let shifted: Vec<u8> = [4f32, 0., 0., 5., 0., 0., 4., 1., 0.]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .chain(vb.iter().copied())
        .collect();
    let static_vb = commands::upload(&mut side.lock().mem, &shifted).unwrap();
    let ops = capture_rehydrate(1, &static_desc, std::ptr::null())
        .0
        .into_iter()
        .map(|op| {
            Work::bind(op, |va, _| {
                Ok((static_vb.clone(), if va == 0x10_0000 { 0 } else { 36 }))
            })
        })
        .collect();
    side.execute(ops);
    let si = commands::upload(&mut side.lock().mem, &instance(0x8000)).unwrap();
    send(
        &side,
        capture_build(1, &guest(0x9000, 0, 1, 0x90_0000)),
        &si,
    );
    finish(&side);
    assert_trace(&h, &side, &side.srv(0x9000).unwrap(), 1);
    assert_eq!(side.lock().stats.static_blas, 1);
    eprintln!(
        "Ada inline RayQuery dynamic GeometryIndex=0, rehydrated GeometryIndex=1, mask and instance attributes verified"
    );
    // A legal inactive float triangle (NaN x) cannot replace an active one
    // by refit. In strict mode (`VICTORY_DXR_STRICT_TLAS=1`), a full build
    // invalidates TLAS 0x3000 without harming its held `top` SRV; in live mode
    // (`!strict_tlas()`), the full rebuild writes to a fresh immutable slab slice
    // so TLAS 0x3000 stays live and traces its pinned previous BLAS.
    let old_2000_gpu = side.lock().entries[&0x2000].storage.gpu;
    blas.desc.dest_va = 0x2000;
    blas.desc.source_va = 0x2000;
    blas.desc.inputs.flags = 0x21;
    let mut inactive = vb.clone();
    inactive[..4].copy_from_slice(&f32::NAN.to_le_bytes());
    let changed = commands::upload(&mut side.lock().mem, &inactive).unwrap();
    send(&side, capture_build(1, &blas), &changed);
    finish(&side);
    if strict_tlas() {
        assert!(side.srv(0x3000).is_none());
    } else {
        assert_eq!(side.srv(0x3000), Some(top.clone()));
        // Verify P2 #3: diagnostic seed capture includes the older pinned BLAS 0x2000
        // generation still referenced by live TLAS 0x3000 so every serialized TLAS
        // relocation pointer resolves in `VRTSEEDS`.
        let new_2000_gpu = side.lock().entries[&0x2000].storage.gpu;
        assert_ne!(new_2000_gpu, old_2000_gpu);
        let seed_dir = tempfile::tempdir().unwrap();
        packet::save(&mut side.lock(), &[], seed_dir.path(), 8, 0).unwrap();
        let raw = std::fs::read(seed_dir.path().join("native-rt").join("initial.vrt")).unwrap();
        let (body, digest) = raw.split_at(raw.len() - 32);
        assert_eq!(blake3::hash(body).as_bytes(), digest);
        assert_eq!(&body[..8], b"VRTSEEDS");
        let mut cursor = 16usize;
        let read_u64 = |pos: &mut usize| -> u64 {
            let v = u64::from_le_bytes(body[*pos..*pos + 8].try_into().unwrap());
            *pos += 8;
            v
        };
        let count = read_u64(&mut cursor) as usize;
        let mut blas_vas = std::collections::HashSet::new();
        let mut blas_2000_count = 0usize;
        let mut tlas_3000_blob = None;
        for _ in 0..count {
            let key = read_u64(&mut cursor);
            let _serial = read_u64(&mut cursor);
            let is_top = read_u64(&mut cursor) != 0;
            let gpu_va = read_u64(&mut cursor);
            let blob_len = read_u64(&mut cursor) as usize;
            let blob = &body[cursor..cursor + blob_len];
            cursor += blob_len;
            if is_top {
                if key == 0x3000 {
                    tlas_3000_blob = Some(blob);
                }
            } else {
                blas_vas.insert(gpu_va);
                if key == 0x2000 {
                    blas_2000_count += 1;
                }
            }
        }
        assert_eq!(cursor, body.len());
        assert_eq!(
            blas_2000_count, 2,
            "VRTSEEDS must serialize both the older pinned and newer BLAS 0x2000 generations"
        );
        assert!(blas_vas.contains(&old_2000_gpu));
        assert!(blas_vas.contains(&new_2000_gpu));
        let tlas_blob = tlas_3000_blob.expect("live TLAS 0x3000 serialized in VRTSEEDS");
        let hdr_size = size_of::<D3D12_SERIALIZED_RAYTRACING_ACCELERATION_STRUCTURE_HEADER>();
        assert!(tlas_blob.len() >= hdr_size);
        let num_ptrs = u64::from_le_bytes(tlas_blob[48..56].try_into().unwrap()) as usize;
        assert!(num_ptrs >= 1, "TLAS 0x3000 must serialize BLAS relocation pointers");
        let mut found_old = false;
        for i in 0..num_ptrs {
            let off = hdr_size + i * 8;
            let ptr = u64::from_le_bytes(tlas_blob[off..off + 8].try_into().unwrap());
            if ptr != 0 {
                assert!(
                    blas_vas.contains(&ptr),
                    "TLAS relocation pointer {ptr:#x} missing from VRTSEEDS BLAS set"
                );
                if ptr == old_2000_gpu {
                    found_old = true;
                }
            }
        }
        assert!(
            found_old,
            "TLAS 0x3000 relocation table must resolve old pinned BLAS 0x2000 VA"
        );
    }
    assert_eq!(side.lock().stats.refits, 0);
    assert_trace(&h, &side, &top, 0); // this SRV still pins the previous BLAS
    assert!(side.srv(0x9000).is_some());

    let mut norm_geom = triangle();
    norm_geom.data.triangles.vertex_format = DXGI_FORMAT_R16G16B16A16_SNORM.0 as u32;
    norm_geom.data.triangles.vertex_buffer_stride = 8;
    let mut norm = guest(0xb000, 1, 1, &raw const norm_geom as u64);
    norm.desc.inputs.flags = 1;
    let vertices: Vec<_> = [0i16, 0, 0, 0, 32767, 0, 0, 0, 0, 32767, 0, 0]
        .into_iter()
        .flat_map(i16::to_le_bytes)
        .collect();
    let fixed = commands::upload(&mut side.lock().mem, &vertices).unwrap();
    send(&side, capture_build(1, &norm), &fixed);
    norm.desc.source_va = norm.desc.dest_va;
    norm.desc.inputs.flags = 0x21;
    send(&side, capture_build(1, &norm), &fixed);
    finish(&side);
    assert_eq!(side.lock().stats.refits, 1);
    eprintln!(
        "Ada refit: SNORM updated; float active-to-inactive full rebuild, old TLAS still traces"
    );

    let missing = commands::upload(&mut side.lock().mem, &instance(0x5000)).unwrap();
    let one = guest(0x4000, 0, 1, 0x40_0000);
    send(&side, capture_build(1, &one), &missing);
    finish(&side);
    assert!(side.srv(0x4000).is_none());
    send(&side, Captured::copy(0x3000, 0x2000, 0), &vertex);
    finish(&side);
    {
        let e = side.lock();
        assert_eq!(
            (e.stats.missing_blas, e.stats.failed, e.stats.skipped),
            (1, 1, 1)
        );
        assert_eq!(
            e.stats.input,
            e.stats.built + e.stats.skipped + e.stats.failed
        );
    }

    // Track A hardware verification on Ada under D3D12 Debug Layer:
    // 1. Canonical R16_UINT / R32_UINT indexed BLAS builds + `ScratchBatcher`
    //    multi-BLAS batching in one submit.
    // 2. Self-`CopyAs` (`dst == src`, mode=1) allocates a fresh non-overlapping slice.
    // 3. Steady-state in-place TLAS reuse (in live mode) preserves the exact same
    //    `ID3D12Resource`, replaces old BLAS pins after fence completion, preserves
    //    later queued rebuilds when an earlier rebuild fails, and retains candidate
    //    BLAS pins on failed latest in-place builds until resource destruction.
    let mut ib_vb = vb.clone(); // offset 0..36: 3 float3 vertices
    ib_vb.resize(64, 0);
    for idx in [0u16, 1, 2] {
        ib_vb.extend_from_slice(&idx.to_le_bytes()); // offset 64..70: R16 indices
    }
    ib_vb.resize(80, 0);
    for idx in [0u32, 1, 2] {
        ib_vb.extend_from_slice(&idx.to_le_bytes()); // offset 80..92: R32 indices
    }
    let idx_buf = commands::upload(&mut side.lock().mem, &ib_vb).unwrap();
    let mut g_r16 = triangle();
    g_r16.data.triangles.index_format = DXGI_FORMAT_R16_UINT.0 as u32;
    g_r16.data.triangles.index_count = 3;
    g_r16.data.triangles.index_buffer = 0x20_0000;
    let mut g_r32 = triangle();
    g_r32.data.triangles.index_format = DXGI_FORMAT_R32_UINT.0 as u32;
    g_r32.data.triangles.index_count = 3;
    g_r32.data.triangles.index_buffer = 0x20_0100;
    let indexed_batch = [
        guest(0xc000, 1, 1, &raw const g_r16 as u64),
        guest(0xd000, 1, 1, &raw const g_r32 as u64),
    ];
    let ops: Arc<[Work]> = capture_build(2, indexed_batch.as_ptr())
        .0
        .into_iter()
        .map(|op| {
            Work::bind(op, |va, _| {
                let off = match va {
                    0x10_0000 => 0,
                    0x20_0000 => 64,
                    0x20_0100 => 80,
                    _ => unreachable!(),
                };
                Ok((idx_buf.clone(), off))
            })
        })
        .collect();
    side.execute(ops);
    finish(&side);
    assert!(
        side.lock().stats.blas_batched >= 1,
        "ScratchBatcher must batch independent BLASes in one submit"
    );

    // Build TLAS 0xe000 referencing R16_UINT BLAS 0xc000.
    let inst_c = commands::upload(&mut side.lock().mem, &instance(0xc000)).unwrap();
    send(
        &side,
        capture_build(1, &guest(0xe000, 0, 1, 0xe0_0000)),
        &inst_c,
    );
    finish(&side);
    let stable_tlas = side.srv(0xe000).expect("R16_UINT TLAS");
    assert_trace(&h, &side, &stable_tlas, 0);

    // Self-CopyAs (dst == src == 0xd000) must allocate a distinct non-overlapping slice.
    let (old_d_gpu, old_d_bytes) = {
        let e = side.lock();
        let entry = &e.entries[&0xd000];
        (entry.storage.gpu, entry.storage.bytes)
    };
    send(&side, Captured::copy(0xd000, 0xd000, 1), &vertex);
    finish(&side);
    {
        let e = side.lock();
        let entry = &e.entries[&0xd000];
        let new_gpu = entry.storage.gpu;
        let new_bytes = entry.storage.bytes;
        assert_ne!(new_gpu, old_d_gpu, "self-CopyAs must not alias source VA");
        assert!(
            new_gpu + new_bytes <= old_d_gpu || old_d_gpu + old_d_bytes <= new_gpu,
            "self-CopyAs must allocate a non-overlapping slice"
        );
    }

    // Rebuild TLAS 0xe000 referencing self-compacted R32_TYPELESS BLAS 0xd000.
    let c_entry = side.lock().entries[&0xc000].clone();
    let d_entry = side.lock().entries[&0xd000].clone();
    let inst_d = commands::upload(&mut side.lock().mem, &instance(0xd000)).unwrap();
    send(
        &side,
        capture_build(1, &guest(0xe000, 0, 1, 0xe0_0000)),
        &inst_d,
    );
    finish(&side);
    if strict_tlas() {
        let strict_rebuilt = side.srv(0xe000).expect("strict TLAS rebuild");
        assert_ne!(
            strict_rebuilt, stable_tlas,
            "strict mode must allocate a fresh TLAS resource"
        );
        assert_eq!(side.lock().stats.tlas_reused, 0);
        assert_trace(&h, &side, &strict_rebuilt, 0);
        drop(strict_rebuilt);
        drop(c_entry);
        drop(d_entry);
        drop(stable_tlas);
    } else {
        assert_eq!(
            side.srv(0xe000),
            Some(stable_tlas.clone()),
            "steady-state TLAS rebuild must reuse the same ID3D12Resource in-place"
        );
        assert_trace(&h, &side, &stable_tlas, 0);
        {
            let e = side.lock();
            assert!(e.stats.tlas_reused >= 1);
            let pins = e.entries[&0xe000]
                .pins
                .as_ref()
                .unwrap()
                .lock()
                .unwrap();
            assert!(
                !pins.iter().any(|(_, p)| Arc::ptr_eq(p, &c_entry)),
                "old BLAS 0xc000 pin must be released after in-place TLAS fence completes"
            );
            assert!(
                pins.iter().any(|(_, p)| Arc::ptr_eq(p, &d_entry)),
                "new BLAS 0xd000 pin must be held by the reused TLAS PinSlot"
            );
        }

        // P1 #2 regression 1 (same batch): failed in-place TLAS f1 (all missing)
        // followed by valid in-place TLAS f2 (0xc000) in ONE batch must keep 0xe000
        // present, ready, and traceable.
        let both_inst_bytes: Vec<u8> = instance(0x5000)
            .into_iter()
            .chain(instance(0xc000))
            .collect();
        let both_inst = commands::upload(&mut side.lock().mem, &both_inst_bytes).unwrap();
        let pair_batch = [
            guest(0xe000, 0, 1, 0xe1_0000),
            guest(0xe000, 0, 1, 0xe1_0040),
        ];
        let pair_ops: Arc<[Work]> = capture_build(2, pair_batch.as_ptr())
            .0
            .into_iter()
            .map(|op| {
                Work::bind(op, |va, _| {
                    let off = if va == 0xe1_0000 { 0 } else { 64 };
                    Ok((both_inst.clone(), off))
                })
            })
            .collect();
        side.execute(pair_ops);
        finish(&side);
        assert_eq!(
            side.srv(0xe000),
            Some(stable_tlas.clone()),
            "earlier failed in-place rebuild in same batch must not evict later valid rebuild"
        );
        assert_trace(&h, &side, &stable_tlas, 0);
        {
            let e = side.lock();
            let pins = e.entries[&0xe000]
                .pins
                .as_ref()
                .unwrap()
                .lock()
                .unwrap();
            assert!(pins.iter().any(|(_, p)| Arc::ptr_eq(p, &c_entry)));
        }

        // P1 #2 regression 2 (separate queued flights, deterministic): stall DIRECT
        // behind an unsignaled fence so f1 (all missing) and f2 (valid 0xd000) are
        // guaranteed to both be pending simultaneously before collection.
        let gate: ID3D12Fence = unsafe {
            h.device
                .CreateFence(0, D3D12_FENCE_FLAG_NONE)
                .expect("gate fence")
        };
        unsafe { queue.Wait(&gate, 1).expect("queue wait on gate") };
        send(
            &side,
            capture_build(1, &guest(0xe000, 0, 1, 0xe2_0000)),
            &missing,
        );
        send(
            &side,
            capture_build(1, &guest(0xe000, 0, 1, 0xe2_0040)),
            &inst_d,
        );
        assert!(
            side.lock().pending.len() >= 2,
            "both f1 and f2 must be pending simultaneously before collection"
        );
        unsafe { gate.Signal(1).expect("signal gate fence") };
        finish(&side);
        assert_eq!(
            side.srv(0xe000),
            Some(stable_tlas.clone()),
            "earlier failed in-place flight must not evict later queued valid flight"
        );
        assert_trace(&h, &side, &stable_tlas, 0);
        {
            let e = side.lock();
            let pins = e.entries[&0xe000]
                .pins
                .as_ref()
                .unwrap()
                .lock()
                .unwrap();
            assert!(pins.iter().any(|(_, p)| Arc::ptr_eq(p, &d_entry)));
            assert!(
                !pins.iter().any(|(_, p)| Arc::ptr_eq(p, &c_entry)),
                "c_entry must not be in PinSlot prior to the failed-latest retention test"
            );
        }

        // P1 #1 regression: verify a brand-new candidate BLAS (`c_entry`, NOT in
        // PinSlot before the failed build) is merged into PinSlot by `retain_table_pins`
        // even when a later BLAS rebuild replaces `0xc000` and clears `self.table`
        // before `f_bad` is collected, stays alive while the external `stable_tlas`
        // COM resource is held, and releases once `stable_tlas` drops after
        // `finish_slot_readers()`.
        let c_weak = Arc::downgrade(&c_entry);
        drop(c_entry);
        drop(d_entry);
        let gate2: ID3D12Fence = unsafe {
            h.device
                .CreateFence(0, D3D12_FENCE_FLAG_NONE)
                .expect("gate2 fence")
        };
        unsafe { queue.Wait(&gate2, 1).expect("queue wait on gate2") };
        send(
            &side,
            capture_build(1, &guest(0xe000, 0, 1, 0xe3_0000)),
            &missing,
        );
        // Replace 0xc000 while f_bad is still pending on GPU (clears `self.table` too).
        let replace_c: Arc<[Work]> = capture_build(1, &guest(0xc000, 1, 1, &raw const g_r16 as u64))
            .0
            .into_iter()
            .map(|op| {
                Work::bind(op, |va, _| {
                    let off = if va == 0x10_0000 { 0 } else { 64 };
                    Ok((idx_buf.clone(), off))
                })
            })
            .collect();
        side.execute(replace_c);
        assert!(
            side.lock().pending.len() >= 2,
            "failed TLAS and replacement BLAS must both be pending before collection"
        );
        unsafe { gate2.Signal(1).expect("signal gate2 fence") };
        finish(&side);
        assert!(side.srv(0xe000).is_none());
        assert!(
            c_weak.strong_count() > 0,
            "brand-new candidate BLAS must be retained by PinSlot while external TLAS handle is held"
        );
        side.finish_slot_readers();
        drop(stable_tlas);
        assert_eq!(
            c_weak.strong_count(),
            0,
            "retained candidate BLAS must release once external TLAS handle drops"
        );
    }
    {
        let e = side.lock();
        assert_eq!(
            e.stats.input,
            e.stats.built + e.stats.skipped + e.stats.failed
        );
        assert!(!e.free_inst.is_empty(), "inst buffer must be returned to pool");
        assert!(
            !e.free_table_uploads.is_empty(),
            "table upload buffer must be returned to pool"
        );
    }
    drop(top);
    drop(empty);
    drop(heap);
    drop(side);
    unsafe { h.device.GetDeviceRemovedReason() }.unwrap();
    h.check_debug_errors().unwrap();
    eprintln!("D3D12 InfoQueue Error/Corruption=0");
}

#[test]
fn index_format_rejects_compressed_typeless_and_validates_indexed() {
    let mut mock_addr = |va: u64, len: u64, align: u64| -> Checked<u64> {
        if va == 0 || !va.is_multiple_of(align) || len == 0 || va.checked_add(len).is_none() {
            return Err("invalid GPU input range");
        }
        Ok(0x1_0000_0000 + va)
    };
    let mut build_for = |index_format: DXGI_FORMAT,
                         index_buffer: u64,
                         index_count: u32,
                         rehydrate: bool|
     -> Checked<D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC> {
        let mut t = unsafe { triangle().data.triangles };
        t.index_format = index_format.0 as u32;
        t.index_buffer = index_buffer;
        t.index_count = index_count;
        let b = capture::Build {
            desc: GuestBuildAsDesc {
                dest_va: 0x1000,
                inputs: GuestBuildAsInputs {
                    kind: 1,
                    flags: 0,
                    num_descs: 1,
                    descs_layout: 0,
                    ptr_or_va: 0,
                },
                source_va: 0,
                scratch_va: 0,
            },
            inputs: Ok(capture::Inputs::Blas(vec![capture::Geometry::Triangles(
                1, t,
            )])),
            postbuild: vec![],
            stream: vec![],
            rehydrate: rehydrate.then_some(capture::Rehydrate {
                extra: None,
                header: Ok([0x0100_0000; 16]),
                hr: 0,
            }),
        };
        match geometry::translate(&b, &mut mock_addr)? {
            Native::Blas(geoms, _) => Ok(unsafe { geoms[0].Anonymous.Triangles }),
            _ => panic!("expected BLAS"),
        }
    };

    // Standard R16_UINT (57) and R32_UINT (42) indexed triangles succeed.
    for rehydrate in [false, true] {
        let r16 = build_for(DXGI_FORMAT_R16_UINT, 0x20_0002, 3, rehydrate).unwrap();
        assert_eq!(r16.IndexFormat, DXGI_FORMAT_R16_UINT);
        assert_eq!(r16.IndexCount, 3);
        assert_eq!(r16.IndexBuffer, 0x1_0020_0002);
    }
    let r32 = build_for(DXGI_FORMAT_R32_UINT, 0x20_0004, 3, false).unwrap();
    assert_eq!(r32.IndexFormat, DXGI_FORMAT_R32_UINT);
    assert_eq!(r32.IndexCount, 3);
    assert_eq!(r32.IndexBuffer, 0x1_0020_0004);

    // Xbox XDXR compressed typeless streams (`R16_TYPELESS` = 53, `R32_TYPELESS` = 39)
    // must fail closed rather than aliasing raw integer indices.
    for rehydrate in [false, true] {
        assert_eq!(
            build_for(DXGI_FORMAT_R16_TYPELESS, 0x20_0002, 3, rehydrate).unwrap_err(),
            "compressed XDXR index format"
        );
    }
    assert_eq!(
        build_for(DXGI_FORMAT_R32_TYPELESS, 0x20_0004, 3, false).unwrap_err(),
        "compressed XDXR index format"
    );

    // Non-indexed cases normalize to DXGI_FORMAT_UNKNOWN with IndexBuffer = 0.
    let stale_unknown = build_for(DXGI_FORMAT_UNKNOWN, 0xdead_beef, 0, false).unwrap();
    assert_eq!(stale_unknown.IndexFormat, DXGI_FORMAT_UNKNOWN);
    assert_eq!(stale_unknown.IndexBuffer, 0);
    assert_eq!(stale_unknown.IndexCount, 0);

    let zero_r16 = build_for(DXGI_FORMAT_R16_UINT, 0, 0, false).unwrap();
    assert_eq!(zero_r16.IndexFormat, DXGI_FORMAT_UNKNOWN);
    assert_eq!(zero_r16.IndexBuffer, 0);
    assert_eq!(zero_r16.IndexCount, 0);

    for fmt in [DXGI_FORMAT_R16_TYPELESS, DXGI_FORMAT_R32_TYPELESS] {
        let zero_typeless = build_for(fmt, 0, 0, false).unwrap();
        assert_eq!(zero_typeless.IndexFormat, DXGI_FORMAT_UNKNOWN);
        assert_eq!(zero_typeless.IndexBuffer, 0);
        assert_eq!(zero_typeless.IndexCount, 0);
    }

    // Malformed cases remain rejected.
    assert_eq!(
        build_for(DXGI_FORMAT_R16_UINT, 0x20_0000, 0, false).unwrap_err(),
        "invalid index format or buffer"
    );
    assert_eq!(
        build_for(DXGI_FORMAT_R16_UINT, 0, 3, false).unwrap_err(),
        "invalid GPU input range"
    );
    assert_eq!(
        build_for(DXGI_FORMAT_R16_TYPELESS, 0x20_0000, 0, false).unwrap_err(),
        "invalid index format or buffer"
    );
    assert_eq!(
        build_for(DXGI_FORMAT_R8_UINT, 0x20_0000, 3, false).unwrap_err(),
        "invalid index format or buffer"
    );
}

#[test]
fn scratch_batcher_bumps_aligns_and_flushes_on_hazards() {
    let mut b = ScratchBatcher::default();
    assert!(!b.has_pending());

    // Consecutive independent BLAS builds bump-allocate on 256B boundaries without barriers.
    assert_eq!(b.alloc(1, 2048, 100, 0x1000, 0), (false, 0));
    assert_eq!(b.alloc(1, 2048, 300, 0x2000, 0), (false, 256));
    assert_eq!(b.alloc(1, 2048, 512, 0x3000, 0), (false, 768));
    assert!(b.has_pending());

    // Reading an unbarriered dest as a refit source forces a UAV barrier and resets cursor.
    assert_eq!(b.alloc(1, 2048, 256, 0x4000, 0x2000), (true, 0));

    // Overwriting an unbarriered dest forces a UAV barrier and resets cursor.
    assert_eq!(b.alloc(1, 2048, 256, 0x4000, 0), (true, 0));

    // Exhausting scratch capacity forces a UAV barrier and resets cursor.
    assert_eq!(b.alloc(1, 2048, 1536, 0x5000, 0), (false, 256));
    assert_eq!(b.alloc(1, 2048, 512, 0x6000, 0), (true, 0));

    // Growing to a new scratch buffer resets cursor to 0 without dropping hazard tracking.
    assert_eq!(b.alloc(2, 4096, 512, 0x7000, 0), (false, 0));
    assert_eq!(b.alloc(2, 4096, 256, 0x8000, 0x6000), (true, 0));

    b.reset();
    assert!(!b.has_pending());
}

#[test]
fn cull_mask_and_refit_period_parsing() {
    use commands::{CULL_MASK_TAG_MODE, parse_cull_mask_cfg};
    assert_eq!(parse_cull_mask_cfg(None), 0);
    assert_eq!(parse_cull_mask_cfg(Some("")), 0);
    assert_eq!(parse_cull_mask_cfg(Some("0")), 0);
    assert_eq!(parse_cull_mask_cfg(Some("off")), 0);
    assert_eq!(parse_cull_mask_cfg(Some("false")), 0);
    assert_eq!(parse_cull_mask_cfg(Some("1")), 0x80);
    assert_eq!(parse_cull_mask_cfg(Some("on")), 0x80);
    assert_eq!(parse_cull_mask_cfg(Some("0x80")), 0x80);
    assert_eq!(parse_cull_mask_cfg(Some("64")), 0x40);
    assert_eq!(parse_cull_mask_cfg(Some("tag:0x80")), CULL_MASK_TAG_MODE | 0x80);
    assert_eq!(parse_cull_mask_cfg(Some("TAG:1")), CULL_MASK_TAG_MODE | 0x80);
    assert_eq!(parse_cull_mask_cfg(Some("tag:0")), 0);
    assert_eq!(parse_cull_mask_cfg(Some("256")), 0);
    assert_eq!(parse_cull_mask_cfg(Some("bogus")), 0);

    assert_eq!(parse_refit_period(None), DEFAULT_REFIT_PERIOD);
    assert_eq!(parse_refit_period(Some("0")), 0);
    assert_eq!(parse_refit_period(Some("128")), 128);
    assert_eq!(parse_refit_period(Some("nope")), DEFAULT_REFIT_PERIOD);
}

fn assert_trace(
    h: &victory_shader::emit::host::Host,
    side: &Sidecar,
    top: &ID3D12Resource,
    geometry: u32,
) {
    use victory_shader::emit::rt_replay::{HIT_WORDS, QueryMode, ray_query_shader};
    let shader = ray_query_shader(1, QueryMode::Closest).unwrap();
    let (root, pso) = h.compute_pipeline(&shader).unwrap();
    let mut bindings: Vec<_> = shader
        .root_srvs
        .iter()
        .map(|&s| (s, false))
        .chain(shader.root_uavs.iter().map(|&s| (s, true)))
        .collect();
    bindings.sort_unstable();
    let mut words = vec![2u32, 0, 0, 0];
    for mask in [1, 2] {
        words.extend([0.25f32, 0.25, -1., 0., 0., 0., 1., 10.].map(f32::to_bits));
        words.extend([mask, 0, 0, 0]);
    }
    let rays: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let mut e = side.lock();
    let rays = commands::upload(&mut e.mem, &rays).unwrap();
    let bytes = (2 * HIT_WORDS * 4) as u64;
    let out = e
        .mem
        .buffer(
            bytes,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            memory::Class::Report,
        )
        .unwrap();
    let read = e
        .mem
        .buffer(
            bytes,
            D3D12_HEAP_TYPE_READBACK,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_FLAG_NONE,
            memory::Class::Report,
        )
        .unwrap();
    unsafe {
        let alloc: ID3D12CommandAllocator = h
            .device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .unwrap();
        let list: ID3D12GraphicsCommandList4 = h
            .device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
            .unwrap();
        let heaps = [
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
        ]
        .map(|ty| {
            Some(
                h.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: ty,
                        NumDescriptors: 1,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
                    .unwrap(),
            )
        });
        list.SetDescriptorHeaps(&heaps);
        list.SetPipelineState(&pso);
        list.SetComputeRootSignature(&root);
        list.SetComputeRoot32BitConstant(0, 0, 0);
        for (i, &binding) in bindings.iter().enumerate() {
            let i = i as u32 + 1;
            match binding {
                (0, true) => list.SetComputeRootUnorderedAccessView(i, out.GetGPUVirtualAddress()),
                (0, false) => list.SetComputeRootShaderResourceView(i, rays.GetGPUVirtualAddress()),
                (victory_shader::emit::SLOT_TLAS_0, false) => {
                    list.SetComputeRootShaderResourceView(i, top.GetGPUVirtualAddress())
                }
                _ => panic!("unexpected oracle binding"),
            }
        }
        list.Dispatch(1, 1, 1);
        list.ResourceBarrier(&[crate::host::transition(
            &out,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        list.CopyBufferRegion(&read, 0, &out, 0, bytes);
        list.Close().unwrap();
        e.queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        let n = e.next;
        e.next += 1;
        e.queue.Signal(&e.fence, n).unwrap();
        e.wait(n).unwrap();
    }
    let data = commands::read_bytes(&read, bytes as usize).unwrap();
    let hits: Vec<_> = data
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect();
    assert_eq!(
        &hits[..9],
        &[
            1,
            1f32.to_bits(),
            0.25f32.to_bits(),
            0.25f32.to_bits(),
            0x123456,
            0,
            0x765432,
            geometry,
            0
        ]
    );
    assert!(
        hits[HIT_WORDS..].iter().all(|&w| w == 0),
        "excluded instance mask must miss"
    );
}

fn read_patched(side: &Sidecar, src: &ID3D12Resource, len: usize) -> Vec<u8> {
    let mut e = side.lock();
    let dst = e
        .mem
        .buffer(
            len as u64,
            D3D12_HEAP_TYPE_READBACK,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_FLAG_NONE,
            memory::Class::Report,
        )
        .unwrap();
    // Separate Execute on the same queue: the buffer has decayed to COMMON.
    unsafe {
        let alloc: ID3D12CommandAllocator = e
            .mem
            .dev
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .unwrap();
        let list: ID3D12GraphicsCommandList = e
            .mem
            .dev
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
            .unwrap();
        list.CopyBufferRegion(&dst, 0, src, 0, len as u64);
        list.Close().unwrap();
        e.queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        let n = e.next;
        e.next += 1;
        e.queue.Signal(&e.fence, n).unwrap();
        e.wait(n).unwrap();
    }
    commands::read_bytes(&dst, len).unwrap()
}


/// A compressed index stream in the console's layout (`decode.hlsl`), made
/// here from `clusters` of (vertex-list entries, local triangles), and the R32
/// indices it decodes to. Synthetic, so that no title data is checked in; the
/// shapes follow streams dumped from the title (one small cluster; two
/// clusters; three clusters with an odd vertex-list length).
fn xdxr_stream(clusters: &[(Vec<u16>, Vec<[u8; 3]>)]) -> (Vec<u8>, Vec<u8>) {
    let tris: usize = clusters.iter().map(|c| c.1.len()).sum();
    let listed: usize = clusters.iter().map(|c| c.0.len()).sum();
    let mut s = Vec::new();
    s.extend((clusters.len() as u16).to_le_bytes());
    s.extend(0u16.to_le_bytes());
    s.extend((tris as u32).to_le_bytes());
    s.extend((listed as u32).to_le_bytes());
    let (mut vbase, mut tbase) = (0u32, 0u32);
    for (verts, t) in clusters {
        let shape = (verts.len() as u32 - 1) | ((t.len() as u32 - 1) << 7);
        s.extend(shape.to_le_bytes());
        s.extend((vbase | (tbase << 16)).to_le_bytes());
        s.extend([0u8; 8]);
        vbase += verts.len() as u32;
        tbase += t.len() as u32;
    }
    let mut indices = Vec::new();
    for (c, (verts, t)) in clusters.iter().enumerate() {
        for tri in t {
            let w = u32::from(tri[0]) | (u32::from(tri[1]) << 7) | (u32::from(tri[2]) << 14) | ((c as u32) << 21);
            s.extend(w.to_le_bytes());
            // (decoded with the second and third vertex swapped: `VICTORY_NATIVE_RT_FACE`)
            for &l in [tri[0], tri[2], tri[1]].iter() {
                indices.extend(u32::from(verts[usize::from(l)]).to_le_bytes());
            }
        }
    }
    for (verts, _) in clusters {
        for v in verts {
            s.extend(v.to_le_bytes());
        }
    }
    (s, indices)
}

/// Synthetic compressed streams ([`xdxr_stream`]), their decoded indices and
/// vertex counts: clusters of (vertices, triangles) over `vcount` vertices.
fn xdxr_fixtures() -> Vec<(Vec<u8>, Vec<u8>, u32)> {
    let mut seed = 0x2545_f491_u32;
    let mut next = move |n: u32| {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) % n
    };
    let shapes: [(&[(u32, u32)], u32); 3] = [(&[(10, 6)], 10), (&[(100, 100), (46, 52)], 172), (&[(128, 200), (101, 150), (60, 80)], 538)];
    shapes
        .iter()
        .map(|&(clusters, vcount)| {
            let clusters: Vec<(Vec<u16>, Vec<[u8; 3]>)> = clusters
                .iter()
                .map(|&(nv, nt)| {
                    let verts = (0..nv).map(|_| next(vcount) as u16).collect();
                    let tris = (0..nt).map(|_| std::array::from_fn(|_| next(nv) as u8)).collect();
                    (verts, tris)
                })
                .collect();
            let (stream, indices) = xdxr_stream(&clusters);
            (stream, indices, vcount)
        })
        .collect()
}

fn xdxr_header(stream: &[u8]) -> [u32; 3] {
    std::array::from_fn(|i| u32::from_le_bytes(stream[4 * i..4 * i + 4].try_into().unwrap()))
}

#[test]
fn xdxr_stream_length_matches_the_fixtures() {
    let fixtures = xdxr_fixtures();
    assert_eq!(fixtures[0].0.len(), 72, "one cluster, 10 vertices, 6 triangles");
    assert_eq!(fixtures[2].0.len() % 4, 2, "an odd vertex-list length");
    for (stream, indices, _) in &fixtures {
        let tris = (indices.len() / 12) as u32;
        assert_eq!(geometry::stream_len(xdxr_header(stream), tris), Some(stream.len() as u64));
        assert_eq!(geometry::stream_len(xdxr_header(stream), tris + 1), None);
    }
    assert_eq!(geometry::stream_len([0, 1, 3], 1), None, "no cluster");
    assert_eq!(geometry::stream_len([1, 1, 200], 1), None, "list too long");
}

#[test]
fn typeless_expansions_bind_an_aligned_source() {
    let mut mock_addr = |va: u64, len: u64, align: u64| -> Checked<u64> {
        if va == 0 || !va.is_multiple_of(align) || len == 0 || va.checked_add(len).is_none() {
            return Err("invalid GPU input range");
        }
        Ok(0x1_0000_0000 + va)
    };
    let mut build_for = |index_format: DXGI_FORMAT,
                         index_buffer: u64,
                         index_count: u32,
                         opts: geometry::Opts,
                         header: Option<[u32; 3]>|
     -> Checked<(D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC, Vec<geometry::Expand>)> {
        let mut t = unsafe { triangle().data.triangles };
        t.index_format = index_format.0 as u32;
        t.index_buffer = index_buffer;
        t.index_count = index_count;
        t.vertex_format = DXGI_FORMAT_R32G32_FLOAT.0 as u32;
        t.vertex_buffer_stride = 8;
        let b = capture::Build {
            desc: guest(0x1000, 1, 1, 0).desc,
            inputs: Ok(capture::Inputs::Blas(vec![
                capture::Geometry::Triangles(1, unsafe { triangle().data.triangles }),
                capture::Geometry::Triangles(1, t),
            ])),
            postbuild: vec![],
            stream: vec![],
            rehydrate: None,
        };
        match geometry::translate_with(&b, &mut mock_addr, opts, &mut |_| header)? {
            Native::Blas(geoms, ex) => Ok((unsafe { geoms[1].Anonymous.Triangles }, ex)),
            _ => panic!("expected BLAS"),
        }
    };
    let off = geometry::Opts {
        as_uint: false,
        decode: geometry::Decode::Off,
    };
    let clamp = geometry::Opts { as_uint: true, ..off };
    let full = geometry::Opts {
        decode: geometry::Decode::Full,
        ..off
    };
    let idx = geometry::Opts {
        decode: geometry::Decode::Indices,
        ..off
    };
    // Off: refused as before.
    assert_eq!(
        build_for(DXGI_FORMAT_R16_TYPELESS, 0x20_0002, 6, off, None).unwrap_err(),
        "compressed XDXR index format"
    );
    // The plain-index experiment.
    let (t, ex) = build_for(DXGI_FORMAT_R16_TYPELESS, 0x20_0002, 6, clamp, None).unwrap();
    assert_eq!((t.IndexFormat, t.IndexCount, t.IndexBuffer), (DXGI_FORMAT_R32_UINT, 6, 0));
    assert_eq!(
        ex,
        [geometry::Expand {
            geom: 1,
            src: 0x1_0020_0000,
            shift: 2,
            wide: false,
            tris: 2,
            vertices: 3,
            len: 0,
            decode: false,
            transform: None,
        }]
    );
    let (_, ex) = build_for(DXGI_FORMAT_R32_TYPELESS, 0x20_0004, 3, clamp, None).unwrap();
    assert_eq!((ex[0].src, ex[0].shift, ex[0].wide), (0x1_0020_0004, 0, true));
    assert_eq!(
        build_for(DXGI_FORMAT_R16_TYPELESS, 0x20_0002, 4, clamp, None).unwrap_err(),
        "compressed XDXR index format"
    );
    assert_eq!(
        build_for(DXGI_FORMAT_R32_TYPELESS, 0x20_0002, 3, clamp, None).unwrap_err(),
        "invalid typeless index buffer"
    );
    // Decode: the header sizes the bound range; the vertices move to UNORM16 at +2.
    let (t, ex) = build_for(DXGI_FORMAT_R16_TYPELESS, 0x20_0002, 6, full, Some([1, 2, 4])).unwrap();
    assert_eq!((t.IndexFormat, t.IndexCount, t.IndexBuffer), (DXGI_FORMAT_R32_UINT, 6, 0));
    assert_eq!(t.VertexFormat, DXGI_FORMAT_R16G16B16A16_UNORM);
    assert_eq!(t.VertexBuffer.StartAddress, 0x1_0010_0002);
    assert_eq!(
        ex,
        [geometry::Expand {
            geom: 1,
            src: 0x1_0020_0000,
            // (bit 8: the second and third vertex swapped, `VICTORY_NATIVE_RT_FACE`)
            shift: 2 | 0x100,
            wide: false,
            tris: 2,
            vertices: 3,
            len: 12 + 16 + 8 + 8,
            decode: true,
            // (the test's memory answers every read with the stream's header)
            transform: ex[0].transform,
        }]
    );
    let (t, ex) = build_for(DXGI_FORMAT_R16_TYPELESS, 0x20_0000, 6, idx, None).unwrap();
    assert_eq!(t.VertexFormat, DXGI_FORMAT_R32G32_FLOAT);
    assert_eq!(t.VertexBuffer.StartAddress, 0x1_0010_0000);
    assert_eq!((ex[0].shift, ex[0].len), (0x100, 12 + 26 * 2 + 256));
    assert_eq!(
        build_for(DXGI_FORMAT_R16_TYPELESS, 0x20_0002, 6, full, Some([1, 3, 4])).unwrap_err(),
        "invalid compressed stream header"
    );
    // R32 streams are not seen yet: refused.
    assert_eq!(
        build_for(DXGI_FORMAT_R32_TYPELESS, 0x20_0004, 6, full, None).unwrap_err(),
        "compressed XDXR index format"
    );
}

/// The expansion passes on hardware under the debug layer: the three dumped
/// streams decode to the reference indices (stream at a 2-byte offset,
/// vertices as UNORM16), a corrupted stream fails closed per triangle, and
/// the plain-index clamp makes its out-of-range triangle degenerate.
#[test]
fn dxr_typeless_expansion_on_hardware() {
    const NAME: &str = "dxr::tests::dxr_typeless_expansion_on_hardware";
    if std::env::var_os("VICTORY_TEST_ISOLATED_DXR").is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", NAME, "--nocapture"])
            .env("VICTORY_TEST_ISOLATED_DXR", "1")
            .env("VICTORY_NATIVE_RT_TYPELESS_AS_UINT", "1")
            .env("VICTORY_NATIVE_RT_DECODE", "1")
            .status()
            .unwrap();
        assert!(status.success(), "isolated expansion gate failed");
        return;
    }
    if victory_shader::emit::host::enable_debug_layer().is_err() {
        eprintln!("skipping {NAME}: debug layer unavailable");
        return;
    }
    let Ok(h) = victory_shader::emit::host::Host::new(false) else {
        eprintln!("skipping {NAME}: no hardware adapter");
        return;
    };
    let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    let ok = unsafe {
        h.device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS5,
                (&raw mut o5).cast(),
                size_of_val(&o5) as u32,
            )
            .is_ok()
    } && o5.RaytracingTier.0 >= D3D12_RAYTRACING_TIER_1_1.0;
    if !ok {
        eprintln!("skipping {NAME}: no DXR 1.1");
        return;
    }
    let (queue, adapter) = unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        (
            h.device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap(),
            factory
                .EnumAdapterByLuid(h.device.GetAdapterLuid())
                .unwrap(),
        )
    };
    let side = Sidecar::new(&h.device, &queue, Some(&adapter)).unwrap();
    const BASE: u64 = 0x10_0000;
    // Builds one typeless geometry (vertices at BASE, the stream at BASE +
    // `at`) and gives back the pass's output.
    let run = |dest: u64,
               fmt: DXGI_FORMAT,
               vfmt: DXGI_FORMAT,
               stride: u64,
               vertices: &[u8],
               vcount: u32,
               stream: &[u8],
               count: u32|
     -> Vec<u32> {
        let shift = if fmt == DXGI_FORMAT_R16_TYPELESS { 2 } else { 0 };
        let at = (vertices.len() as u64 + 16).next_multiple_of(16) + shift;
        let mut data = vertices.to_vec();
        data.resize(at as usize, 0);
        data.extend_from_slice(stream);
        data.resize(data.len().next_multiple_of(16) + 16, 0);
        let input = commands::upload(&mut side.lock().mem, &data).unwrap();
        let mut geom = triangle();
        unsafe {
            let t = &mut geom.data.triangles;
            t.vertex_buffer_va = BASE;
            t.vertex_format = vfmt.0 as u32;
            t.vertex_buffer_stride = stride;
            t.vertex_count = vcount;
            t.index_format = fmt.0 as u32;
            t.index_buffer = BASE + at;
            t.index_count = count;
        }
        let header = (stream.len() >= 12).then(|| xdxr_header(stream));
        let work = capture_build(1, &guest(dest, 1, 1, &raw const geom as u64))
            .0
            .into_iter()
            .map(|o| {
                Work::bind_with(o, |va, _| Ok((input.clone(), va - BASE)), |_| header)
            })
            .collect();
        side.execute(work);
        let out = side.lock().pending.back().unwrap().expand.clone().expect("expansion ran");
        finish(&side);
        read_patched(&side, &out, count as usize * 4)
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            .collect()
    };
    let words = |b: &[u8]| -> Vec<u32> {
        b.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect()
    };
    let unorm = |n: u32| -> Vec<u8> {
        (0..n)
            .flat_map(|i| [0u16, (i * 97 % 65536) as u16, (i * 31 % 65536) as u16, (i * 7 % 65536) as u16])
            .flat_map(u16::to_le_bytes)
            .collect()
    };
    let mut tris = 0;
    let fixtures = xdxr_fixtures();
    for (k, (stream, indices, vcount)) in fixtures.iter().enumerate() {
        let (vcount, stream, indices) = (*vcount, &stream[..], &indices[..]);
        let count = (indices.len() / 4) as u32;
        let got = run(
            0x1000 * (k as u64 + 1),
            DXGI_FORMAT_R16_TYPELESS,
            DXGI_FORMAT_R32G32_FLOAT,
            8,
            &unorm(vcount),
            vcount,
            stream,
            count,
        );
        assert_eq!(got, words(indices), "fixture {k}");
        tris += u64::from(count / 3);
    }
    // Corrupt the second: triangle 5 names cluster 7, triangle 120 (cluster
    // 1, 46 vertices) a local vertex 127.
    let (stream, indices, vcount) = (&fixtures[1].0[..], &fixtures[1].1[..], fixtures[1].2);
    let mut bad = stream.to_vec();
    let tri_at = 12 + 16 * 2;
    bad[tri_at + 4 * 5 + 2] |= 0xe0;
    bad[tri_at + 4 * 120] |= 0x7f;
    let count = (indices.len() / 4) as u32;
    let got = run(0x8000, DXGI_FORMAT_R16_TYPELESS, DXGI_FORMAT_R32G32_FLOAT, 8, &unorm(vcount), vcount, &bad, count);
    let mut want = words(indices);
    want[15..18].fill(0);
    want[360..363].fill(0);
    assert_eq!(got, want);
    tris += u64::from(count / 3);
    // The plain-index clamp (R32 streams are not decoded).
    let vb: Vec<u8> = [0f32, 0., 0., 1., 0., 0., 0., 1., 0.].into_iter().flat_map(f32::to_le_bytes).collect();
    let plain: Vec<u8> = [0u32, 1, 2, 0, 1, 7, 2, 1, 0].into_iter().flat_map(u32::to_le_bytes).collect();
    let got = run(0x9000, DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32G32B32_FLOAT, 12, &vb, 3, &plain[..], 9);
    assert_eq!(got, [0, 1, 2, 0, 0, 0, 2, 1, 0]);
    {
        let e = side.lock();
        let s = &e.stats;
        assert_eq!(
            (s.built, s.failed, s.decoded_blas, s.decoded_tris, s.decode_rejected),
            (5, 0, 4, tris, 2)
        );
        assert_eq!((s.clamped_blas, s.clamped_tris, s.clamped_degenerate), (1, 3, 1));
        assert!(!e.free_expand.is_empty(), "expansion buffer must return to the pool");
    }
    drop(side);
    unsafe { h.device.GetDeviceRemovedReason() }.unwrap();
    h.check_debug_errors().unwrap();
    eprintln!("typeless expansion on hardware: {tris} triangles decoded, 2 rejected, clamp 1 of 3, debug-layer errors 0");
}

#[test]
fn expansion_pool_is_bounded_by_count_and_bytes() {
    let mut pool: Vec<u64> = Vec::new();
    for w in [1 << 20, 2 << 20, 4 << 20, 8 << 20, 16 << 20] {
        pool_bounded(&mut pool, w, |&w| w);
    }
    // Five given back: the smallest goes.
    pool.sort();
    assert_eq!(pool, [2 << 20, 4 << 20, 8 << 20, 16 << 20]);
    // Past the bytes the largest goes, even the one just given back.
    pool_bounded(&mut pool, 512 << 20, |&w| w);
    pool.sort();
    assert_eq!(pool, [2 << 20, 4 << 20, 8 << 20, 16 << 20]);
    pool_bounded(&mut pool, 200 << 20, |&w| w);
    assert_eq!(pool.len(), 4);
    assert!(pool.iter().sum::<u64>() <= MAX_FREE_EXPAND_BYTES);
    assert!(pool.contains(&(200 << 20)));
}

/// A title that rebuilds the same dynamic BLAS at the same address every
/// frame and a TLAS over it, standing still (r162): after the first frames
/// the sidecar's own bytes stay flat, the old BLAS slices go back to the
/// slab once the GPU is past them, and only one BLAS stays named.
#[test]
fn dxr_steady_rebuilds_keep_own_memory_flat() {
    const NAME: &str = "dxr::tests::dxr_steady_rebuilds_keep_own_memory_flat";
    if std::env::var_os("VICTORY_TEST_ISOLATED_DXR").is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", NAME, "--nocapture"])
            .env("VICTORY_TEST_ISOLATED_DXR", "1")
            .status()
            .unwrap();
        assert!(status.success(), "isolated steady-state gate failed");
        return;
    }
    let Ok(h) = victory_shader::emit::host::Host::new(false) else {
        eprintln!("skipping {NAME}: no hardware adapter");
        return;
    };
    let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    let ok = unsafe {
        h.device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS5,
                (&raw mut o5).cast(),
                size_of_val(&o5) as u32,
            )
            .is_ok()
    } && o5.RaytracingTier.0 >= D3D12_RAYTRACING_TIER_1_1.0;
    if !ok {
        eprintln!("skipping {NAME}: no DXR 1.1");
        return;
    }
    let (queue, adapter) = unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        (
            h.device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap(),
            factory.EnumAdapterByLuid(h.device.GetAdapterLuid()).unwrap(),
        )
    };
    let side = Sidecar::new(&h.device, &queue, Some(&adapter)).unwrap();
    let geom = triangle();
    let blas = guest(0x1000, 1, 1, &raw const geom as u64);
    let vb: Vec<_> = [0f32, 0., 0., 1., 0., 0., 0., 1., 0.]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let vertex = commands::upload(&mut side.lock().mem, &vb).unwrap();
    let input = commands::upload(&mut side.lock().mem, &instance(0x1000)).unwrap();
    let tlas = guest(0x3000, 0, 1, 0x30_0000);
    let frame = || {
        send(&side, capture_build(1, &blas), &vertex);
        send(&side, capture_build(1, &tlas), &input);
        side.collect();
    };
    for _ in 0..32 {
        frame();
    }
    finish(&side);
    let (own, slab) = (memory::own_local(), memory::slab_bytes());
    let classes = |_: ()| {
        [Class::Slab, Class::Tlas, Class::Scratch, Class::Expand, Class::Instances, Class::Table, Class::Report, Class::Host]
            .map(memory::own)
    };
    let before = classes(());
    for _ in 0..400 {
        frame();
    }
    finish(&side);
    let e = side.lock();
    let c = e.census();
    eprintln!(
        "steady rebuilds: own {own} -> {} bytes ({before:?} -> {:?}), slab {slab} -> {}, census {c:?}, dynamic_blas={} tlas={} reused={}",
        memory::own_local(),
        classes(()),
        memory::slab_bytes(),
        e.stats.dynamic,
        e.stats.tlas,
        e.stats.tlas_reused
    );
    assert_eq!(e.stats.failed, 0);
    assert_eq!(e.stats.dynamic, 432);
    assert_eq!(memory::slab_bytes(), slab, "no new slab for rebuilds at the same address");
    // BLAS slabs, TLAS, scratch and expansion output exactly flat; the
    // bounded pools (instances, tables, reports, uploads) may still fill to
    // their bounds while in-flight counts vary.
    let after = classes(());
    assert_eq!(after[..4], before[..4], "own bytes grew in a still scene");
    assert!(memory::own_local() <= own + (16 << 20));
    assert_eq!(c.blas_entries, 1);
    assert_eq!(c.blas_retiring, 0, "old BLAS slices retire once the GPU is past them");
    assert!(memory::own(Class::Slab) >= c.blas_live && memory::own(Class::Tlas) > 0);
    drop(e);
    drop(side);
    unsafe { h.device.GetDeviceRemovedReason() }.unwrap();
}

/// The lookup a translated shader does for a committed hit, as HLSL (the
/// reference in tools/rtx4090/DXR-PORT.md, "Hit normals"), in a kernel that
/// traces `count` rays (32 bytes each: origin, direction) and writes per ray
/// hit, InstanceIndex, GeometryIndex, PrimitiveIndex, the packed word and the
/// unpacked normal.
const HIT_NORMAL_KERNEL: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), SRV(t1), SRV(t2), SRV(t3), UAV(u0)"
cbuffer P : register(b0) { uint count; uint heap_slot; };
RaytracingAccelerationStructure tlas : register(t0);
ByteAddressBuffer rays : register(t1);
ByteAddressBuffer hit_tables : register(t2);   // SLOT_HIT_TABLES
ByteAddressBuffer hit_normals : register(t3);  // SLOT_HIT_NORMALS
RWByteAddressBuffer result : register(u0);

static const uint HIT_NORMAL_NONE = 0xffffffffu;

uint hit_normal_word(uint slot, uint instance, uint geometry, uint primitive) {
    uint table = hit_tables.Load(slot * 4u);
    if (table == HIT_NORMAL_NONE) return HIT_NORMAL_NONE;
    uint slice = hit_normals.Load((table + instance) * 4u);
    if (slice == HIT_NORMAL_NONE) return HIT_NORMAL_NONE;
    uint first = hit_normals.Load((slice + geometry) * 4u);
    if (first == HIT_NORMAL_NONE) return HIT_NORMAL_NONE;
    return hit_normals.Load((slice + first + primitive) * 4u);
}

float3 hit_normal_unpack(uint word) {
    float2 e = float2(word & 0xffffu, word >> 16u) / 32767.0 - 1.0;
    float3 n = float3(e, 1.0 - abs(e.x) - abs(e.y));
    if (n.z < 0.0) {
        n.xy = (1.0 - abs(n.yx)) * float2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
    }
    return normalize(n);
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= count) return;
    RayDesc r;
    r.Origin = asfloat(rays.Load3(i * 32u));
    r.TMin = 0.0;
    r.Direction = asfloat(rays.Load3(i * 32u + 16u));
    r.TMax = 1000.0;
    RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(tlas, RAY_FLAG_NONE, 0xffu, r);
    q.Proceed();
    uint4 a = uint4(0u, 0u, 0u, 0u);
    uint4 b = uint4(0u, 0u, 0u, 0u);
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        a = uint4(1u, q.CommittedInstanceIndex(), q.CommittedGeometryIndex(), q.CommittedPrimitiveIndex());
        uint w = hit_normal_word(heap_slot, a.y, a.z, a.w);
        float3 n = float3(0.0, 0.0, 0.0);
        if (w != HIT_NORMAL_NONE) n = hit_normal_unpack(w);
        b = uint4(w, asuint(n));
    }
    result.Store4(i * 32u, a);
    result.Store4(i * 32u + 16u, b);
}
"#;

/// `normal.hlsl`'s unpacking.
fn unpack_normal(word: u32) -> [f64; 3] {
    let e = [f64::from(word & 0xffff) / 32767.0 - 1.0, f64::from(word >> 16) / 32767.0 - 1.0];
    let mut n = [e[0], e[1], 1.0 - e[0].abs() - e[1].abs()];
    if n[2] < 0.0 {
        let (x, y) = (n[0], n[1]);
        n[0] = (1.0 - y.abs()) * if x >= 0.0 { 1.0 } else { -1.0 };
        n[1] = (1.0 - x.abs()) * if y >= 0.0 { 1.0 } else { -1.0 };
    }
    let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    n.map(|c| c / l)
}

type Tri = [[f32; 3]; 3];

/// normalize(cross(v1 - v0, v2 - v0)) and the cross product's length.
fn reference_normal(t: &Tri) -> Option<([f64; 3], f64)> {
    let p = t.map(|v| v.map(f64::from));
    let a: [f64; 3] = std::array::from_fn(|i| p[1][i] - p[0][i]);
    let b: [f64; 3] = std::array::from_fn(|i| p[2][i] - p[0][i]);
    let n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    (l > 0.0).then(|| (n.map(|c| c / l), l))
}

/// `word` is `t`'s normal to the packing's precision (the pass computes in
/// floats: a sliver's cross product carries their rounding).
fn assert_normal(word: u32, t: &Tri, what: &str) {
    match reference_normal(t) {
        None => assert_eq!(word, normals::NONE, "{what}: a degenerate triangle has no normal"),
        Some((want, area)) => {
            assert_ne!(word, normals::NONE, "{what}: no normal");
            let got = unpack_normal(word);
            let off = (0..3).map(|i| (got[i] - want[i]).powi(2)).sum::<f64>().sqrt();
            assert!(off < 1e-4 + 4e-7 / area, "{what}: {got:?} for {want:?} (off {off:e}, cross {area:e})");
        }
    }
}

fn read_words(side: &Sidecar, src: &ID3D12Resource, word: u32, words: u32) -> Vec<u32> {
    let mut e = side.lock();
    let len = u64::from(words) * 4;
    let dst = e
        .mem
        .buffer(len, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE, memory::Class::Report)
        .unwrap();
    // Separate Execute on the same queue: the buffer has decayed to COMMON.
    unsafe {
        let alloc: ID3D12CommandAllocator = e.mem.dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList =
            e.mem.dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        list.CopyBufferRegion(&dst, 0, src, u64::from(word) * 4, len);
        list.Close().unwrap();
        e.queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        let n = e.next;
        e.next += 1;
        e.queue.Signal(&e.fence, n).unwrap();
        e.wait(n).unwrap();
    }
    commands::read_bytes(&dst, len as usize)
        .unwrap()
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

/// `VICTORY_NATIVE_RT_NORMALS=1` on the card: every BLAS's slice against a
/// CPU reference (float3 with R16 indices and a padded stride; the
/// compressed stream through `decode.hlsl` with UNORM16 vertices; two
/// geometries, SNORM16 unindexed and float3 with R32 indices and a
/// transform, and a box geometry that fails closed), a TLAS of five
/// instances out of order (one BLAS twice, one missing), rays through a
/// RayQuery kernel doing the documented lookup, a rebuild that changes the
/// normals under an in-place TLAS, a compacted copy sharing its slice, a
/// slice given back and taken again, and what the pass costs.
#[test]
fn dxr_hit_normals_on_hardware() {
    const NAME: &str = "dxr::tests::dxr_hit_normals_on_hardware";
    if std::env::var_os("VICTORY_TEST_ISOLATED_DXR").is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", NAME, "--nocapture"])
            .env("VICTORY_TEST_ISOLATED_DXR", "1")
            .env("VICTORY_NATIVE_RT", "1")
            .env("VICTORY_NATIVE_RT_NORMALS", "1")
            .env("VICTORY_NATIVE_RT_NORMALS_MB", "64")
            .env("VICTORY_NATIVE_RT_DECODE", "1")
            .env_remove("VICTORY_NATIVE_RT_REFIT")
            .env_remove("VICTORY_DXR_STRICT_TLAS")
            .status()
            .unwrap();
        assert!(status.success(), "isolated hit normal gate failed");
        return;
    }
    if victory_shader::emit::host::enable_debug_layer().is_err() {
        eprintln!("skipping {NAME}: debug layer unavailable");
        return;
    }
    let Ok(h) = victory_shader::emit::host::Host::new(false) else {
        eprintln!("skipping {NAME}: no hardware adapter");
        return;
    };
    let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    let ok = unsafe {
        h.device
            .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, (&raw mut o5).cast(), size_of_val(&o5) as u32)
            .is_ok()
    } && o5.RaytracingTier.0 >= D3D12_RAYTRACING_TIER_1_1.0;
    if !ok {
        eprintln!("skipping {NAME}: no DXR 1.1");
        return;
    }
    let (queue, adapter) = unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        (
            h.device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .unwrap(),
            factory.EnumAdapterByLuid(h.device.GetAdapterLuid()).unwrap(),
        )
    };
    let side = Sidecar::new(&h.device, &queue, Some(&adapter)).unwrap();
    assert!(side.hit_normals().is_some(), "the pool is on");
    let own_start = memory::own(memory::Class::Normals);
    assert!(own_start >= 64 << 20, "the pool is counted in the sidecar's own bytes");
    const BASE: u64 = 0x10_0000;
    const NONE: u32 = normals::NONE;
    let floats = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
    // Builds a BLAS at `dest` of `geoms` reading `data` (title address BASE).
    let build = |dest: u64, geoms: &[GuestGeometryDesc], data: &[u8], header: Option<[u32; 3]>| {
        let mut data = data.to_vec();
        data.resize(data.len().next_multiple_of(16) + 16, 0);
        let input = commands::upload(&mut side.lock().mem, &data).unwrap();
        let work = capture_build(1, &guest(dest, 1, geoms.len() as u32, geoms.as_ptr() as u64))
            .0
            .into_iter()
            .map(|o| Work::bind_with(o, |va, _| Ok((input.clone(), va - BASE)), |_| header))
            .collect();
        side.execute(work);
    };
    let tri_geom = |vfmt: DXGI_FORMAT, stride: u64, vertices: u32, va: u64| {
        let mut g = triangle();
        // SAFETY: the triangle member.
        unsafe {
            let t = &mut g.data.triangles;
            t.vertex_format = vfmt.0 as u32;
            t.vertex_buffer_stride = stride;
            t.vertex_count = vertices;
            t.vertex_buffer_va = va;
        }
        g
    };

    // A: float3 in 16-byte records, R16 indices; four tilted triangles, one
    // to a quadrant of the unit square, indexed last triangle first.
    let blas_a = |flip: bool| -> (Vec<Tri>, Vec<GuestGeometryDesc>, Vec<u8>) {
        let mut tris = Vec::new();
        for k in 0..4u32 {
            let (x, y) = ((k % 2) as f32 * 0.5, (k / 2) as f32 * 0.5);
            let z = [0.1 * k as f32, 0.3 + 0.07 * k as f32, 0.6 - 0.11 * k as f32];
            let mut t = [[x, y, z[0]], [x + 0.5, y, z[1]], [x, y + 0.5, z[2]]];
            if flip {
                t.swap(1, 2);
            }
            tris.push(t);
        }
        let mut data = Vec::new();
        for t in &tris {
            for v in t {
                data.extend(floats(v));
                data.extend(floats(&[7.5]));
            }
        }
        let ib = data.len() as u64 + 2;
        data.extend([0u8; 2]);
        // Triangle k of the build is triangle 3 - k of the vertex stream.
        let order: Vec<u16> = (0..4u16).rev().flat_map(|k| [3 * k, 3 * k + 1, 3 * k + 2]).collect();
        data.extend(order.iter().flat_map(|i| i.to_le_bytes()));
        tris.reverse();
        let mut g = tri_geom(DXGI_FORMAT_R32G32B32_FLOAT, 16, 12, BASE);
        // SAFETY: the triangle member.
        unsafe {
            let t = &mut g.data.triangles;
            t.index_format = DXGI_FORMAT_R16_UINT.0 as u32;
            t.index_buffer = BASE + ib;
            t.index_count = 12;
        }
        (tris, vec![g], data)
    };
    // B: the compressed stream (decoded on the card) over UNORM16 vertices.
    let (stream, indices, vcount) = xdxr_fixtures().pop().unwrap();
    let mut seed = 0x9e37_79b9u32;
    let mut word = move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 12) as u16
    };
    let b_words: Vec<[u16; 4]> = (0..vcount).map(|_| [0x1234, word(), word(), word()]).collect();
    let b_tris: Vec<Tri> = indices
        .chunks_exact(12)
        .map(|t| {
            std::array::from_fn(|k| {
                let i = u32::from_le_bytes(t[4 * k..4 * k + 4].try_into().unwrap()) as usize;
                std::array::from_fn(|c| f32::from(b_words[i][c + 1]) / 65535.0)
            })
        })
        .collect();
    let (b_geoms, b_data) = {
        let mut data: Vec<u8> = b_words.iter().flatten().flat_map(|w| w.to_le_bytes()).collect();
        let at = (data.len() as u64 + 16).next_multiple_of(16) + 2;
        data.resize(at as usize, 0);
        data.extend_from_slice(&stream);
        let mut g = tri_geom(DXGI_FORMAT_R32G32_FLOAT, 8, vcount, BASE);
        // SAFETY: the triangle member.
        unsafe {
            let t = &mut g.data.triangles;
            t.index_format = DXGI_FORMAT_R16_TYPELESS.0 as u32;
            t.index_buffer = BASE + at;
            t.index_count = (indices.len() / 4) as u32;
        }
        (vec![g], data)
    };
    // C: SNORM16 unindexed (y < 0.5), float3 with R32 indices and a transform
    // (y > 0.5 after it). D: a box (no triangles: its geometry fails closed).
    let (c_tris, c_geoms, c_data, d_geoms) = {
        let s: [[i16; 3]; 6] = [
            [0, 0, 3000],
            [16000, 0, 9000],
            [0, 16000, 20000],
            [16500, 0, 30000],
            [32767, 0, 12000],
            [32767, 16000, -4000],
        ];
        let mut data: Vec<u8> = s.iter().flat_map(|v| [v[0], v[1], v[2], 0x7abc]).flat_map(i16::to_le_bytes).collect();
        let g0: Vec<Tri> =
            s.chunks_exact(3).map(|t| std::array::from_fn(|k| t[k].map(|c| (f32::from(c) / 32767.0).max(-1.0)))).collect();
        data.resize(64, 0);
        let boxes = data.len() as u64;
        data.extend(floats(&[0.0, 0.0, 50.0, 1.0, 1.0, 51.0]));
        data.resize(96, 0);
        let xf_at = data.len() as u64;
        let xf: [f32; 12] = [0.5, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.55, 0.3, 0.0, 2.0, 0.1];
        data.extend(floats(&xf));
        let vb_at = data.len() as u64;
        let v: [[f32; 3]; 4] = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.1], [0.0, 1.6, 0.2], [2.0, 1.6, -0.1]];
        data.extend(v.iter().flat_map(|p| floats(p)));
        let ib_at = data.len() as u64;
        let idx: [u32; 9] = [2, 1, 3, 0, 1, 2, 1, 1, 3];
        data.extend(idx.iter().flat_map(|i| i.to_le_bytes()));
        let moved = |p: [f32; 3]| -> [f32; 3] {
            std::array::from_fn(|r| xf[4 * r] * p[0] + xf[4 * r + 1] * p[1] + xf[4 * r + 2] * p[2] + xf[4 * r + 3])
        };
        let g2: Vec<Tri> = idx.chunks_exact(3).map(|t| std::array::from_fn(|k| moved(v[t[k] as usize]))).collect();
        let mut tri2 = tri_geom(DXGI_FORMAT_R32G32B32_FLOAT, 12, 4, BASE + vb_at);
        // SAFETY: the triangle member.
        unsafe {
            let t = &mut tri2.data.triangles;
            t.transform3x4 = BASE + xf_at;
            t.index_format = DXGI_FORMAT_R32_UINT.0 as u32;
            t.index_buffer = BASE + ib_at;
            t.index_count = 9;
        }
        let aabb = GuestGeometryDesc {
            kind: 1,
            flags: 1,
            data: GuestGeometryUnion {
                aabbs: abi::GuestGeometryAabbsDesc { aabb_count: 1, aabbs_va: BASE + boxes, aabbs_stride: 24 },
            },
        };
        (
            vec![Some(g0), Some(g2)],
            vec![tri_geom(DXGI_FORMAT_R16G16B16A16_SNORM, 8, 6, BASE), tri2],
            data,
            vec![aabb],
        )
    };
    let (a_tris, a_geoms, a_data) = blas_a(false);
    const A: u64 = 0x1000;
    const B: u64 = 0x2000;
    const C: u64 = 0x3000;
    const D: u64 = 0x6000;
    build(A, &a_geoms, &a_data, None);
    build(B, &b_geoms, &b_data, Some(xdxr_header(&stream)));
    build(C, &c_geoms, &c_data, None);
    build(D, &d_geoms, &c_data, None);

    // The TLAS: C, A, a BLAS that is not there, B, A again; instance k at x = 2k.
    const TOP: u64 = 0x9000;
    let order = [C, A, 0x7700, B, A];
    let inst_bytes: Vec<u8> = order
        .iter()
        .enumerate()
        .flat_map(|(k, &blas)| {
            let mut i = instance(blas);
            i[12..16].copy_from_slice(&(2.0 * k as f32).to_le_bytes());
            i[51] = 0xff;
            i
        })
        .collect();
    let instances = commands::upload(&mut side.lock().mem, &inst_bytes).unwrap();
    let build_top = || send(&side, capture_build(1, &guest(TOP, 0, order.len() as u32, 0x30_0000)), &instances);
    build_top();
    finish(&side);
    let top = side.srv(TOP).expect("complete TLAS");
    let pool = side.hit_normals().unwrap().0.clone();
    let slice_of = |key: u64| -> (u32, u32) {
        let e = side.lock();
        let s = e.entries[&key].normals.as_ref().expect("a slice");
        (s.at, s.len)
    };
    // Every slice whole, against the reference.
    let check_slice = |key: u64, geoms: &[Option<&[Tri]>], what: &str| {
        let (at, len) = slice_of(key);
        let words = read_words(&side, &pool, at, len);
        let mut first = geoms.len() as u32;
        for (g, tris) in geoms.iter().enumerate() {
            match tris {
                None => assert_eq!(words[g], NONE, "{what}: geometry {g} fails closed"),
                Some(tris) => {
                    assert_eq!(words[g], first, "{what}: geometry {g}'s first triangle");
                    for (k, t) in tris.iter().enumerate() {
                        assert_normal(words[first as usize + k], t, &format!("{what} geometry {g} triangle {k}"));
                    }
                    first += tris.len() as u32;
                }
            }
        }
        assert_eq!(first, len, "{what}: the slice's length");
    };
    let c_refs: Vec<Option<&[Tri]>> = c_tris.iter().map(|g| g.as_deref()).collect();
    check_slice(A, &[Some(&a_tris)], "A");
    check_slice(B, &[Some(&b_tris)], "B");
    check_slice(C, &c_refs, "C");
    assert_eq!(read_words(&side, &pool, slice_of(C).0 + 2 + 2 + 2, 1), [NONE], "C: the repeated index has no normal");
    check_slice(D, &[None], "D");
    // The instance table: named by the TLAS's buffer, a dword an instance.
    let table = normals::table_of(&top);
    let table_len = {
        let e = side.lock();
        let t = e.entries[&TOP].normals.as_ref().expect("an instance table");
        assert_eq!(t.at, table);
        t.len
    };
    assert_eq!(table_len, 1024);
    assert_eq!(normals::table_of(&side.srv(0).unwrap()), NONE, "the empty TLAS has no table");
    let want_table = |keys: [u64; 5]| keys.map(|k| if k == 0x7700 { NONE } else { slice_of(k).0 });
    assert_eq!(read_words(&side, &pool, table, 5), want_table(order));
    assert_eq!(side.lock().stats.missing_blas, 1);

    // The kernel: what a view heap's table of instance tables holds for a
    // slot is what `HostHeap::write_hit_table` writes (`table_of`).
    const SLOT: u32 = 5;
    let mut dir = [NONE; 16];
    dir[SLOT as usize] = normals::table_of(&top);
    let dir_bytes: Vec<u8> = dir.iter().flat_map(|w| w.to_le_bytes()).collect();
    let dir_buf = commands::upload(&mut side.lock().mem, &dir_bytes).unwrap();
    let kernel = victory_shader::emit::validator::Validator::default_path()
        .map(|p| p.with_file_name("dxc.exe"))
        .filter(|p| p.exists())
        .map(|dxc| {
            let dir = std::env::temp_dir().join(format!("victory-hit-normals-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let (src, out) = (dir.join("kernel.hlsl"), dir.join("kernel.dxil"));
            std::fs::write(&src, HIT_NORMAL_KERNEL).unwrap();
            let status = std::process::Command::new(dxc)
                .args(["-nologo", "-T", "cs_6_6", "-E", "main", "-Fo"])
                .arg(&out)
                .arg(&src)
                .status()
                .unwrap();
            assert!(status.success(), "dxc failed for the hit normal kernel");
            let code = std::fs::read(out).unwrap();
            let _ = std::fs::remove_dir_all(dir);
            // SAFETY: embedded root signature, bytecode lives through PSO creation.
            unsafe {
                let root: ID3D12RootSignature = h.device.CreateRootSignature(0, &code).unwrap();
                let pso: ID3D12PipelineState = h
                    .device
                    .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                        ..Default::default()
                    })
                    .unwrap();
                (root, pso)
            }
        });
    // 8 x 8 rays down each instance's unit square.
    let rays: Vec<f32> = (0..order.len())
        .flat_map(|k| (0..64).map(move |i| (k, i)))
        .flat_map(|(k, i)| {
            let (x, y) = (((i % 8) as f32 + 0.3) / 8.0, ((i / 8) as f32 + 0.3) / 8.0);
            [2.0 * k as f32 + x, y, 20.0, 0.0, 0.0, 0.0, -1.0, 0.0]
        })
        .collect();
    let ray_count = (rays.len() / 8) as u32;
    let ray_buf = commands::upload(&mut side.lock().mem, &floats(&rays)).unwrap();
    let trace = |slot: u32| -> Vec<[u32; 8]> {
        let Some((root, pso)) = &kernel else { return Vec::new() };
        let bytes = u64::from(ray_count) * 32;
        let out = side
            .lock()
            .mem
            .buffer(
                bytes,
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                memory::Class::Report,
            )
            .unwrap();
        // SAFETY: a list of our own on the sidecar's queue; all it binds lives past the wait.
        unsafe {
            let mut e = side.lock();
            let alloc: ID3D12CommandAllocator = h.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList4 =
                h.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            list.ResourceBarrier(&[crate::host::transition(
                &out,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
            list.SetPipelineState(pso);
            list.SetComputeRootSignature(root);
            list.SetComputeRoot32BitConstants(0, 2, [ray_count, slot].as_ptr().cast(), 0);
            list.SetComputeRootShaderResourceView(1, top.GetGPUVirtualAddress());
            list.SetComputeRootShaderResourceView(2, ray_buf.GetGPUVirtualAddress());
            list.SetComputeRootShaderResourceView(3, dir_buf.GetGPUVirtualAddress());
            // (the pool: as a draw binds it, by address, in no state of its own)
            list.SetComputeRootShaderResourceView(4, pool.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(5, out.GetGPUVirtualAddress());
            list.Dispatch(ray_count.div_ceil(64), 1, 1);
            list.ResourceBarrier(&[crate::host::transition(
                &out,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
            list.Close().unwrap();
            e.queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            let n = e.next;
            e.next += 1;
            e.queue.Signal(&e.fence, n).unwrap();
            e.wait(n).unwrap();
        }
        read_words(&side, &out, 0, ray_count * 8).chunks_exact(8).map(|w| w.try_into().unwrap()).collect()
    };
    // Checks every ray's looked-up normal against the reference for the hit
    // it reports; gives the hits by instance.
    let check_rays = |a: &[Tri], what: &str| -> [u32; 5] {
        let mut hits = [0u32; 5];
        for (r, w) in trace(SLOT).iter().enumerate() {
            let k = r / 64;
            if w[0] == 0 {
                continue;
            }
            assert_eq!(w[1] as usize, k, "{what}: ray {r} hits its own instance");
            hits[k] += 1;
            let (geometry, primitive) = (w[2] as usize, w[3] as usize);
            let t = match order[k] {
                A => &a[primitive],
                B => &b_tris[primitive],
                _ => &c_tris[geometry].as_ref().expect("a triangle geometry")[primitive],
            };
            assert_normal(w[4], t, &format!("{what} ray {r} (instance {k}, geometry {geometry}, primitive {primitive})"));
            let unpacked = unpack_normal(w[4]);
            for c in 0..3 {
                let got = f64::from(f32::from_bits(w[5 + c]));
                assert!((got - unpacked[c]).abs() < 1e-5, "{what} ray {r}: the kernel's unpacking");
            }
        }
        hits
    };
    let mut traced = 0;
    if kernel.is_some() {
        let hits = check_rays(&a_tris, "first build");
        assert!(hits[0] >= 8 && hits[1] >= 12 && hits[3] >= 16 && hits[4] == hits[1], "rays hit: {hits:?}");
        assert_eq!(hits[2], 0, "the missing instance is not hit");
        traced += hits.iter().sum::<u32>();
        // A slot whose TLAS has no table: hits, and no normal.
        let none = trace(SLOT + 1);
        assert_eq!(none.iter().filter(|w| w[0] == 1).count() as u32, hits.iter().sum::<u32>());
        assert!(none.iter().all(|w| w[0] == 0 || w[4] == NONE));
    } else {
        eprintln!("{NAME}: no PC dxc.exe, rays not traced (slices and tables are still checked)");
    }

    // The translator's own code for the lookup (`rayquery_lift/normal.rs`, what the lifted
    // reflection traces run): per hit two synthetic vertices `Pi`, `Pj` beside `Pk` = 0,
    // from which the title's arithmetic has to give the triangle's normal back.
    let emitted = |slot: u32, negate: bool| -> Vec<[u32; 10]> {
        let shader = victory_shader::emit::rt_replay::hit_normal_shader(negate).unwrap();
        assert!(shader.root_srvs.contains(&victory_shader::emit::SLOT_HIT_NORMALS));
        assert!(shader.root_srvs.contains(&victory_shader::emit::SLOT_HIT_TABLES));
        let (root, pso) = h.compute_pipeline(&shader).unwrap();
        let mut bindings: Vec<_> =
            shader.root_srvs.iter().map(|&s| (s, false)).chain(shader.root_uavs.iter().map(|&s| (s, true))).collect();
        bindings.sort_unstable();
        let mut words = vec![ray_count, slot, 0, 0];
        for r in rays.chunks_exact(8) {
            words.extend([r[0], r[1], r[2], 0.0, r[4], r[5], r[6], 1000.0].map(f32::to_bits));
            words.extend([0xff, 0, 0, 0]);
        }
        let packed: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        let ray_buf = commands::upload(&mut side.lock().mem, &packed).unwrap();
        let bytes = u64::from(ray_count) * 40;
        let out = side
            .lock()
            .mem
            .buffer(
                bytes,
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                memory::Class::Report,
            )
            .unwrap();
        // SAFETY: a list of our own on the sidecar's queue; all it binds lives past the wait.
        unsafe {
            let mut e = side.lock();
            let alloc: ID3D12CommandAllocator = h.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList4 =
                h.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            let heaps = [D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER].map(|ty| {
                Some(
                    h.device
                        .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                            Type: ty,
                            NumDescriptors: 1,
                            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                            NodeMask: 0,
                        })
                        .unwrap(),
                )
            });
            list.ResourceBarrier(&[crate::host::transition(
                &out,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
            list.SetDescriptorHeaps(&heaps);
            list.SetPipelineState(&pso);
            list.SetComputeRootSignature(&root);
            list.SetComputeRoot32BitConstant(0, 0, 0);
            for (i, &binding) in bindings.iter().enumerate() {
                let i = i as u32 + 1;
                match binding {
                    (0, true) => list.SetComputeRootUnorderedAccessView(i, out.GetGPUVirtualAddress()),
                    (0, false) => list.SetComputeRootShaderResourceView(i, ray_buf.GetGPUVirtualAddress()),
                    (victory_shader::emit::SLOT_TLAS_0, false) => {
                        list.SetComputeRootShaderResourceView(i, top.GetGPUVirtualAddress())
                    }
                    (victory_shader::emit::SLOT_HIT_TABLES, false) => {
                        list.SetComputeRootShaderResourceView(i, dir_buf.GetGPUVirtualAddress())
                    }
                    (victory_shader::emit::SLOT_HIT_NORMALS, false) => {
                        list.SetComputeRootShaderResourceView(i, pool.GetGPUVirtualAddress())
                    }
                    _ => panic!("unexpected binding of the emitted kernel"),
                }
            }
            list.Dispatch(ray_count.div_ceil(victory_shader::emit::rt_replay::GROUP_SIZE), 1, 1);
            list.ResourceBarrier(&[crate::host::transition(
                &out,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
            list.Close().unwrap();
            e.queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            let n = e.next;
            e.next += 1;
            e.queue.Signal(&e.fence, n).unwrap();
            e.wait(n).unwrap();
        }
        read_words(&side, &out, 0, ray_count * 10).chunks_exact(10).map(|w| w.try_into().unwrap()).collect()
    };
    // The title's arithmetic, in the console's single precision.
    let titles_normal = |w: &[u32; 10]| -> [f32; 3] {
        let (pi, pj, pk) = ([1, 2, 3].map(|i| f32::from_bits(w[i])), [4, 5, 6].map(|i| f32::from_bits(w[i])), [0.0f32; 3]);
        let unit = |v: [f32; 3]| {
            let r = 1.0 / (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            v.map(|c| c * r)
        };
        let (a, b) = (unit(std::array::from_fn(|c| pi[c] - pk[c])), unit(std::array::from_fn(|c| pj[c] - pk[c])));
        unit([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])
    };
    let mut synthetic = 0;
    for negate in [false, true] {
        for (r, w) in emitted(SLOT, negate).iter().enumerate() {
            let k = r / 64;
            if w[0] == 0 {
                continue;
            }
            assert_eq!(w[7] as usize, k, "emitted kernel: ray {r} hits its own instance");
            let (geometry, primitive) = (w[8] as usize, w[9] as usize);
            let t = match order[k] {
                A => &a_tris[primitive],
                B => &b_tris[primitive],
                _ => &c_tris[geometry].as_ref().expect("a triangle geometry")[primitive],
            };
            let Some((want, area)) = reference_normal(t) else {
                assert!(w[1..7].iter().all(|&x| x == 0), "emitted kernel: ray {r}: zero vertices for no normal");
                continue;
            };
            let got = titles_normal(w);
            // DXR's front face (clockwise, no instance flag): the stored normal, by the
            // vertex order, is toward the ray's origin (the rays go down -z in object space).
            if want[2].abs() > 1e-3 {
                assert_eq!(w[0] & 2 != 0, want[2] > 0.0, "emitted kernel ray {r}: front face and the normal's side");
            }
            let sign = if negate { -1.0 } else { 1.0 };
            let off = (0..3).map(|i| (f64::from(got[i]) - sign * want[i]).powi(2)).sum::<f64>().sqrt();
            assert!(off < 1.2e-4 + 4e-7 / area, "emitted kernel (negate {negate}) ray {r}: {got:?} for {want:?} (off {off:e})");
            synthetic += 1;
        }
    }
    assert!(synthetic >= 2 * 36, "emitted kernel: {synthetic} normals checked");
    // A slot whose TLAS has no table: hits, and three zero vertices.
    let none = emitted(SLOT + 1, false);
    assert!(none.iter().any(|w| w[0] & 1 == 1) && none.iter().all(|w| w[1..7].iter().all(|&x| x == 0)));
    eprintln!("{NAME}: {synthetic} normals from the translator's lookup and basis");

    // The dynamic path: A rebuilt with its triangles wound the other way, the
    // TLAS rebuilt in place (same buffer, same table); the normals turn over.
    let old_a = slice_of(A);
    let (a2_tris, a2_geoms, a2_data) = blas_a(true);
    build(A, &a2_geoms, &a2_data, None);
    build_top();
    finish(&side);
    assert_eq!(side.srv(TOP).as_ref(), Some(&top), "the TLAS is rebuilt in place");
    assert_eq!(side.lock().stats.tlas_reused, 1);
    assert_eq!(normals::table_of(&top), table, "and keeps its instance table");
    let new_a = slice_of(A);
    assert_ne!(new_a.0, old_a.0, "a rebuilt BLAS has a new slice while the old one can be read");
    check_slice(A, &[Some(&a2_tris)], "A rebuilt");
    assert_eq!(read_words(&side, &pool, table, 5), want_table(order));
    for (old, new) in a_tris.iter().zip(&a2_tris) {
        let (o, n) = (reference_normal(old).unwrap().0, reference_normal(new).unwrap().0);
        assert!((0..3).all(|i| (o[i] + n[i]).abs() < 1e-9));
    }
    if kernel.is_some() {
        let hits = check_rays(&a2_tris, "after the rebuild");
        assert!(hits[1] >= 12 && hits[4] == hits[1]);
        traced += hits.iter().sum::<u32>();
    }
    // The old slice went back with the old BLAS (the TLAS's pins were swapped
    // when the rebuild completed): the next BLAS of that size takes it.
    let live = |side: &Sidecar| side.lock().normals.as_ref().unwrap().0.counts();
    let b_len = 1 + b_tris.len() as u64;
    let c_len = 2 + 2 + 3;
    assert_eq!(live(&side).1, (1 + 4) + b_len + c_len + 1 + 1024, "live dwords: A, B, C, D and the table");
    assert_eq!(live(&side).0, 4 + b_tris.len() as u64 + 5, "live triangles");
    build(0x4000, &a_geoms, &a_data, None);
    finish(&side);
    assert_eq!(slice_of(0x4000), old_a, "a freed slice is taken again");
    check_slice(0x4000, &[Some(&a_tris)], "the BLAS in the reused slice");
    check_slice(A, &[Some(&a2_tris)], "A beside it");

    // A compacted copy shares its source's slice.
    send(&side, Captured::copy(0x5000, B, 1), &instances);
    finish(&side);
    {
        let e = side.lock();
        let (src, copy) = (&e.entries[&B], &e.entries[&0x5000]);
        assert!(copy.compacted && Arc::ptr_eq(src.normals.as_ref().unwrap(), copy.normals.as_ref().unwrap()));
    }
    let (_, _, passes, closed, refused) = live(&side);
    assert_eq!((closed, refused), (1, 0), "one geometry (the boxes) without normals, nothing refused");
    // (A, B, C, D: 1 + 1 + 2 + 1 dispatches; A again twice)
    assert_eq!(passes, 7);
    assert_eq!(memory::own(memory::Class::Normals), own_start, "the pool does not grow");

    // What the pass costs: a million triangles, sixteen times in one list.
    let cost = |name: &str, format: DXGI_FORMAT, stride: u64, indexed: bool| -> f64 {
        const TRIS: u32 = 1_000_000;
        let vertices = if indexed { TRIS / 2 + 2 } else { 3 * TRIS };
        let mut seed = 0x1234_5678u32;
        let mut data = vec![0u8; (u64::from(vertices) * stride + 16) as usize];
        for b in data.chunks_exact_mut(4) {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            // (floats in [1, 2), any bits for the normalized formats)
            let w = if format == DXGI_FORMAT_R32G32B32_FLOAT { 0x3f80_0000 | seed >> 9 } else { seed };
            b.copy_from_slice(&w.to_le_bytes());
        }
        let vb = commands::upload(&mut side.lock().mem, &data).unwrap();
        let ib = indexed.then(|| {
            let idx: Vec<u8> = (0..TRIS).flat_map(|t| [t / 2, t / 2 + 1, t / 2 + 2]).flat_map(u32::to_le_bytes).collect();
            commands::upload(&mut side.lock().mem, &idx).unwrap()
        });
        // SAFETY: live buffers of the sizes the geometry names.
        let geom = unsafe {
            D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                        Transform3x4: 0,
                        IndexFormat: if indexed { DXGI_FORMAT_R32_UINT } else { DXGI_FORMAT_UNKNOWN },
                        VertexFormat: format,
                        IndexCount: if indexed { 3 * TRIS } else { 0 },
                        VertexCount: vertices,
                        IndexBuffer: ib.as_ref().map_or(0, |b| b.GetGPUVirtualAddress()),
                        VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                            StartAddress: vb.GetGPUVirtualAddress(),
                            StrideInBytes: stride,
                        },
                    },
                },
            }
        };
        let mut e = side.lock();
        let (slice, sources) = e.normals.as_mut().unwrap().0.blas(&[geom]).expect("room for a million");
        let mut best = f64::MAX;
        let mut best_gpu = f64::MAX;
        let stamps = e
            .mem
            .buffer(16, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE, memory::Class::Report)
            .unwrap();
        for _ in 0..3 {
            // SAFETY: a list of our own on the sidecar's queue, waited for.
            let ms = unsafe {
                let alloc: ID3D12CommandAllocator = h.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
                let list: ID3D12GraphicsCommandList4 =
                    h.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
                let mut heap: Option<ID3D12QueryHeap> = None;
                h.device
                    .CreateQueryHeap(
                        &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2, NodeMask: 0 },
                        &mut heap,
                    )
                    .unwrap();
                let heap = heap.unwrap();
                let n = &mut e.normals.as_mut().unwrap().0;
                n.open(&list);
                list.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                for _ in 0..16 {
                    n.record(&list, &[geom], &sources, &slice);
                }
                normals::Normals::close(&n.pool, &list);
                list.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                list.ResolveQueryData(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &stamps, 0);
                list.Close().unwrap();
                let at = e.next;
                e.next += 1;
                let start = std::time::Instant::now();
                e.queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                e.queue.Signal(&e.fence, at).unwrap();
                e.wait(at).unwrap();
                let ms = start.elapsed().as_secs_f64() * 1000.0 / 16.0;
                let t = commands::read_bytes(&stamps, 16).unwrap();
                let ticks = u64::from_le_bytes(t[8..].try_into().unwrap()) - u64::from_le_bytes(t[..8].try_into().unwrap());
                best_gpu = best_gpu.min(ticks as f64 * 1000.0 / e.frequency as f64 / 16.0);
                ms
            };
            best = best.min(ms);
        }
        drop(e);
        // (and it wrote normals: the first and the last triangle's)
        let words = read_words(&side, &pool, slice.at, slice.len);
        assert_eq!(words[0], 1);
        assert!(words[1] != NONE && words[TRIS as usize] != NONE);
        // (every thousandth triangle against the reference: the passes ran whole)
        if format == DXGI_FORMAT_R32G32B32_FLOAT {
            let f = |i: u32| -> [f32; 3] {
                std::array::from_fn(|c| {
                    let at = (u64::from(i) * stride) as usize + 4 * c;
                    f32::from_le_bytes(data[at..at + 4].try_into().unwrap())
                })
            };
            for t in (0..TRIS).step_by(1000).chain([TRIS - 1]) {
                let v = if indexed { [t / 2, t / 2 + 1, t / 2 + 2] } else { [3 * t, 3 * t + 1, 3 * t + 2] };
                assert_normal(words[1 + t as usize], &v.map(f), &format!("{name} triangle {t}"));
            }
        }
        eprintln!("hit normal pass, {name}: {best_gpu:.3} ms per million triangles on the card (timestamps), {best:.3} ms wall clock (best of 3 lists of 16 passes)");
        best_gpu
    };
    let costs = [
        cost("float3 unindexed", DXGI_FORMAT_R32G32B32_FLOAT, 12, false),
        cost("float3 R32 indices", DXGI_FORMAT_R32G32B32_FLOAT, 12, true),
        cost("UNORM16 R32 indices (the decoded path's read)", DXGI_FORMAT_R16G16B16A16_UNORM, 8, true),
    ];
    assert!(costs.iter().all(|&ms| ms < 50.0), "the pass is a few milliseconds a million triangles: {costs:?}");
    assert_eq!(live(&side).4, 0, "nothing refused");
    drop(side);
    unsafe { h.device.GetDeviceRemovedReason() }.unwrap();
    h.check_debug_errors().unwrap();
    eprintln!("hit normals on hardware: slices of 3 BLASes (+ rebuild, reuse, copy) match the reference, {traced} ray hits looked up, debug-layer errors 0");
}

/// The quantized vertex's transform ([`geometry::dequantize`]) gives, from the
/// UNORM16 words the build reads, the position `XboxBvhBuilder.dll` decodes
/// (bias + scale * q, swizzled), to the precision of the dropped low byte.
#[test]
fn quantized_vertices_dequantize_as_the_console() {
    let (bias, scale) = ([-0.79785156f32, -0.40625, -0.16015625], [5.1339164e-8f32, 4.842878e-8, 2.4438277e-6]);
    for swizzle in 0..3u32 {
        let m = geometry::dequantize(bias, swizzle, scale).unwrap();
        for (w0, w1) in [(0x1234_5678u32, 0x9abc_def0u32), (0xffff_ff00, 0xffff_ffff), (0, 0)] {
            let (q0, q1, q2) = (w0 >> 8, ((w1 & 0xffff) << 8) | (w0 & 0xff), w1 >> 16);
            let abc = [
                bias[0] + scale[0] * q0 as f32,
                bias[1] + scale[1] * q1 as f32,
                bias[2] + scale[2] * q2 as f32,
            ];
            let want = match swizzle {
                0 => [abc[2], abc[1], abc[0]],
                1 => [abc[1], abc[2], abc[0]],
                _ => abc,
            };
            let u = [(w0 >> 16) as f32 / 65535.0, (w1 & 0xffff) as f32 / 65535.0, (w1 >> 16) as f32 / 65535.0];
            for r in 0..3 {
                let got = m[r * 4] * u[0] + m[r * 4 + 1] * u[1] + m[r * 4 + 2] * u[2] + m[r * 4 + 3];
                // (the low byte of q0 and q1 is not read: at most 128 steps off)
                assert!((got - want[r]).abs() < 1e-5, "swizzle {swizzle} row {r}: {got} for {}", want[r]);
            }
        }
    }
    assert!(geometry::dequantize(bias, 3, scale).is_none());
    assert!(geometry::dequantize(bias, 1, [0.0, 1.0, 1.0]).is_none());
}
