use super::capture::{Build, Checked, Geometry, Inputs, Op};
use crate::host::HostList;
use windows::Win32::Graphics::{Direct3D12::*, Dxgi::Common::*};

/// The compressed geometries seen (`VICTORY_NATIVE_RT_DECODE`), by the title's
/// vertex stride (bit 15: the console builder's winding flag) and the word at
/// `vertex buffer - 0x14` (the quantization header's swizzle; `u32::MAX`: not
/// readable), for the totals line.
pub(crate) static COMPRESSED: std::sync::Mutex<std::collections::BTreeMap<(u64, u32), u64>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());
/// The first compressed geometries' quantization headers (bias, swizzle, scale),
/// logged once each.
static HEADERS_LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// The uncompressed triangle geometries seen, by the title's vertex format,
/// vertex stride and index format, for the totals line (house r441: all
/// R32G32B32_FLOAT, stride 12, R16 indices: the skinned characters among them).
pub(crate) static PLAIN: std::sync::Mutex<std::collections::BTreeMap<(u32, u64, u32), u64>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// A typeless index stream that a GPU pass turns into R32 triangles in the
/// sidecar's own buffer before the build (`Native::Blas`), every triangle
/// checked: one that fails becomes (0, 0, 0), degenerate and never hit, so no
/// build reads a vertex out of range.
/// - `decode` (`VICTORY_NATIVE_RT_DECODE`): the console's compressed meshlet
///   stream (format in `decode.hlsl` and tools/rtx4090/DXR-PORT.md),
///   `len` bytes of it bound at `src + shift`.
/// - else (`VICTORY_NATIVE_RT_TYPELESS_AS_UINT=1`, refuted experiment): plain
///   R16/R32 indices (`clamp.hlsl`), `wide` for R32.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Expand {
    pub geom: usize,
    /// 4-byte aligned host GPU address at or below the stream's first byte.
    pub src: u64,
    pub shift: u32,
    pub wide: bool,
    pub tris: u32,
    pub vertices: u32,
    pub len: u32,
    pub decode: bool,
    /// A quantized geometry's object space (`VICTORY_NATIVE_RT_DECODE=1`): the
    /// 3x4 matrix (rows) from the UNORM16 words the build reads to the
    /// console's positions ([`dequantize`]), the title's own transform folded
    /// in; written where the build reads it by `Engine::expand`.
    pub transform: Option<[f32; 12]>,
}

/// The console's quantized vertex (`XboxBvhBuilder.dll::LoadTriangles`, read in
/// trustno1's VIctory `hwrt.rs` c71899d9): 8 bytes, `q0` bits 8-31 of the first
/// dword, `q1` its bits 0-7 under the second dword's low half, `q2` that
/// dword's high half; a header at `vertex buffer - 0x20`: `bias.xyz`, `swizzle`,
/// `scale.xyz`; `a = bias.x + scale.x * q0` (b, c alike), the position
/// `[c, b, a]` for swizzle 0 (a mirror), `[b, c, a]` for 1, `[a, b, c]` else.
/// The build reads words 1-3 as UNORM16 (`u = (q0 >> 8, q1 >> 8, q2) / 65535`),
/// so the position is an affine map of `u`: its 3x4 matrix, rows (the half of
/// the dropped low byte added). `None`: no such header.
pub(super) fn dequantize(bias: [f32; 3], swizzle: u32, scale: [f32; 3]) -> Option<[f32; 12]> {
    // (a header: finite bias, a positive normal scale per axis, swizzle 0-2)
    if swizzle > 2 || !bias.iter().all(|f| f.is_finite()) || !scale.iter().all(|f| f.is_normal() && *f > 0.0) {
        return None;
    }
    let span = [65535.0 * 256.0, 65535.0 * 256.0, 65535.0f64];
    let half = [128.0, 128.0, 0.0f64];
    let pick: [usize; 3] = match swizzle {
        0 => [2, 1, 0],
        1 => [1, 2, 0],
        _ => [0, 1, 2],
    };
    let mut m = [0.0f32; 12];
    for (row, &k) in pick.iter().enumerate() {
        m[row * 4 + k] = (f64::from(scale[k]) * span[k]) as f32;
        m[row * 4 + 3] = (f64::from(bias[k]) + f64::from(scale[k]) * half[k]) as f32;
    }
    Some(m)
}

/// `a * b` of two 3x4 row matrices (affine maps; `b` first).
pub(super) fn compose(a: &[f32; 12], b: &[f32; 12]) -> [f32; 12] {
    let mut m = [0.0f32; 12];
    for r in 0..3 {
        for c in 0..4 {
            let mut v = if c == 3 { a[r * 4 + 3] } else { 0.0 };
            for k in 0..3 {
                v += a[r * 4 + k] * b[k * 4 + c];
            }
            m[r * 4 + c] = v;
        }
    }
    m
}

/// `VICTORY_NATIVE_RT_TYPELESS_AS_UINT=1`: experiment, see [`Expand`].
pub(super) fn typeless_as_uint() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_NATIVE_RT_TYPELESS_AS_UINT").is_some_and(|v| v == "1")
    })
}

/// `VICTORY_NATIVE_RT_DECODE`: what is done with the console's compressed
/// geometry (R16_TYPELESS index stream, 8-byte vertices named R32G32_FLOAT).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Decode {
    /// Refused as before (unset).
    Off,
    /// `idx`: the index stream decoded, the vertices bound as the title names them.
    Indices,
    /// `1`: also the vertices read as R16G16B16A16_UNORM 2 bytes in (x, y, z
    /// are the record's last three 16-bit words; the fourth read is ignored).
    Full,
}

pub(super) fn decode_mode() -> Decode {
    static MODE: std::sync::OnceLock<Decode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_NATIVE_RT_DECODE").as_deref() {
        Ok("1") | Ok("full") => Decode::Full,
        Ok("idx") => Decode::Indices,
        _ => Decode::Off,
    })
}

#[derive(Clone, Copy)]
pub(super) struct Opts {
    pub as_uint: bool,
    pub decode: Decode,
}

/// Bind and refresh exactly the same host copy, at record time. A later lookup
/// by guest VA could resolve to a different buffer after the title reuses memory.
pub(crate) struct Work {
    pub(super) op: Op,
    pub(super) input: Checked<Native>,
    #[cfg_attr(not(test), allow(dead_code))]
    // pins through the last-use fence
    pub(super) buffers: Vec<Binding>,
    /// Opt-in `VICTORY_NATIVE_RT_DUMP_INDICES`: streams to read back with this work.
    pub(super) dumps: std::sync::Mutex<Vec<super::dump::Pending>>,
}

#[cfg_attr(not(test), allow(dead_code))] // ranges for the diagnostic GPU packet
pub(super) struct Binding {
    pub guest: u64,
    pub bytes: u64,
    pub offset: u64,
    pub buffer: ID3D12Resource,
}

pub(super) enum Native {
    /// The geometries, and the typeless index streams a GPU pass first
    /// expands into a sidecar buffer ([`Expand`]; their `IndexBuffer` is 0
    /// until then).
    Blas(Vec<D3D12_RAYTRACING_GEOMETRY_DESC>, Vec<Expand>),
    Tlas(u32, u64),
    Copy,
}

impl Work {
    pub(super) fn prepare(op: Op, list: &HostList) -> Self {
        // opt-in `VICTORY_NATIVE_RT_DUMP_INDICES`: compressed index streams to files
        let dumps = super::dump::observe(&op, list);
        let mut w = Self::bind_with(
            op,
            |va, len| {
            // (VIctory-RTX admits new shadows against the DXR VRAM budget here,
            // `shadow::dxr_input`; this tree finds or makes the copy as for any
            // other GPU read: the budget only caps the sidecar's own allocations)
            let s = crate::shadow::find(va, len)
                .ok_or("GPU input unavailable or outside peak budget")?;
            if s.left(va) < len
                || s.offset(va)
                    .checked_add(len)
                    .is_none_or(|end| end > s.width())
            {
                return Err("GPU input outside host buffer");
            }
            s.refresh(list, va, len);
            Ok((s.buffer.clone(), s.offset(va)))
            },
            // The compressed stream's header, from title memory (what the
            // refresh copies): sizes the range bound for the decode pass.
            |va| {
                let mut h = [0u8; 12];
                (crate::host::read_there(va as *const u8, &mut h) == 12).then(|| {
                    std::array::from_fn(|i| u32::from_le_bytes(h[4 * i..4 * i + 4].try_into().unwrap()))
                })
            },
        );
        w.dumps = std::sync::Mutex::new(dumps);
        w
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn bind(
        op: Op,
        resolve: impl FnMut(u64, u64) -> Checked<(ID3D12Resource, u64)>,
    ) -> Self {
        Self::bind_with(op, resolve, |_| None)
    }

    pub(super) fn bind_with(
        op: Op,
        mut resolve: impl FnMut(u64, u64) -> Checked<(ID3D12Resource, u64)>,
        mut peek: impl FnMut(u64) -> Option<[u32; 3]>,
    ) -> Self {
        let mut buffers = Vec::new();
        let mut addr = |va: u64, len: u64, align: u64| -> Checked<u64> {
            if va == 0 || !va.is_multiple_of(align) || len == 0 || va.checked_add(len).is_none() {
                return Err("invalid GPU input range");
            }
            let (buf, off) = resolve(va, len)?;
            // SAFETY: live buffer supplied for the full range.
            let gpu = unsafe { buf.GetGPUVirtualAddress() }
                .checked_add(off)
                .ok_or("GPU address overflow")?;
            if !gpu.is_multiple_of(align) {
                return Err("unaligned host GPU input");
            }
            buffers.push(Binding {
                guest: va,
                bytes: len,
                offset: off,
                buffer: buf,
            });
            Ok(gpu)
        };
        let input = match &op {
            Op::Rejected { why, .. } => Err(*why),
            Op::Copy { .. } => Ok(Native::Copy),
            Op::Build(b) => translate_with(
                b,
                &mut addr,
                Opts {
                    as_uint: typeless_as_uint(),
                    decode: decode_mode(),
                },
                &mut peek,
            ),
        };
        Self {
            op,
            input,
            buffers,
            dumps: Default::default(),
        }
    }
}

#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn translate(
    b: &Build,
    addr: &mut impl FnMut(u64, u64, u64) -> Checked<u64>,
) -> Checked<Native> {
    let opts = Opts {
        as_uint: typeless_as_uint(),
        decode: decode_mode(),
    };
    translate_with(b, addr, opts, &mut |_| None)
}

pub(super) fn translate_with(
    b: &Build,
    addr: &mut impl FnMut(u64, u64, u64) -> Checked<u64>,
    opts: Opts,
    peek: &mut impl FnMut(u64) -> Option<[u32; 3]>,
) -> Checked<Native> {
    if let Some(r) = &b.rehydrate {
        if r.hr < 0 {
            return Err("rehydrate HRESULT");
        }
        if r.header.as_ref().map_err(|e| *e)?[0] & 0x0100_0000 == 0 {
            return Err("serialized flag is clear");
        }
    }
    if b.desc.dest_va == 0 || !b.desc.dest_va.is_multiple_of(256) {
        return Err("invalid AS destination");
    }
    if !b.stream.is_empty() {
        return Err("unsupported XDXR geometry stream");
    }
    match b.inputs.as_ref().map_err(|e| *e)? {
        Inputs::Tlas { count, address } => {
            // Phase 2 patches arrays of 64-byte instance records, dispatching in X.
            let gpu = if *count == 0 {
                0
            } else {
                addr(*address, u64::from(*count) * 64, 16)?
            };
            Ok(Native::Tlas(*count, gpu))
        }
        Inputs::Blas(specs) => {
            let mut geoms = Vec::with_capacity(specs.len());
            let mut clamps = Vec::new();
            let mut primitives = 0u64;
            for (i, g) in specs.iter().enumerate() {
                let (desc, count, clamp) = geometry(g, addr, opts, peek)?;
                if let Some(mut c) = clamp {
                    c.geom = i;
                    clamps.push(c);
                }
                primitives = primitives
                    .checked_add(count)
                    .ok_or("primitive count overflow")?;
                if primitives > (1 << 29) {
                    return Err("DXR primitive limit");
                }
                geoms.push(desc);
            }
            Ok(Native::Blas(geoms, clamps))
        }
    }
}

fn span(count: u64, stride: u64, element: u64) -> Checked<u64> {
    count
        .checked_sub(1)
        .and_then(|n| n.checked_mul(stride))
        .and_then(|n| n.checked_add(element))
        .ok_or("invalid geometry extent")
}

/// The bytes of a compressed stream with this header: 12, 16 per cluster, 4
/// per triangle, 2 per vertex-list entry. `None` if the header does not fit
/// `tris` triangles.
pub(super) fn stream_len(header: [u32; 3], tris: u32) -> Option<u64> {
    let clusters = header[0] & 0xffff;
    let (t, v) = (header[1], header[2]);
    if t != tris || clusters == 0 || clusters > t || v == 0 || u64::from(v) > 3 * u64::from(t) + 128 {
        return None;
    }
    Some(12 + 16 * u64::from(clusters) + 4 * u64::from(t) + 2 * u64::from(v))
}

fn geometry(
    g: &Geometry,
    addr: &mut impl FnMut(u64, u64, u64) -> Checked<u64>,
    opts: Opts,
    peek: &mut impl FnMut(u64) -> Option<[u32; 3]>,
) -> Checked<(D3D12_RAYTRACING_GEOMETRY_DESC, u64, Option<Expand>)> {
    let as_uint = opts.as_uint;
    let mut clamp = None;
    let (ty, flags, data, count) = match *g {
        Geometry::Triangles(flags, t) => {
            let mut vf = DXGI_FORMAT(crate::resource::pc_format(t.vertex_format) as i32);
            let raw_idx_fmt = DXGI_FORMAT(crate::resource::pc_format(t.index_format) as i32);
            let compressed = opts.decode != Decode::Off
                && raw_idx_fmt == DXGI_FORMAT_R16_TYPELESS
                && t.index_count > 0;
            if !compressed {
                *PLAIN
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .entry((t.vertex_format, t.vertex_buffer_stride, t.index_format))
                    .or_default() += 1;
            }
            if compressed {
                let va = t.vertex_buffer_va;
                let bias = va.checked_sub(0x20).and_then(&mut *peek);
                let rest = va.checked_sub(0x14).and_then(&mut *peek);
                let scale = va.checked_sub(0x10).and_then(&mut *peek);
                let swizzle = rest.map_or(u32::MAX, |r| r[0]);
                *COMPRESSED
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .entry((t.vertex_buffer_stride, swizzle))
                    .or_default() += 1;
                if HEADERS_LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 24 {
                    let f = |w: Option<[u32; 3]>| w.map(|w| w.map(f32::from_bits));
                    tracing::info!(target: "victory_gpu::host",
                        stride = format_args!("{:#x}", t.vertex_buffer_stride),
                        vertex_format = t.vertex_format,
                        vertices = t.vertex_count,
                        bias = ?f(bias), swizzle, scale = ?f(scale),
                        "native RT compressed geometry: the words before its vertices");
                }
            }
            // The compressed geometry's 8-byte quantized vertex (`Decode::Full`):
            // the build reads words 1-3 as UNORM16, and a 3x4 transform from the
            // header before the vertices ([`dequantize`]) gives the console's
            // positions. Bit 15 of the stride: the console builder's flag for
            // the other winding (the stride is its low 15 bits).
            let mut vskip = 0;
            let mut stride = t.vertex_buffer_stride;
            let mut flip = false;
            let mut quantized = None;
            if compressed
                && opts.decode == Decode::Full
                && vf == DXGI_FORMAT_R32G32_FLOAT
                && stride & 0x7fff == 8
            {
                flip = stride & 0x8000 != 0;
                stride &= 0x7fff;
                vf = DXGI_FORMAT_R16G16B16A16_UNORM;
                vskip = 2;
                let va = t.vertex_buffer_va;
                if super::commands::face_mode() != super::commands::Face::Title {
                    let mut words = |at: u64| va.checked_sub(at).and_then(&mut *peek);
                    let (b, r, s) = (words(0x20), words(0x14), words(0x10));
                    quantized = match (b, r, s) {
                        (Some(b), Some(r), Some(s)) => {
                            dequantize(b.map(f32::from_bits), r[0], s.map(f32::from_bits))
                        }
                        _ => None,
                    };
                    // (unreadable or not finite: the UNORM16 words as they are, as before)
                }
            }
            let (bytes, align) = match vf {
                DXGI_FORMAT_R32G32B32_FLOAT => (12, 4),
                DXGI_FORMAT_R32G32_FLOAT => (8, 4),
                DXGI_FORMAT_R16G16B16A16_FLOAT
                | DXGI_FORMAT_R16G16B16A16_SNORM
                | DXGI_FORMAT_R16G16B16A16_UNORM => (8, 2),
                DXGI_FORMAT_R16G16_FLOAT | DXGI_FORMAT_R16G16_SNORM | DXGI_FORMAT_R16G16_UNORM => {
                    (4, 2)
                }
                DXGI_FORMAT_R8G8B8A8_SNORM | DXGI_FORMAT_R8G8B8A8_UNORM => (4, 1),
                DXGI_FORMAT_R8G8_SNORM | DXGI_FORMAT_R8G8_UNORM => (2, 1),
                DXGI_FORMAT_R10G10B10A2_UNORM => (4, 4),
                _ => return Err("unsupported DXR vertex format"),
            };
            if stride % align != 0 {
                return Err("invalid vertex stride");
            }
            let vb = addr(
                t.vertex_buffer_va + vskip,
                span(u64::from(t.vertex_count), stride, bytes)?,
                align,
            )?;
            // On Xbox Series X (`XboxBvhBuilder.dll`), `DXGI_FORMAT_R16_TYPELESS` (53)
            // carries an XDXR compressed meshlet index stream (header `[clusters,
            // 0x8000, num_tris, 0, num_verts, 0, ...]`), NOT raw 16-bit vertex indices.
            // Passing that stream as `R16_UINT` to PC D3D12 DXR 1.1 produces out-of-bounds
            // vertex fetches and `DXGI_ERROR_DEVICE_HUNG` on hardware. Fail closed on
            // typeless indexed geometry until a dedicated decompressor exists, while
            // normalizing non-indexed `(R16/R32_UINT, 0, 0)` to `DXGI_FORMAT_UNKNOWN`.
            let (fmt, ib, index_count, vertices) =
                match (raw_idx_fmt, t.index_buffer, t.index_count) {
                    (DXGI_FORMAT_UNKNOWN, _, 0) => (DXGI_FORMAT_UNKNOWN, 0, 0, t.vertex_count),
                    (
                        DXGI_FORMAT_R16_UINT
                        | DXGI_FORMAT_R16_TYPELESS
                        | DXGI_FORMAT_R32_UINT
                        | DXGI_FORMAT_R32_TYPELESS,
                        0,
                        0,
                    ) => (DXGI_FORMAT_UNKNOWN, 0, 0, t.vertex_count),
                    (DXGI_FORMAT_R16_UINT, va, n) if n > 0 => {
                        (DXGI_FORMAT_R16_UINT, addr(va, u64::from(n) * 2, 2)?, n, n)
                    }
                    (DXGI_FORMAT_R32_UINT, va, n) if n > 0 => {
                        (DXGI_FORMAT_R32_UINT, addr(va, u64::from(n) * 4, 4)?, n, n)
                    }
                    // The console's compressed meshlet stream, decoded on the card
                    // into the sidecar's buffer before the build.
                    (DXGI_FORMAT_R16_TYPELESS, va, n)
                        if compressed && n % 3 == 0 && t.vertex_count > 0 =>
                    {
                        if va == 0 || !va.is_multiple_of(2) {
                            return Err("invalid compressed index stream");
                        }
                        let tris = n / 3;
                        let len = match peek(va) {
                            Some(h) => stream_len(h, tris).ok_or("invalid compressed stream header")?,
                            // (unread: the largest a stream of `tris` triangles can be)
                            None => 12 + 16 * u64::from(tris) + 4 * u64::from(tris) + 6 * u64::from(tris) + 256,
                        };
                        let shift = va % 4;
                        let bytes = (shift + len).next_multiple_of(4);
                        let src = addr(va - shift, bytes, 4)?;
                        clamp = Some(Expand {
                            geom: 0,
                            src,
                            shift: shift as u32 | if super::commands::swap_winding(flip) { 0x100 } else { 0 },
                            wide: false,
                            tris,
                            vertices: t.vertex_count,
                            len: u32::try_from(len).map_err(|_| "compressed stream too long")?,
                            decode: true,
                            transform: None,
                        });
                        (DXGI_FORMAT_R32_UINT, 0, n, n)
                    }
                    // Experiment: plain indices under a typeless format. The
                    // index buffer is the clamp pass's output, set at build time.
                    (f @ (DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_R32_TYPELESS), va, n)
                        if as_uint && n > 0 && n % 3 == 0 && t.vertex_count > 0 =>
                    {
                        let wide = f == DXGI_FORMAT_R32_TYPELESS;
                        let elem = if wide { 4 } else { 2 };
                        if va == 0 || !va.is_multiple_of(elem) {
                            return Err("invalid typeless index buffer");
                        }
                        let shift = va % 4;
                        let bytes = (shift + u64::from(n) * elem).next_multiple_of(4);
                        let src = addr(va - shift, bytes, 4)?;
                        clamp = Some(Expand {
                            geom: 0,
                            src,
                            shift: shift as u32,
                            wide,
                            tris: n / 3,
                            vertices: t.vertex_count,
                            len: 0,
                            decode: false,
                            transform: None,
                        });
                        (DXGI_FORMAT_R32_UINT, 0, n, n)
                    }
                    (DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_R32_TYPELESS, _, n) if n > 0 => {
                        return Err("compressed XDXR index format");
                    }
                    _ => return Err("invalid index format or buffer"),
                };
            if vertices % 3 != 0 {
                return Err("incomplete triangle");
            }
            let transform = if t.transform3x4 == 0 {
                0
            } else {
                addr(t.transform3x4, 48, 16)?
            };
            // A quantized geometry's matrix, after the title's transform if any
            // (read from title memory as the header is).
            if let Some(q) = quantized {
                let m = if t.transform3x4 == 0 {
                    q
                } else {
                    let mut title = [0.0f32; 12];
                    for k in 0..4 {
                        let w = peek(t.transform3x4 + 12 * k as u64).ok_or("geometry transform unreadable")?;
                        for (j, v) in w.iter().enumerate() {
                            title[k * 3 + j] = f32::from_bits(*v);
                        }
                    }
                    compose(&title, &q)
                };
                if let Some(e) = clamp.as_mut() {
                    e.transform = Some(m);
                }
            }
            let triangles = D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                Transform3x4: transform,
                IndexFormat: fmt,
                VertexFormat: vf,
                IndexCount: index_count,
                VertexCount: t.vertex_count,
                IndexBuffer: ib,
                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                    StartAddress: vb,
                    StrideInBytes: stride,
                },
            };
            (
                D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                flags,
                D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    Triangles: triangles,
                },
                u64::from(vertices / 3),
            )
        }
        Geometry::Boxes(flags, a) => {
            if a.aabbs_stride % 8 != 0 {
                return Err("invalid AABB stride");
            }
            let gpu = addr(a.aabbs_va, span(a.aabb_count, a.aabbs_stride, 24)?, 8)?;
            (
                D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
                flags,
                D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC {
                        AABBCount: a.aabb_count,
                        AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                            StartAddress: gpu,
                            StrideInBytes: a.aabbs_stride,
                        },
                    },
                },
                a.aabb_count,
            )
        }
    };
    if flags & !3 != 0 {
        return Err("unsupported geometry flags");
    }
    Ok((
        D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: ty,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32),
            Anonymous: data,
        },
        count,
        clamp,
    ))
}

#[derive(Clone, PartialEq, Eq)]
pub(super) struct UpdateGeometry {
    flags: D3D12_RAYTRACING_GEOMETRY_FLAGS,
    format: DXGI_FORMAT,
    vertices: u32,
    stride: u64,
}

/// DXR forbids changing index contents or active/inactive primitives on an
/// update. A GPU write can change a float vertex, transform or AABB to NaN.
/// Unindexed normalized vertices with no transform cannot become inactive.
pub(super) fn update_shape(
    geoms: &[D3D12_RAYTRACING_GEOMETRY_DESC],
) -> Option<Vec<UpdateGeometry>> {
    geoms
        .iter()
        .map(|g| {
            if g.Type != D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
                return None;
            }
            // SAFETY: the discriminant selects the triangle union member.
            let t = unsafe { g.Anonymous.Triangles };
            if t.IndexBuffer != 0
                || t.Transform3x4 != 0
                || !matches!(
                    t.VertexFormat,
                    DXGI_FORMAT_R16G16B16A16_SNORM
                        | DXGI_FORMAT_R16G16B16A16_UNORM
                        | DXGI_FORMAT_R16G16_SNORM
                        | DXGI_FORMAT_R16G16_UNORM
                        | DXGI_FORMAT_R8G8B8A8_SNORM
                        | DXGI_FORMAT_R8G8B8A8_UNORM
                        | DXGI_FORMAT_R8G8_SNORM
                        | DXGI_FORMAT_R8G8_UNORM
                        | DXGI_FORMAT_R10G10B10A2_UNORM
                )
            {
                return None;
            }
            Some(UpdateGeometry {
                flags: g.Flags,
                format: t.VertexFormat,
                vertices: t.VertexCount,
                stride: t.VertexBuffer.StrideInBytes,
            })
        })
        .collect()
}
