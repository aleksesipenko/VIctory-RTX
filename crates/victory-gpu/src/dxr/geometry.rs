use super::capture::{Build, Checked, Geometry, Inputs, Op};
use crate::host::HostList;
use windows::Win32::Graphics::{Direct3D12::*, Dxgi::Common::*};

/// A compressed index stream (`VICTORY_NATIVE_RT_DECODE`) that a GPU pass
/// (`decode.hlsl`, format described there) turns into R32 triangles in the
/// sidecar's own buffer before the build (`Native::Blas`), every triangle
/// checked: one that fails becomes (0, 0, 0), degenerate and never hit, so no
/// build reads a vertex out of range. `len` bytes of the stream are bound at
/// `src + shift`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Expand {
    pub geom: usize,
    /// 4-byte aligned host GPU address at or below the stream's first byte.
    pub src: u64,
    pub shift: u32,
    pub tris: u32,
    pub vertices: u32,
    pub len: u32,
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

/// Bind and refresh exactly the same host copy, at record time. A later lookup
/// by guest VA could resolve to a different buffer after the title reuses memory.
pub(crate) struct Work {
    pub(super) op: Op,
    pub(super) input: Checked<Native>,
    #[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
    // pins through the last-use fence
    pub(super) buffers: Vec<Binding>,
    /// Opt-in `VICTORY_NATIVE_RT_DUMP_INDICES`: streams to read back with this work.
    pub(super) dumps: std::sync::Mutex<Vec<super::dump::Pending>>,
}

#[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))] // ranges for the diagnostic GPU packet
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
            let s = crate::shadow::dxr_input(va, len)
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
            Op::Build(b) => translate_with(b, &mut addr, decode_mode(), &mut peek),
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
    translate_with(b, addr, decode_mode(), &mut |_| None)
}

pub(super) fn translate_with(
    b: &Build,
    addr: &mut impl FnMut(u64, u64, u64) -> Checked<u64>,
    decode: Decode,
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
            let mut expands = Vec::new();
            let mut primitives = 0u64;
            for (i, g) in specs.iter().enumerate() {
                let (desc, count, expand) = geometry(g, addr, decode, peek)?;
                if let Some(mut e) = expand {
                    e.geom = i;
                    expands.push(e);
                }
                primitives = primitives
                    .checked_add(count)
                    .ok_or("primitive count overflow")?;
                if primitives > (1 << 29) {
                    return Err("DXR primitive limit");
                }
                geoms.push(desc);
            }
            Ok(Native::Blas(geoms, expands))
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
    decode: Decode,
    peek: &mut impl FnMut(u64) -> Option<[u32; 3]>,
) -> Checked<(D3D12_RAYTRACING_GEOMETRY_DESC, u64, Option<Expand>)> {
    let mut expand = None;
    let (ty, flags, data, count) = match *g {
        Geometry::Triangles(flags, t) => {
            let mut vf = DXGI_FORMAT(crate::resource::pc_format(t.vertex_format) as i32);
            let raw_idx_fmt = DXGI_FORMAT(crate::resource::pc_format(t.index_format) as i32);
            let compressed = decode != Decode::Off
                && raw_idx_fmt == DXGI_FORMAT_R16_TYPELESS
                && t.index_count > 0;
            // The compressed geometry's 8-byte vertex: x, y, z as UNORM16 in
            // its last three words (`Decode::Full`).
            let mut vskip = 0;
            if compressed
                && decode == Decode::Full
                && vf == DXGI_FORMAT_R32G32_FLOAT
                && t.vertex_buffer_stride == 8
            {
                vf = DXGI_FORMAT_R16G16B16A16_UNORM;
                vskip = 2;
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
            if t.vertex_buffer_stride % align != 0 {
                return Err("invalid vertex stride");
            }
            let vb = addr(
                t.vertex_buffer_va + vskip,
                span(u64::from(t.vertex_count), t.vertex_buffer_stride, bytes)?,
                align,
            )?;
            // On Xbox Series X (`XboxBvhBuilder.dll`), `DXGI_FORMAT_R16_TYPELESS` (53)
            // carries an XDXR compressed meshlet index stream (header `[clusters,
            // 0x8000, num_tris, 0, num_verts, 0, ...]`), NOT raw 16-bit vertex indices.
            // Passing that stream as `R16_UINT` to PC D3D12 DXR 1.1 produces out-of-bounds
            // vertex fetches and `DXGI_ERROR_DEVICE_HUNG` on hardware. With
            // `VICTORY_NATIVE_RT_DECODE` set, R16_TYPELESS streams are decoded on the
            // card (`decode.hlsl`); otherwise, and for R32_TYPELESS (not seen yet),
            // typeless indexed geometry fails closed, while non-indexed
            // `(R16/R32_UINT, 0, 0)` normalizes to `DXGI_FORMAT_UNKNOWN`.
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
                        expand = Some(Expand {
                            geom: 0,
                            src,
                            shift: shift as u32,
                            tris,
                            vertices: t.vertex_count,
                            len: u32::try_from(len).map_err(|_| "compressed stream too long")?,
                        });
                        // (the index buffer is the decode pass's output, set at build time)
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
            let triangles = D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                Transform3x4: transform,
                IndexFormat: fmt,
                VertexFormat: vf,
                IndexCount: index_count,
                VertexCount: t.vertex_count,
                IndexBuffer: ib,
                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                    StartAddress: vb,
                    StrideInBytes: t.vertex_buffer_stride,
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
        expand,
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
