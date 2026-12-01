//! `VICTORY_NATIVE_RT_NORMALS=1` (with `VICTORY_NATIVE_RT=1`; off by default):
//! one packed geometric normal per triangle of every BLAS, and per TLAS one
//! dword per instance saying where its BLAS's normals are, for translated
//! programs that take a hit's normal from the triangle's vertices (inline
//! RayQuery gives no vertex positions). Design, layouts and the lookup:
//! tools/rtx4090/DXR-PORT.md, "Hit normals".
//!
//! One card buffer of dwords, the pool (`VICTORY_NATIVE_RT_NORMALS_MB`,
//! 256), bound whole as the root SRV `victory_shader::emit::SLOT_HIT_NORMALS`:
//! - a BLAS's slice: one dword per geometry (the first triangle's word
//!   relative to the slice, [`NONE`]: no normals for this geometry), then one
//!   dword per triangle (`normal.hlsl`); written once by the list that builds
//!   the BLAS, held by its [`super::Entry`] (a compacted copy shares it);
//! - a TLAS's instance table: one dword per instance (the pool word of its
//!   BLAS's slice, [`NONE`]), written by the patch pass of every build of
//!   that TLAS; held by the TLAS's buffer, whose private data names it
//!   ([`table_of`]).
use super::capture::Checked;
use super::memory::{Class, Memory};
use crate::host::{compile, transition};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use windows::Win32::Graphics::{Direct3D12::*, Dxgi::Common::*};
use windows::core::{GUID, s};

/// "No normal", "no slice", "no table": never a packed normal, never a pool word.
pub(crate) const NONE: u32 = u32::MAX;

/// Dwords a TLAS's instance table has at least (an in-place rebuild with
/// more instances than its table holds makes a new TLAS).
const MIN_TABLE_WORDS: u32 = 1024;

pub(crate) fn requested() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        super::requested() && std::env::var_os("VICTORY_NATIVE_RT_NORMALS").is_some_and(|v| v == "1")
    })
}

/// The pool's bytes: `VICTORY_NATIVE_RT_NORMALS_MB` (256; 1 to 4,092).
fn pool_bytes() -> u64 {
    std::env::var("VICTORY_NATIVE_RT_NORMALS_MB")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .map_or(256, |mb| mb.clamp(1, 4092))
        << 20
}

/// The private data of a TLAS buffer: the pool word of its instance table.
const TABLE_OF: GUID = GUID::from_u128(0x5f0a_91c2_7b1e_4c53_9d2a_6e11_08c4_a7f3);

/// The pool word where the instance table of the TLAS in `tlas` starts
/// ([`NONE`]: it has none: the empty TLAS, a TLAS made without the pool or
/// when the pool was full, a compacted copy of a TLAS).
pub(crate) fn table_of(tlas: &ID3D12Resource) -> u32 {
    let mut word = NONE;
    let mut size = 4u32;
    // SAFETY: four bytes for four bytes.
    let got = unsafe { tlas.GetPrivateData(&TABLE_OF, &mut size, Some((&raw mut word).cast())) };
    if got.is_ok() && size == 4 { word } else { NONE }
}

pub(crate) struct Pool {
    pub buffer: ID3D12Resource,
    pub gpu: u64,
    words: u32,
    /// Free runs (word, words), by word.
    free: Mutex<Vec<(u32, u32)>>,
    used: AtomicU64,
    triangles: AtomicU64,
}

/// A run of the pool's dwords, given back when dropped.
pub(super) struct PoolSlice {
    pool: Arc<Pool>,
    pub at: u32,
    pub len: u32,
    /// Triangles it holds a normal of (0: an instance table).
    triangles: u32,
}

impl Pool {
    fn take(self: &Arc<Self>, len: u32, triangles: u32) -> Option<Arc<PoolSlice>> {
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        let i = free.iter().position(|&(_, n)| n >= len)?;
        let (at, n) = free[i];
        if n == len {
            free.remove(i);
        } else {
            free[i] = (at + len, n - len);
        }
        self.used.fetch_add(u64::from(len), Relaxed);
        self.triangles.fetch_add(u64::from(triangles), Relaxed);
        Some(Arc::new(PoolSlice { pool: self.clone(), at, len, triangles }))
    }
}

impl Drop for PoolSlice {
    fn drop(&mut self) {
        self.pool.used.fetch_sub(u64::from(self.len), Relaxed);
        self.pool.triangles.fetch_sub(u64::from(self.triangles), Relaxed);
        let mut f = self.pool.free.lock().unwrap_or_else(|e| e.into_inner());
        let mut i = f.partition_point(|&(a, _)| a < self.at);
        f.insert(i, (self.at, self.len));
        if i > 0 && f[i - 1].0 + f[i - 1].1 == f[i].0 {
            let (_, n) = f.remove(i);
            i -= 1;
            f[i].1 += n;
        }
        if i + 1 < f.len() && f[i].0 + f[i].1 == f[i + 1].0 {
            let (_, n) = f.remove(i + 1);
            f[i].1 += n;
        }
    }
}

/// What the pass reads of one triangle geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Source {
    pub tris: u32,
    vertices: u32,
    stride: u32,
    /// `normal.hlsl`'s kind | components << 8.
    format: u32,
    /// 4-byte aligned addresses at or below the streams' first bytes, and
    /// the bytes between.
    vb: u64,
    vshift: u32,
    /// 0: none, 2: R16_UINT, 4: R32_UINT.
    index: u32,
    ib: u64,
    ishift: u32,
    transform: u64,
}

/// `normal.hlsl`'s format word for a vertex format the sidecar gives DXR
/// (every one `geometry.rs` lets through), with the bytes a load unit has.
fn format_word(f: DXGI_FORMAT) -> Option<(u32, u64)> {
    Some(match f {
        DXGI_FORMAT_R32G32B32_FLOAT => (1 | 3 << 8, 4),
        DXGI_FORMAT_R32G32_FLOAT => (1 | 2 << 8, 4),
        DXGI_FORMAT_R16G16B16A16_FLOAT => (2 | 3 << 8, 2),
        DXGI_FORMAT_R16G16_FLOAT => (2 | 2 << 8, 2),
        DXGI_FORMAT_R16G16B16A16_SNORM => (3 | 3 << 8, 2),
        DXGI_FORMAT_R16G16_SNORM => (3 | 2 << 8, 2),
        DXGI_FORMAT_R16G16B16A16_UNORM => (4 | 3 << 8, 2),
        DXGI_FORMAT_R16G16_UNORM => (4 | 2 << 8, 2),
        DXGI_FORMAT_R8G8B8A8_SNORM => (5 | 3 << 8, 1),
        DXGI_FORMAT_R8G8_SNORM => (5 | 2 << 8, 1),
        DXGI_FORMAT_R8G8B8A8_UNORM => (6 | 3 << 8, 1),
        DXGI_FORMAT_R8G8_UNORM => (6 | 2 << 8, 1),
        DXGI_FORMAT_R10G10B10A2_UNORM => (7 | 3 << 8, 4),
        _ => return None,
    })
}

/// What the pass reads of `g` as the build is given it (an expanded index
/// stream already in place), or why the geometry gets no normals.
pub(super) fn source(g: &D3D12_RAYTRACING_GEOMETRY_DESC) -> Result<Source, &'static str> {
    if g.Type != D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
        return Err("not triangles");
    }
    // SAFETY: the discriminant selects the triangle union member.
    let t = unsafe { g.Anonymous.Triangles };
    let (format, unit) = format_word(t.VertexFormat).ok_or("vertex format")?;
    let (vb, stride) = (t.VertexBuffer.StartAddress, t.VertexBuffer.StrideInBytes);
    if vb == 0 || !vb.is_multiple_of(unit) || !stride.is_multiple_of(unit) {
        return Err("vertex alignment");
    }
    // (byte offsets are dwords in the pass)
    if u64::from(t.VertexCount).saturating_mul(stride.max(16)) >= 1 << 32 {
        return Err("vertex extent");
    }
    let (index, ib, tris) = match t.IndexFormat {
        DXGI_FORMAT_UNKNOWN => (0, 0, t.VertexCount / 3),
        DXGI_FORMAT_R16_UINT if t.IndexBuffer != 0 && t.IndexBuffer.is_multiple_of(2) => {
            (2, t.IndexBuffer, t.IndexCount / 3)
        }
        DXGI_FORMAT_R32_UINT if t.IndexBuffer != 0 && t.IndexBuffer.is_multiple_of(4) => {
            (4, t.IndexBuffer, t.IndexCount / 3)
        }
        _ => return Err("index format"),
    };
    if u64::from(tris) * 12 + 16 >= 1 << 32 {
        return Err("index extent");
    }
    Ok(Source {
        tris,
        vertices: t.VertexCount,
        stride: stride as u32,
        format,
        vb: vb & !3,
        vshift: (vb & 3) as u32,
        index,
        ib: ib & !3,
        ishift: (ib & 3) as u32,
        transform: t.Transform3x4,
    })
}

/// A BLAS's slice: per geometry its source, or `None` (no normals), and the
/// slice's dwords (one per geometry, one per triangle). `None`: too many.
pub(super) fn layout(geoms: &[D3D12_RAYTRACING_GEOMETRY_DESC]) -> (Vec<Result<Source, &'static str>>, Option<u32>) {
    let sources: Vec<_> = geoms.iter().map(source).collect();
    let words = sources
        .iter()
        .try_fold(geoms.len() as u64, |n, s| n.checked_add(s.as_ref().map_or(0, |s| u64::from(s.tris))))
        .and_then(|n| u32::try_from(n).ok());
    (sources, words)
}

pub(super) struct Normals {
    pub pool: Arc<Pool>,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// Bound where the pass reads nothing (no indices, no transform).
    nothing: ID3D12Resource,
    /// Dispatches recorded, the triangles and BLASes they covered.
    passes: u64,
    triangles: u64,
    blas: u64,
    /// Geometries left without normals, by why.
    closed: BTreeMap<&'static str, u64>,
    /// BLASes and TLASes left without a slice (the pool was full).
    refused: u64,
    /// Triangle geometries by vertex and index format.
    formats: BTreeMap<(i32, i32), u64>,
    last_log: std::time::Instant,
}

impl Normals {
    pub fn new(mem: &mut Memory) -> Checked<Self> {
        let bytes = pool_bytes();
        let buffer = mem.buffer(
            bytes,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            Class::Normals,
        )?;
        let nothing = mem.buffer(
            256,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_FLAG_NONE,
            Class::Normals,
        )?;
        crate::host::name(&buffer, || "native RT hit normals and instance tables".to_owned());
        let code = compile(include_str!("normal.hlsl"), s!("main"), s!("cs_5_1"))
            .map_err(|_| "compile normal pass")?;
        // SAFETY: embedded root signature, bytecode lives through PSO creation.
        let (root, pso) = unsafe {
            let root: ID3D12RootSignature = mem
                .dev
                .CreateRootSignature(0, &code)
                .map_err(|_| "normal pass root signature")?;
            let pso = mem
                .dev
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .map_err(|_| "normal pass PSO")?;
            (root, pso)
        };
        let words = (bytes / 4) as u32;
        Ok(Self {
            pool: Arc::new(Pool {
                gpu: unsafe { buffer.GetGPUVirtualAddress() },
                buffer,
                words,
                free: Mutex::new(vec![(0, words)]),
                used: AtomicU64::new(0),
                triangles: AtomicU64::new(0),
            }),
            root,
            pso,
            nothing,
            passes: 0,
            triangles: 0,
            blas: 0,
            closed: BTreeMap::new(),
            refused: 0,
            formats: BTreeMap::new(),
            last_log: std::time::Instant::now(),
        })
    }

    /// The slice for a BLAS of `geoms` with what the pass reads of each
    /// (`None`: the pool is full; the BLAS then has no normals).
    pub fn blas(
        &mut self,
        geoms: &[D3D12_RAYTRACING_GEOMETRY_DESC],
    ) -> Option<(Arc<PoolSlice>, Vec<Result<Source, &'static str>>)> {
        let (sources, words) = layout(geoms);
        let triangles: u64 = sources.iter().flatten().map(|s| u64::from(s.tris)).sum();
        let slice = words.and_then(|w| self.pool.take(w, triangles as u32));
        if slice.is_none() {
            self.refused += 1;
        }
        Some((slice?, sources))
    }

    /// The instance table for a new TLAS of `instances` in `tlas`, named by
    /// the buffer's private data and held as long as the buffer is.
    pub fn table(&mut self, tlas: &ID3D12Resource, instances: u32) -> Option<Arc<PoolSlice>> {
        let want = instances.checked_next_power_of_two().unwrap_or(instances).max(MIN_TABLE_WORDS);
        let slice = self.pool.take(want, 0).or_else(|| self.pool.take(instances, 0));
        let Some(slice) = slice else {
            self.refused += 1;
            return None;
        };
        // SAFETY: four bytes, copied by the call.
        let named = unsafe { tlas.SetPrivateData(&TABLE_OF, 4, Some((&raw const slice.at).cast())) };
        if named.is_err() || super::memory::keep_on_resource(tlas, slice.clone()).is_err() {
            // SAFETY: as above (no name: the table would outlive nothing).
            let _ = unsafe { tlas.SetPrivateData(&TABLE_OF, 0, None) };
            self.refused += 1;
            return None;
        }
        Some(slice)
    }

    /// A TLAS made as a compacted copy has no table of its own.
    pub fn refuse(&mut self) {
        self.refused += 1;
    }

    /// Records the passes that fill `slice` for a BLAS of `sources`. The pool
    /// is in UNORDERED_ACCESS; the streams are readable as for the build.
    pub fn record(
        &mut self,
        list: &ID3D12GraphicsCommandList4,
        geoms: &[D3D12_RAYTRACING_GEOMETRY_DESC],
        sources: &[Result<Source, &'static str>],
        slice: &PoolSlice,
    ) {
        // SAFETY: root views of buffers the flight pins through its fence; the
        // pass reads the bytes the build reads (rounded out to dwords) and
        // writes the dwords of `slice` only.
        unsafe {
            let nothing = self.nothing.GetGPUVirtualAddress();
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.pso);
            list.SetComputeRootUnorderedAccessView(4, self.pool.gpu);
            let mut at = sources.len() as u32;
            for (g, source) in sources.iter().enumerate() {
                let header_at = slice.at + g as u32;
                let s = match source {
                    Ok(s) => {
                        // SAFETY: a triangle geometry (it has a source).
                        let t = geoms[g].Anonymous.Triangles;
                        *self.formats.entry((t.VertexFormat.0, t.IndexFormat.0)).or_default() += 1;
                        *s
                    }
                    Err(why) => {
                        *self.closed.entry(why).or_default() += 1;
                        Source {
                            tris: 0,
                            vertices: 0,
                            stride: 0,
                            format: 0,
                            vb: nothing,
                            vshift: 0,
                            index: 0,
                            ib: 0,
                            ishift: 0,
                            transform: 0,
                        }
                    }
                };
                let header = if source.is_ok() { at } else { NONE };
                list.SetComputeRootShaderResourceView(1, s.vb);
                list.SetComputeRootShaderResourceView(2, if s.index != 0 { s.ib } else { nothing });
                list.SetComputeRootShaderResourceView(3, if s.transform != 0 { s.transform } else { nothing });
                let mut first = 0;
                loop {
                    let args = [
                        s.tris,
                        first,
                        s.vertices,
                        s.stride,
                        s.format,
                        s.vshift,
                        s.index,
                        s.ishift,
                        u32::from(s.transform != 0),
                        slice.at + at,
                        header_at,
                        header,
                    ];
                    list.SetComputeRoot32BitConstants(0, 12, args.as_ptr().cast(), 0);
                    list.Dispatch((s.tris - first).div_ceil(64).clamp(1, 65535), 1, 1);
                    self.passes += 1;
                    first = first.saturating_add(65535 * 64);
                    if first >= s.tris {
                        break;
                    }
                }
                at += s.tris;
                self.triangles += u64::from(s.tris);
            }
            debug_assert_eq!(at, slice.len);
        }
        self.blas += 1;
    }

    /// The pool goes from COMMON (decayed) to UNORDERED_ACCESS for a list.
    pub fn open(&self, list: &ID3D12GraphicsCommandList4) {
        // SAFETY: a buffer: COMMON at the start of every list.
        unsafe {
            list.ResourceBarrier(&[transition(
                &self.pool.buffer,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )])
        };
    }

    /// And back to a read state at the list's end (it decays to COMMON).
    pub fn close(pool: &Pool, list: &ID3D12GraphicsCommandList4) {
        // SAFETY: opened by this list.
        unsafe {
            list.ResourceBarrier(&[transition(
                &pool.buffer,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )])
        };
    }

    /// Once in ten seconds: what the pool holds and what it cost.
    pub fn log(&mut self) {
        if self.last_log.elapsed().as_secs() < 10 {
            return;
        }
        self.last_log = std::time::Instant::now();
        let p = &self.pool;
        tracing::info!(target: "victory_gpu::host",
            triangles = p.triangles.load(Relaxed), used_bytes = p.used.load(Relaxed) * 4,
            pool_bytes = u64::from(p.words) * 4, passes = self.passes, pass_triangles = self.triangles,
            pass_blas = self.blas, geometries_closed = self.closed.values().sum::<u64>(), closed = ?self.closed,
            refused = self.refused, formats = ?self.formats, "native RT hit normals");
    }

    /// (live triangles, live dwords, dispatches, geometries without normals, refused)
    #[cfg(test)]
    pub fn counts(&self) -> (u64, u64, u64, u64, u64) {
        let p = &self.pool;
        (p.triangles.load(Relaxed), p.used.load(Relaxed), self.passes, self.closed.values().sum(), self.refused)
    }
}
