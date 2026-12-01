use super::{Entry, capture::Checked, memory, memory::Memory};
use crate::host::{compile, transition};
use std::sync::{Arc, OnceLock};
use std::collections::HashMap;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{Interface, s};

pub(super) const SLOTS: usize = 65536;
pub(super) const TABLE_BYTES: u64 = SLOTS as u64 * 16;
/// With `VICTORY_NATIVE_RT_NORMALS=1` a table also holds, after its entries,
/// one dword per entry: the pool word of that BLAS's slice of normals.
pub(super) const TABLE_BYTES_NORMALS: u64 = TABLE_BYTES + SLOTS as u64 * 4;
pub(super) const PATCH_REPORT: u64 = 8 + SLOTS as u64 / 8;
pub(super) type Slot = (usize, u64, Arc<Entry>);

/// Bit in `cull_mask_cfg` selecting tag/set mode (`VICTORY_NATIVE_RT_CULL_MASK=tag:0x80`)
/// instead of clear mode (default: clear mask bit(s) on `TRIANGLE_CULL_DISABLE` instances).
pub(super) const CULL_MASK_TAG_MODE: u32 = 0x100;

fn parse_u8_mask(s: &str) -> Option<u8> {
    let s = s.trim();
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u8::from_str_radix(hex, 16).ok()
    } else if s.eq_ignore_ascii_case("1")
        || s.eq_ignore_ascii_case("on")
        || s.eq_ignore_ascii_case("true")
    {
        Some(0x80)
    } else if s.eq_ignore_ascii_case("0")
        || s.eq_ignore_ascii_case("off")
        || s.eq_ignore_ascii_case("false")
    {
        Some(0)
    } else {
        s.parse::<u8>().ok()
    }
}

pub(super) fn parse_cull_mask_cfg(raw: Option<&str>) -> u32 {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return 0;
    };
    let (tag_mode, rest) = if let Some(r) = s.strip_prefix("tag:").or_else(|| s.strip_prefix("TAG:"))
    {
        (true, r)
    } else {
        (false, s)
    };
    let mask = parse_u8_mask(rest).unwrap_or(0);
    if mask == 0 {
        0
    } else if tag_mode {
        CULL_MASK_TAG_MODE | u32::from(mask)
    } else {
        u32::from(mask)
    }
}

fn cull_mask_cfg() -> u32 {
    static CFG: OnceLock<u32> = OnceLock::new();
    *CFG.get_or_init(|| {
        parse_cull_mask_cfg(std::env::var("VICTORY_NATIVE_RT_CULL_MASK").ok().as_deref())
            | match face_mode() {
                Face::All => FACE_ALL,
                Face::Mirror => FACE_MIRROR,
                Face::DecodePlain => FACE_PLAIN,
                _ => 0,
            }
            | if std::env::var("VICTORY_NATIVE_RT_PLAIN").is_ok_and(|v| v == "0") { HIDE_PLAIN } else { 0 }
    })
}

/// Bits of `cull_mask_cfg` for `patch.hlsl` ([`face_mode`]): every instance's
/// `TRIANGLE_FRONT_COUNTERCLOCKWISE` turned over, or that of the instances whose
/// matrix turns space over (a negative determinant).
const FACE_ALL: u32 = 0x200;
const FACE_MIRROR: u32 = 0x400;
/// ... or that of the instances of BLASes with no decoded geometry.
const FACE_PLAIN: u32 = 0x800;
/// `VICTORY_NATIVE_RT_PLAIN=0` (diagnostics): the instances of BLASes with no
/// decoded geometry (skinned characters, among others) get mask 0: no ray
/// sees them.
const HIDE_PLAIN: u32 = 0x1000;

/// How the console's compressed geometry is given to DXR, and which face the
/// hardware calls front (`VICTORY_NATIVE_RT_FACE`; host only, the translations
/// stay as they are). Always (but under `0`): the quantized vertices in the
/// console's object space (the header's bias, scale and swizzle as a geometry
/// transform, [`super::geometry::dequantize`]; swizzle 0 is a mirror). Unset or
/// `decode` (the default): every compressed triangle's second and third vertex
/// swapped, unless bit 15 of the vertex stride (the console builder's flag for
/// the other winding) says otherwise; against the hardware's front face the
/// stream's order is the other way round (house r424/r425). `stream`: the
/// stream's order, the other winding only with bit 15 (as
/// `XboxBvhBuilder.dll::LoadTriangles` takes it). `0`: the UNORM16 words without the header and the stream's order
/// for every geometry (before 4a8eec34). `all` / `mirror` / `decode+plain`
/// (experiments, on the default): `TRIANGLE_FRONT_COUNTERCLOCKWISE` turned over
/// for every instance / those with a negative determinant / those whose BLAS
/// has no decoded geometry. The normals pass reads the decoded indices and the
/// transform, so the reflections' normals turn with the faces.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Face {
    Title,
    Stream,
    All,
    Mirror,
    Decode,
    DecodePlain,
}

/// Whether a compressed geometry's triangles go to DXR with the second and
/// third vertex swapped: its stride's flag (`flip`), turned over once more under
/// `VICTORY_NATIVE_RT_FACE=decode`; never under `0`.
pub(crate) fn swap_winding(flip: bool) -> bool {
    match face_mode() {
        Face::Title => false,
        Face::Decode => !flip,
        _ => flip,
    }
}

pub(crate) fn face_mode() -> Face {
    static MODE: OnceLock<Face> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_NATIVE_RT_FACE").as_deref() {
        Ok("0") => Face::Title,
        Ok("stream") => Face::Stream,
        Ok("all") => Face::All,
        Ok("mirror") => Face::Mirror,
        Ok("decode+plain") => Face::DecodePlain,
        _ => Face::Decode,
    })
}

pub(super) fn barrier(list: &ID3D12GraphicsCommandList4) {
    // SAFETY: default UAV union is a null pResource (all UAV/AS writes).
    unsafe {
        list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            ..Default::default()
        }])
    };
}

pub(super) fn write_upload(r: &ID3D12Resource, data: &[u8]) -> Checked<()> {
    write_upload_parts(r, &[data])
}

/// [`write_upload`] of `parts` one after the other.
pub(super) fn write_upload_parts(r: &ID3D12Resource, parts: &[&[u8]]) -> Checked<()> {
    let mut ptr = std::ptr::null_mut();
    // SAFETY: exact-size mapped upload. It is immutable from Unmap until retirement.
    unsafe {
        r.Map(0, Some(&D3D12_RANGE::default()), Some(&mut ptr))
            .map_err(|_| "map upload")?;
        let mut at = ptr.cast::<u8>();
        for data in parts {
            std::ptr::copy_nonoverlapping(data.as_ptr(), at, data.len());
            at = at.add(data.len());
        }
        r.Unmap(0, None);
    }
    Ok(())
}

pub(super) fn upload(mem: &mut Memory, data: &[u8]) -> Checked<ID3D12Resource> {
    let r = mem.buffer(
        data.len() as u64,
        D3D12_HEAP_TYPE_UPLOAD,
        D3D12_RESOURCE_STATE_GENERIC_READ,
        D3D12_RESOURCE_FLAG_NONE,
        memory::Class::Host,
    )?;
    write_upload(&r, data)?;
    Ok(r)
}

pub(super) fn read_bytes(r: &ID3D12Resource, size: usize) -> Checked<Vec<u8>> {
    let mut ptr = std::ptr::null_mut();
    // SAFETY: caller has verified completion of the producing fence.
    unsafe {
        r.Map(
            0,
            Some(&D3D12_RANGE {
                Begin: 0,
                End: size,
            }),
            Some(&mut ptr),
        )
        .map_err(|_| "map DXR report")?;
        let bytes = std::slice::from_raw_parts(ptr.cast(), size).to_vec();
        r.Unmap(0, Some(&D3D12_RANGE::default()));
        Ok(bytes)
    }
}

pub(super) struct Table {
    pub buf: ID3D12Resource,
    pub slots: Vec<Slot>,
}
impl Table {
    pub fn build(
        mem: &mut Memory,
        by_title: &HashMap<u64, Arc<Entry>>,
        words: &mut Vec<[u32; 4]>,
        free_bufs: &mut Vec<ID3D12Resource>,
        free_uploads: &mut Vec<ID3D12Resource>,
        normals: bool,
    ) -> Checked<(Arc<Self>, ID3D12Resource)> {
        // (`normals`: one engine's tables and their pooled buffers are all of one size)
        let mut slices = if normals { vec![super::normals::NONE; SLOTS] } else { Vec::new() };
        if words.len() != SLOTS {
            words.resize(SLOTS, [0; 4]);
        } else {
            words.fill([0; 4]);
        }
        let mut slots = Vec::new();
        for (&guest, entry) in by_title.iter().filter(|(_, e)| !e.top) {
            let key = guest >> 8;
            let lo = key as u32;
            let hi = (key >> 32) as u32;
            let mut h = lo ^ hi.wrapping_mul(0x9e3779b9);
            h ^= h >> 16;
            h = h.wrapping_mul(0x85ebca6b);
            h ^= h >> 13;
            h = h.wrapping_mul(0xc2b2ae35);
            h ^= h >> 16;
            let i = (0..128)
                .map(|n| (h as usize + n) & (SLOTS - 1))
                .find(|&i| words[i] == [0; 4])
                .ok_or("BLAS hash probe limit")?;
            // (bit 0, free in a 256-byte aligned address: a plain BLAS, [`Entry::plain`])
            let gpu = entry.storage.gpu | u64::from(entry.plain);
            words[i] = [lo, hi, gpu as u32, (gpu >> 32) as u32];
            if let (Some(word), Some(slice)) = (slices.get_mut(i), &entry.normals) {
                *word = slice.at;
            }
            slots.push((i, guest, entry.clone()));
        }
        // SAFETY: no padding in arrays of four u32s. The shader reads little-endian words.
        let bytes = unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), words.len() * 16) };
        // SAFETY: dwords as bytes.
        let more = unsafe { std::slice::from_raw_parts(slices.as_ptr().cast::<u8>(), slices.len() * 4) };
        let staging = match free_uploads.pop() {
            Some(buf) => {
                if let Err(why) = write_upload_parts(&buf, &[bytes, more]) {
                    free_uploads.push(buf);
                    return Err(why);
                }
                buf
            }
            None if normals => {
                let r = mem.buffer(
                    TABLE_BYTES_NORMALS,
                    D3D12_HEAP_TYPE_UPLOAD,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    D3D12_RESOURCE_FLAG_NONE,
                    memory::Class::Host,
                )?;
                write_upload_parts(&r, &[bytes, more])?;
                r
            }
            None => upload(mem, bytes)?,
        };
        let buf = match free_bufs.pop() {
            Some(buf) => buf,
            None => match mem.buffer(
                if normals { TABLE_BYTES_NORMALS } else { TABLE_BYTES },
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_FLAG_NONE,
                memory::Class::Table,
            ) {
                Ok(buf) => buf,
                Err(why) => {
                    if free_uploads.len() < 4 {
                        free_uploads.push(staging);
                    }
                    return Err(why);
                }
            },
        };
        Ok((Arc::new(Table { buf, slots }), staging))
    }
}

pub(super) struct Patcher {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}
impl Patcher {
    pub fn new(dev: &ID3D12Device5) -> Checked<Self> {
        Self::make(dev, false)
    }

    /// `normals`: the compilation that also writes the TLAS's instance
    /// table ([`Patcher::record`]'s `normals`).
    pub fn make(dev: &ID3D12Device5, normals: bool) -> Checked<Self> {
        let source = if normals {
            concat!("#define NORMALS 1
", include_str!("patch.hlsl"))
        } else {
            include_str!("patch.hlsl")
        };
        let code = compile(source, s!("main"), s!("cs_5_1"))
            .map_err(|_| "compile instance patcher")?;
        // SAFETY: embedded root signature, bytecode lives through PSO creation.
        unsafe {
            let root: ID3D12RootSignature = dev
                .CreateRootSignature(0, &code)
                .map_err(|_| "patch root signature")?;
            let pso = dev
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .map_err(|_| "patch compute PSO")?;
            Ok(Self { root, pso })
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &self,
        list: &ID3D12GraphicsCommandList4,
        count: u32,
        src: u64,
        table: &Table,
        dst: &ID3D12Resource,
        stats: u64,
        // The pool's address (in UNORDERED_ACCESS) and the pool word of the
        // TLAS's instance table: only for the compilation with normals.
        normals: Option<(u64, u32)>,
    ) {
        let cull_cfg = cull_mask_cfg();
        // SAFETY: root views are sized by the checked allocations; parent flight pins all four.
        // Pooled `dst` enters in COMMON (new or decayed from NON_PIXEL_SHADER_RESOURCE) and
        // exits in NON_PIXEL_SHADER_RESOURCE (decays back to COMMON after ExecuteCommandLists).
        unsafe {
            list.ResourceBarrier(&[transition(
                dst,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.pso);
            list.SetComputeRootShaderResourceView(1, src);
            list.SetComputeRootShaderResourceView(2, table.buf.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(3, dst.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(4, stats);
            if let Some((pool, _)) = normals {
                list.SetComputeRootUnorderedAccessView(5, pool);
            }
            for first in (0..count).step_by(65535 * 64) {
                let args = [count, first, cull_cfg, normals.map_or(0, |n| n.1)];
                let n = if normals.is_some() { 4 } else { 3 };
                list.SetComputeRoot32BitConstants(0, n, args.as_ptr().cast(), 0);
                list.Dispatch((count - first).div_ceil(64).min(65535), 1, 1);
            }
            list.ResourceBarrier(&[transition(
                dst,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
        }
    }
}

/// The passes that turn a typeless index stream into R32 triangles before the
/// build ([`super::geometry::Expand`]): `decode.hlsl` for the compressed
/// meshlet stream, `clamp.hlsl` for the plain-index experiment.
pub(super) struct Expander {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}
impl Expander {
    pub fn new(dev: &ID3D12Device5, decode: bool) -> Checked<Self> {
        let source = if decode {
            include_str!("decode.hlsl")
        } else {
            include_str!("clamp.hlsl")
        };
        let code = compile(source, s!("main"), s!("cs_5_1"))
            .map_err(|_| "compile index expansion")?;
        // SAFETY: embedded root signature, bytecode lives through PSO creation.
        unsafe {
            let root: ID3D12RootSignature = dev
                .CreateRootSignature(0, &code)
                .map_err(|_| "expansion root signature")?;
            let pso = dev
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .map_err(|_| "expansion compute PSO")?;
            Ok(Self { root, pso })
        }
    }

    /// Records the pass writing `e.tris * 12` bytes at `dst` (a UAV until the
    /// caller's barrier); `report` gets the count of triangles made degenerate.
    pub fn record(
        &self,
        list: &ID3D12GraphicsCommandList4,
        e: &super::geometry::Expand,
        dst: u64,
        report: u64,
    ) {
        let last = if e.decode { e.len } else { u32::from(e.wide) };
        // SAFETY: `e.src` was bound for the bytes the pass may read (rounded up to 4),
        // `dst` holds `tris * 12`; the flight pins both through its fence.
        unsafe {
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.pso);
            list.SetComputeRootShaderResourceView(1, e.src);
            list.SetComputeRootUnorderedAccessView(2, dst);
            list.SetComputeRootUnorderedAccessView(3, report);
            for first in (0..e.tris).step_by(65535 * 64) {
                let args = [e.tris, e.vertices, e.shift, last, first];
                list.SetComputeRoot32BitConstants(0, 5, args.as_ptr().cast(), 0);
                list.Dispatch((e.tris - first).div_ceil(64).min(65535), 1, 1);
            }
        }
    }
}

/// The readback buffer carries only postbuild sizes, patch audit data and GPU timestamps.
/// The host never round-trips a vertex or instance to build a TLAS.
pub(super) struct Commands {
    pub alloc: ID3D12CommandAllocator,
    pub list: ID3D12GraphicsCommandList4,
    pub report: ID3D12Resource,
    pub read: ID3D12Resource,
    zero: ID3D12Resource,
    timestamps: ID3D12QueryHeap,
    pub capacity: u64,
}

impl Commands {
    pub fn new(mem: &mut Memory, capacity: u64) -> Checked<Self> {
        let report = mem.buffer(
            capacity,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            memory::Class::Report,
        )?;
        let read = mem.buffer(
            capacity,
            D3D12_HEAP_TYPE_READBACK,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_FLAG_NONE,
            memory::Class::Host,
        )?;
        let zero = upload(mem, &vec![0; capacity as usize])?;
        // SAFETY: direct command list with matching allocator, closed for reset below.
        unsafe {
            let alloc = mem
                .dev
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .map_err(|_| "DXR allocator")?;
            let list: ID3D12GraphicsCommandList4 = mem
                .dev
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .map_err(|_| "DXR command list")?;
            list.Close().map_err(|_| "close new DXR list")?;
            let mut timestamps = None;
            mem.dev
                .CreateQueryHeap(
                    &D3D12_QUERY_HEAP_DESC {
                        Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                        Count: 2,
                        NodeMask: 0,
                    },
                    &mut timestamps,
                )
                .map_err(|_| "DXR timestamp heap")?;
            Ok(Self {
                alloc,
                list,
                report,
                read,
                zero,
                timestamps: timestamps.ok_or("null query heap")?,
                capacity,
            })
        }
    }

    pub fn begin(&self, size: u64) -> Checked<()> {
        // SAFETY: the allocator and reusable report are fence-retired. Every report
        // list explicitly leaves the buffer COMMON, including across Execute boundaries.
        unsafe {
            self.alloc
                .Reset()
                .and_then(|()| self.list.Reset(&self.alloc, None))
                .map_err(|_| "DXR list reset")?;
            self.list
                .EndQuery(&self.timestamps, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            self.list.ResourceBarrier(&[transition(
                &self.report,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            self.list
                .CopyBufferRegion(&self.report, 0, &self.zero, 0, size);
            self.list.ResourceBarrier(&[transition(
                &self.report,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
            barrier(&self.list);
        }
        Ok(())
    }
    pub fn finish(&self, size: u64) -> Checked<ID3D12CommandList> {
        unsafe {
            self.list.ResourceBarrier(&[transition(
                &self.report,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            self.list
                .CopyBufferRegion(&self.read, 0, &self.report, 0, size);
            self.list.ResourceBarrier(&[transition(
                &self.report,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
            self.list
                .EndQuery(&self.timestamps, D3D12_QUERY_TYPE_TIMESTAMP, 1);
            self.list.ResolveQueryData(
                &self.timestamps,
                D3D12_QUERY_TYPE_TIMESTAMP,
                0,
                2,
                &self.read,
                0,
            );
            self.list.Close().map_err(|_| "close DXR command list")?;
            self.list.cast().map_err(|_| "DXR list interface")
        }
    }
}
