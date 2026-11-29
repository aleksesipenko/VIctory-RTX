//! Opt-in dump of the console's typeless (R16/R32_TYPELESS) triangle index
//! streams: the raw material the compressed meshlet format (`decode.hlsl`)
//! was reversed from, and for checking it against new titles or scenes.
//! The directory must lie outside the repository (`docs/asset-policy.md`).
//!
//! `VICTORY_NATIVE_RT_DUMP_INDICES=<dir>[,<max streams>]` (default 64): each
//! such triangle geometry the builder hook sees is written once (deduplicated
//! by index VA, index count and format) as `<dir>/idx_NNNN_<index va>.bin`,
//! with a line in `<dir>/streams.tsv`. The bytes come two ways:
//! - CPU: title memory at record time, through the runtime's own reader
//!   ([`crate::host::read_there`]: lazily mapped and soft views, which a
//!   plain `ReadProcessMemory` cannot read);
//! - GPU: the host copy the sidecar binds for the build (`shadow::dxr_input`,
//!   refreshed with the list like any input), copied on the card into a
//!   readback buffer at the start of the sidecar's batch, written to the file
//!   when its fence completes.
//!
//! Unset: one `OnceLock` read per op.
//!
//! File layout (version 2), little endian: a 256-byte header, then the
//! sections in this order, lengths as in the header:
//! CPU index, CPU vertex, transform, GPU index, GPU vertex.
//! ```text
//! 0x00 magic "VRTIDX02"        0x08 u32 header size (256)  0x0c u32 version (2)
//! 0x10 u32 index format (raw)  0x14 u32 index format (pc)  0x18 u32 index count
//! 0x1c u32 vertex format (raw) 0x20 u32 vertex format (pc) 0x24 u32 vertex count
//! 0x28 u32 geometry flags      0x2c u32 geometry index     0x30 u32 geometries in BLAS
//! 0x34 u32 build flags         0x38 u64 index VA           0x40 u64 vertex VA
//! 0x48 u64 vertex stride       0x50 u64 transform VA       0x58 u64 BLAS dest VA
//! 0x60 u64 index bytes nominal (count * 2 or 4)
//! 0x68 u64 CPU index section   0x70 u64 vertex bytes nominal (span)
//! 0x78 u64 CPU vertex section  0x80 u64 transform section (0 or 48)
//! 0x88 u64 GPU index section   0x90 u64 GPU vertex section
//! 0x98 u64 CPU index bytes that were readable (the rest of its section is 0)
//! 0xa0 u64 CPU vertex bytes that were readable
//! 0xa8 u64 index offset in its host copy  0xb0 u64 vertex offset in its host copy
//! rest zero
//! ```
//! The index sections cover at least [`INDEX_MIN`] bytes (in case the stream
//! is longer than `index_count` says; the GPU one only as far as the host
//! copy reaches), the vertex ones at most [`VERTEX_CAP`].
use super::capture::{Geometry, Inputs, Op};
use crate::host::HostList;
use std::collections::HashSet;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

const HEADER: usize = 256;
const INDEX_MIN: u64 = 1 << 20;
const INDEX_CAP: u64 = 16 << 20;
const VERTEX_CAP: u64 = 4 << 20;

pub(super) struct Config {
    dir: PathBuf,
    max: usize,
}

pub(super) fn parse(raw: &str) -> Option<Config> {
    let raw = raw.trim();
    if raw.is_empty() {
        return None;
    }
    // A Windows path has no comma of its own here; the last comma splits the count off.
    let (dir, max) = match raw.rsplit_once(',') {
        Some((d, n)) if n.trim().parse::<usize>().is_ok() => (d, n.trim().parse().unwrap()),
        _ => (raw, 64),
    };
    Some(Config {
        dir: PathBuf::from(dir.trim()),
        max,
    })
}

fn config() -> Option<&'static Config> {
    static CFG: OnceLock<Option<Config>> = OnceLock::new();
    CFG.get_or_init(|| {
        let c = parse(&std::env::var("VICTORY_NATIVE_RT_DUMP_INDICES").ok()?)?;
        // (derived from the title: never inside the repository, docs/asset-policy.md)
        if let Err(e) = victory_core::ensure_outside_repo(&c.dir) {
            tracing::warn!(target:"victory_gpu::host", dir=%c.dir.display(), %e, "native RT index dump off");
            return None;
        }
        if let Err(e) = std::fs::create_dir_all(&c.dir) {
            tracing::warn!(target:"victory_gpu::host", dir=%c.dir.display(), %e, "native RT index dump off");
            return None;
        }
        tracing::info!(target:"victory_gpu::host", dir=%c.dir.display(), max=c.max, "native RT index dump on");
        Some(c)
    })
    .as_ref()
}

static DONE: AtomicBool = AtomicBool::new(false);
static SEEN: Mutex<Option<(HashSet<(u64, u32, u32)>, usize)>> = Mutex::new(None);

/// Index element size of a typeless index format, else `None`.
pub(super) fn typeless(format: u32) -> Option<u64> {
    match crate::resource::pc_format(format) {
        53 => Some(2),
        39 => Some(4),
        _ => None,
    }
}

/// A range of a host copy to read back on the card.
pub(super) struct Source {
    pub buffer: ID3D12Resource,
    pub offset: u64,
    pub len: u64,
}

/// One stream on its way to a file: the header and CPU sections are made,
/// the GPU sections follow once the sidecar's batch has run.
pub(super) struct Pending {
    name: String,
    header: Vec<u8>,
    cpu: Vec<u8>,
    line: String,
    /// Index, then vertex.
    pub gpu: [Option<Source>; 2],
}

/// The host copy the sidecar binds for `[va, va + nominal)` (found and
/// refreshed with `list` exactly as the build's own inputs are), read as far
/// as `want` where the copy reaches (beyond `nominal`: whatever it holds).
fn bound(list: &HostList, va: u64, nominal: u64, want: u64) -> Option<Source> {
    if va == 0 || nominal == 0 {
        return None;
    }
    let s = crate::shadow::dxr_input(va, nominal)?;
    let off = s.offset(va);
    let room = s.left(va).min(s.width().checked_sub(off)?);
    if room < nominal {
        return None;
    }
    s.refresh(list, va, nominal);
    let len = want.max(nominal).min(room).next_multiple_of(4).min(room);
    Some(Source {
        buffer: s.buffer.clone(),
        offset: off,
        len,
    })
}

fn read(va: u64, len: u64) -> (Vec<u8>, u64) {
    if va == 0 || len == 0 {
        return (vec![], 0);
    }
    let mut out = vec![0u8; len as usize];
    let got = crate::host::read_there(va as *const u8, &mut out);
    (out, got as u64)
}

/// Called for every op at record time; returns at once unless the dump is on.
pub(super) fn observe(op: &Op, list: &HostList) -> Vec<Pending> {
    let mut out = Vec::new();
    let Some(cfg) = config() else { return out };
    if DONE.load(Relaxed) {
        return out;
    }
    let Op::Build(b) = op else { return out };
    let Ok(Inputs::Blas(specs)) = &b.inputs else {
        return out;
    };
    for (i, g) in specs.iter().enumerate() {
        let Geometry::Triangles(flags, t) = g else {
            continue;
        };
        let Some(elem) = typeless(t.index_format) else {
            continue;
        };
        if t.index_count == 0 || t.index_buffer == 0 {
            continue;
        }
        let n = {
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            let (set, n) = seen.get_or_insert_with(Default::default);
            if *n >= cfg.max {
                DONE.store(true, Relaxed);
                tracing::info!(target:"victory_gpu::host", streams=*n, "native RT index dump complete");
                return out;
            }
            if !set.insert((t.index_buffer, t.index_count, t.index_format)) {
                continue;
            }
            *n += 1;
            *n - 1
        };
        let index_nominal = u64::from(t.index_count) * elem;
        let index_want = index_nominal.max(INDEX_MIN).min(INDEX_CAP);
        let vertex_nominal = u64::from(t.vertex_count).saturating_mul(t.vertex_buffer_stride);
        let vertex_want = vertex_nominal.min(VERTEX_CAP);
        let (index, index_got) = read(t.index_buffer, index_want);
        let (vertex, vertex_got) = read(t.vertex_buffer_va, vertex_want);
        let (transform, _) = read(t.transform3x4, 48);
        let gpu = [
            bound(list, t.index_buffer, index_nominal, index_want),
            bound(list, t.vertex_buffer_va, vertex_want, vertex_want),
        ];
        let glen = |s: &Option<Source>| s.as_ref().map_or(0, |s| s.len);
        let goff = |s: &Option<Source>| s.as_ref().map_or(u64::MAX, |s| s.offset);
        let mut h = Vec::with_capacity(HEADER);
        h.extend_from_slice(b"VRTIDX02");
        for v in [
            HEADER as u32,
            2,
            t.index_format,
            crate::resource::pc_format(t.index_format),
            t.index_count,
            t.vertex_format,
            crate::resource::pc_format(t.vertex_format),
            t.vertex_count,
            *flags,
            i as u32,
            specs.len() as u32,
            b.desc.inputs.flags,
        ] {
            h.extend_from_slice(&v.to_le_bytes());
        }
        for v in [
            t.index_buffer,
            t.vertex_buffer_va,
            t.vertex_buffer_stride,
            t.transform3x4,
            b.desc.dest_va,
            index_nominal,
            index.len() as u64,
            vertex_nominal,
            vertex.len() as u64,
            transform.len() as u64,
            glen(&gpu[0]),
            glen(&gpu[1]),
            index_got,
            vertex_got,
            goff(&gpu[0]),
            goff(&gpu[1]),
        ] {
            h.extend_from_slice(&v.to_le_bytes());
        }
        debug_assert_eq!(h.len(), 0xb8);
        h.resize(HEADER, 0);
        let name = format!("idx_{n:04}_{:012x}.bin", t.index_buffer);
        let line = format!(
            "{name}\t{}\t{}\t{:#x}\t{}\t{}\t{}\t{:#x}\t{}\t{:#x}\t{}\t{}\t{}\t{}\t{}\t{}\t",
            t.index_format,
            t.index_count,
            t.index_buffer,
            t.vertex_format,
            t.vertex_count,
            t.vertex_buffer_stride,
            t.vertex_buffer_va,
            i,
            b.desc.dest_va,
            specs.len(),
            index_got,
            vertex_got,
            glen(&gpu[0]),
            glen(&gpu[1]),
            words(&index[..index.len().min(32)]),
        );
        let mut cpu = index;
        cpu.extend_from_slice(&vertex);
        cpu.extend_from_slice(&transform);
        out.push(Pending {
            name,
            header: h,
            cpu,
            line,
            gpu,
        });
    }
    out
}

fn words(bytes: &[u8]) -> String {
    let w: Vec<String> = bytes
        .chunks_exact(2)
        .map(|w| format!("{:04x}", u16::from_le_bytes([w[0], w[1]])))
        .collect();
    w.join(" ")
}

impl Pending {
    /// Writes the file; `gpu` are the read-back sections (index, vertex),
    /// empty where none was read.
    pub(super) fn write(self, gpu: [Vec<u8>; 2]) {
        let Some(cfg) = config() else { return };
        let mut header = self.header;
        // What was read back may be shorter than asked (a failed readback).
        header[0x88..0x90].copy_from_slice(&(gpu[0].len() as u64).to_le_bytes());
        header[0x90..0x98].copy_from_slice(&(gpu[1].len() as u64).to_le_bytes());
        let first = words(&gpu[0][..gpu[0].len().min(32)]);
        let write = || -> std::io::Result<()> {
            let mut f = std::fs::File::create(cfg.dir.join(&self.name))?;
            f.write_all(&header)?;
            f.write_all(&self.cpu)?;
            f.write_all(&gpu[0])?;
            f.write_all(&gpu[1])?;
            let tsv = cfg.dir.join("streams.tsv");
            let fresh = !tsv.exists();
            let mut s = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(tsv)?;
            if fresh {
                s.write_all(
                    b"file\tidx_fmt\tidx_count\tidx_va\tvtx_fmt\tvtx_count\tstride\tvtx_va\tgeom\tblas_va\tgeoms\tcpu_idx_read\tcpu_vtx_read\tgpu_idx\tgpu_vtx\tcpu_first_u16\tgpu_first_u16\n",
                )?;
            }
            s.write_all(format!("{}{first}\n", self.line).as_bytes())
        };
        if let Err(e) = write() {
            tracing::warn!(target:"victory_gpu::host", %e, "native RT index dump failed, off");
            DONE.store(true, Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dxr_dump_parse() {
        assert!(parse("").is_none());
        let c = parse(r"C:\dumps\rt").unwrap();
        assert_eq!((c.dir, c.max), (PathBuf::from(r"C:\dumps\rt"), 64));
        let c = parse(r"C:\dumps\rt, 200").unwrap();
        assert_eq!((c.dir, c.max), (PathBuf::from(r"C:\dumps\rt"), 200));
        assert_eq!(typeless(53), Some(2));
        assert_eq!(typeless(39), Some(4));
        assert_eq!(typeless(57), None);
        assert_eq!(words(&[1, 0, 0, 0x80]), "0001 8000");
    }
}
