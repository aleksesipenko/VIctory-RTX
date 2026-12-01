// VICTORY_NATIVE_RT_DECODE: the console's compressed meshlet index stream (R16_TYPELESS)
// expanded into R32 triangle-list indices. Stream (byte offsets from its start):
//   0  u16 clusters, u16 flags; 4 u32 triangles; 8 u32 vertex-list entries
//   12 per cluster 16 bytes: u32 (vertices - 1) in bits 0-6, (triangles - 1) in bits 7-14;
//      u32 vertex-list base (bits 0-15), triangle base (bits 16-31); 8 bytes not needed here
//   then per triangle a u32: three local vertex numbers in bits 0-6, 7-13, 14-20, the
//      cluster in bits 21-31
//   then the vertex list: u16 vertex indices, `base + local` of the triangle's cluster.
// One thread a triangle. Anything out of range (header, cluster, local number, list entry,
// vertex index, or a read past `len`) makes the triangle (0, 0, 0) and is counted in report[0].
#define RS "RootConstants(num32BitConstants=5, b0), SRV(t0), UAV(u0), UAV(u1)"
cbuffer Params : register(b0) { uint tris; uint vertices; uint shift; uint len; uint first; };
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
RWByteAddressBuffer report : register(u1);

uint load16(uint at) {
    // (bit 8 of `shift`: the second and third vertex swapped; `commands::swap_winding`)
    uint a = (shift & 3u) + at;
    uint w = src.Load(a & ~3u);
    return (a & 2u) != 0u ? (w >> 16u) : (w & 0xffffu);
}

uint load32(uint at) {
    return load16(at) | (load16(at + 2u) << 16u);
}

[RootSignature(RS)]
[numthreads(64,1,1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint t = first + tid.x;
    if (t >= tris) {
        return;
    }
    uint3 v = uint3(0u, 0u, 0u);
    bool ok = len >= 12u;
    uint clusters = 0u;
    uint listed = 0u;
    if (ok) {
        clusters = load32(0u) & 0xffffu;
        listed = load32(8u);
        ok = load32(4u) == tris && clusters != 0u && clusters <= tris && listed <= 3u * tris + 128u;
    }
    uint tri_at = 12u + 16u * clusters;
    uint list_at = tri_at + 4u * tris;
    ok = ok && list_at + 2u * listed <= len;
    if (ok) {
        uint w = load32(tri_at + 4u * t);
        uint c = w >> 21u;
        ok = c < clusters;
        if (ok) {
            uint nv = (load32(12u + 16u * c) & 0x7fu) + 1u;
            uint base = load32(16u + 16u * c) & 0xffffu;
            uint3 l = uint3(w & 0x7fu, (w >> 7u) & 0x7fu, (w >> 14u) & 0x7fu);
            ok = all(l < nv) && base + nv <= listed;
            if (ok) {
                v = uint3(load16(list_at + 2u * (base + l.x)),
                          load16(list_at + 2u * (base + l.y)),
                          load16(list_at + 2u * (base + l.z)));
                ok = all(v < vertices);
            }
        }
    }
    if ((shift & 0x100u) != 0u) {
        v = v.xzy;
    }
    if (!ok) {
        v = uint3(0u, 0u, 0u);
        report.InterlockedAdd(0u, 1u);
    }
    dst.Store3(t * 12u, v);
}
