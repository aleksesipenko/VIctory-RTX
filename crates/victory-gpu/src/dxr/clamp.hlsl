// VICTORY_NATIVE_RT_TYPELESS_AS_UINT=1: a typeless (R16/R32) index stream taken as plain
// triangle-list indices. Each thread reads one triangle's three indices and writes them as
// R32 to the sidecar's own buffer; a triangle with any index >= vertices becomes (0, 0, 0),
// degenerate, so the BLAS build never fetches a vertex out of range. The number of such
// triangles is added to report[0].
#define RS "RootConstants(num32BitConstants=5, b0), SRV(t0), UAV(u0), UAV(u1)"
cbuffer Params : register(b0) { uint tris; uint vertices; uint shift; uint wide; uint first; };
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
RWByteAddressBuffer report : register(u1);

uint index_at(uint k) {
    if (wide != 0u) {
        return src.Load(shift + k * 4u);
    }
    uint at = shift + k * 2u;
    uint w = src.Load(at & ~3u);
    return (at & 2u) != 0u ? (w >> 16u) : (w & 0xffffu);
}

[RootSignature(RS)]
[numthreads(64,1,1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint t = first + tid.x;
    if (t >= tris) {
        return;
    }
    uint3 v = uint3(index_at(t * 3u), index_at(t * 3u + 1u), index_at(t * 3u + 2u));
    if (any(v >= vertices)) {
        v = uint3(0u, 0u, 0u);
        report.InterlockedAdd(0u, 1u);
    }
    dst.Store3(t * 12u, v);
}
