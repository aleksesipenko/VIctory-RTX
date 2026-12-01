// VICTORY_NATIVE_RT_NORMALS: one packed geometric normal per triangle of one BLAS geometry,
// from exactly what the build is given (vertices, indices, formats, stride, transform), in
// DXR's primitive order: word `dst + k` of the pool is triangle k's
// normalize(cross(v1 - v0, v2 - v0)) in the BLAS's object space.
//
// Packing (octahedral, 16 + 16 bits; `pack` below):
//   p = n / (|n.x| + |n.y| + |n.z|)
//   e = p.xy                                   if p.z >= 0
//   e = (1 - |p.yx|) * (p.xy >= 0 ? 1 : -1)    otherwise
//   q = uint2(saturate(e * 0.5 + 0.5) * 65534 + 0.5)     (0 ..= 65534 each: e = 0 is 32767)
//   word = q.x | q.y << 16
// 0xffffffff is never a normal (q stops at 65534): "no normal" (a degenerate or non-finite
// triangle, an index past the vertex count, a triangle the decode pass failed closed as
// (0, 0, 0), a geometry without triangles or of a format not read here).
// Unpacking: e = float2(word & 0xffff, word >> 16) / 32767 - 1; n = (e, 1 - |e.x| - |e.y|);
//   if n.z < 0: n.xy = (1 - |n.yx|) * (n.xy >= 0 ? 1 : -1); n = normalize(n).
//
// Thread 0 of a geometry's first dispatch also writes the geometry's word of the BLAS's
// slice header (`header` at word `header_at`): the first triangle's word relative to the
// slice, or 0xffffffff.
#define RS "RootConstants(num32BitConstants=12, b0), SRV(t0), SRV(t1), SRV(t2), UAV(u0)"
cbuffer Params : register(b0) {
    uint tris;        // triangles of the geometry
    uint first;       // first triangle of this dispatch
    uint vertices;    // VertexCount
    uint stride;      // bytes
    uint format;      // kind | components << 8 (kinds below)
    uint vshift;      // the vertex stream begins this many bytes into t0
    uint index;       // 0: none, 2: R16_UINT, 4: R32_UINT
    uint ishift;      // the index stream begins this many bytes into t1
    uint transformed; // t2 holds the geometry's 3x4 transform
    uint dst;         // pool word of triangle 0
    uint header_at;
    uint header;
};
ByteAddressBuffer vb : register(t0);
ByteAddressBuffer ib : register(t1);
ByteAddressBuffer xf : register(t2);
RWByteAddressBuffer pool : register(u0);

#define KIND_FLOAT32 1u
#define KIND_FLOAT16 2u
#define KIND_SNORM16 3u
#define KIND_UNORM16 4u
#define KIND_SNORM8 5u
#define KIND_UNORM8 6u
#define KIND_UNORM10 7u

uint vb16(uint a) {
    uint w = vb.Load(a & ~3u);
    return (a & 2u) != 0u ? (w >> 16u) : (w & 0xffffu);
}
uint vb8(uint a) {
    return (vb.Load(a & ~3u) >> ((a & 3u) * 8u)) & 0xffu;
}
uint ib16(uint a) {
    uint w = ib.Load(a & ~3u);
    return (a & 2u) != 0u ? (w >> 16u) : (w & 0xffffu);
}

float3 vertex(uint i) {
    uint a = vshift + i * stride;
    uint kind = format & 0xffu;
    bool three = (format >> 8u) == 3u;
    float3 p = float3(0.0, 0.0, 0.0);
    if (kind == KIND_FLOAT32) {
        p.x = asfloat(vb.Load(a));
        p.y = asfloat(vb.Load(a + 4u));
        if (three) p.z = asfloat(vb.Load(a + 8u));
    } else if (kind == KIND_UNORM10) {
        uint w = vb.Load(a);
        p = float3(w & 1023u, (w >> 10u) & 1023u, (w >> 20u) & 1023u) / 1023.0;
    } else if (kind == KIND_SNORM8 || kind == KIND_UNORM8) {
        uint3 w = uint3(vb8(a), vb8(a + 1u), three ? vb8(a + 2u) : 0u);
        if (kind == KIND_UNORM8) {
            p = float3(w) / 255.0;
        } else {
            p = max(float3((int3)(w << 24u) >> 24) / 127.0, -1.0);
        }
    } else {
        uint3 w = uint3(vb16(a), vb16(a + 2u), three ? vb16(a + 4u) : 0u);
        if (kind == KIND_FLOAT16) {
            p = f16tof32(w);
        } else if (kind == KIND_UNORM16) {
            p = float3(w) / 65535.0;
        } else {
            p = max(float3((int3)(w << 16u) >> 16) / 32767.0, -1.0);
        }
    }
    if (transformed != 0u) {
        float4 r0 = asfloat(xf.Load4(0u));
        float4 r1 = asfloat(xf.Load4(16u));
        float4 r2 = asfloat(xf.Load4(32u));
        p = float3(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w);
    }
    return p;
}

uint pack(float3 n) {
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    float2 e = n.xy;
    if (n.z < 0.0) {
        e = (1.0 - abs(n.yx)) * float2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
    }
    uint2 q = (uint2)(saturate(e * 0.5 + 0.5) * 65534.0 + 0.5);
    return q.x | (q.y << 16u);
}

[RootSignature(RS)]
[numthreads(64,1,1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint t = first + tid.x;
    if (t == 0u) {
        pool.Store(header_at * 4u, header);
    }
    if (t >= tris) {
        return;
    }
    uint3 v = uint3(3u * t, 3u * t + 1u, 3u * t + 2u);
    if (index == 2u) {
        uint a = ishift + 6u * t;
        v = uint3(ib16(a), ib16(a + 2u), ib16(a + 4u));
    } else if (index == 4u) {
        v = ib.Load3(ishift + 12u * t);
    }
    uint word = 0xffffffffu;
    if (all(v < vertices)) {
        float3 p0 = vertex(v.x);
        // (precise: a fused multiply-add leaves the rounding of a product in the cross
        // product of two equal edges, and a triangle of no area would get a normal)
        precise float3 a = vertex(v.y) - p0;
        precise float3 b = vertex(v.z) - p0;
        precise float3 n = float3(a.y * b.z, a.z * b.x, a.x * b.y) - float3(a.z * b.y, a.x * b.z, a.y * b.x);
        // (scaled first: the square of a large or tiny cross product leaves the floats)
        float m = max(abs(n.x), max(abs(n.y), abs(n.z)));
        if (m > 0.0 && m < 3.0e38) {
            n /= m;
            word = pack(n / sqrt(dot(n, n)));
        }
    }
    pool.Store((dst + t) * 4u, word);
}
