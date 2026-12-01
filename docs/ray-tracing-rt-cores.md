# The title's ray tracing on RT cores (DXR 1.1 RayQuery, opt-in)

Status, 2026-11-30: **off by default.** With `VICTORY_NATIVE_RT=1` (launcher: `-RayTracing`) the title's
indirect light, reflections and ray-traced shadows run on the card's ray-tracing hardware: every traversal of the
trace programs a house or city frame runs is a ray query, but `CS_TraceShadowRays_Checkerboard`. Measured on one
RTX 4090 under Windows only. It costs about half the frame rate in the city and about a third in a house
(numbers below).

The code is a port of the work of **aleksesipenko** in
[VIctory-RTX](https://github.com/aleksesipenko/VIctory-RTX) (GPL-3.0), which builds on
**maren-halv**'s VIctory-DXR (GPL-3.0; the ABI of the title's builder, the instance patching and the ray loop
policy). Ported commits: d9e411e, 32a6462, 6bfcaee/32f6686, 41d8a1e, 16d0f76, c695a0f (799fba8), 3e75555,
123009c, 43e5a29, bbc3f6c. New here: the decoder for the console's compressed index streams, wave64 trace
programs, the texture queue keeping room for the structures, and the launcher switch. Since the first version of
this pull request: the root-word guard (no peeled query had ever started in 21 programs), all five traversals of the
binned screen-probe trace, the gather programs' AnyHit traversals, every shared-form traversal of a program
(the sun's and the distant shadows), the reflection traces with a hit normal from the host, and the lane-mask fix
of soldier16 (fdd64a29) for three `CS_RaytracingResolve` programs.

## How it works

[fork-ray-tracing.md](fork-ray-tracing.md) says what the title does: its traversal loops are ordinary compute code
over structures in the console GPU's own node format, built by the title's `XboxBvhBuilder.dll`. This path does not
emulate that. It does two things instead:

1. **The builder's calls become host DXR builds (`crates/victory-gpu/src/dxr*`).** `victory-hle`'s
   `modules/bvh_builder.rs` checks the seven exports of the title's `XboxBvhBuilder.dll` and wraps the build, copy
   and rehydrate calls. Each batch is captured, the title's list is cut at the call (`list::queue_dxr`; with
   `VICTORY_THIN=1` one more stream op), and the host sends the batch to a sidecar right after the part that
   produced its inputs, on the same queue: bottom levels from the title's triangles, top levels from its
   instances (patched to host addresses, `dxr/patch.hlsl`), compaction, copies and rehydration. A top level is
   reused in place where it can be. A title view of a structure becomes a view of the sidecar's top level with the
   same guest address (`descriptor/host/native.rs`; the empty one until it is built), and those slots are pointed
   at the newest one before each submission.
2. **The traversal loops become `RayQuery` (`crates/victory-shader/src/emit/rayquery_*`, `ray_query.rs`).** A
   recognizer finds the title's traversal loops in a trace program (the GFX10 stack loops over 64- and 32-bit box
   nodes, a shared top-level stack, opaque, front/back tracking, AnyHit) and proves what the loop reads and writes;
   a recognized loop is lowered to an SM 6.6 inline ray query against the sidecar's top level (root SRV slots
   249-251, the `RAYTRACING_1_1` flag). What it does not prove stays the software loop. A program the RT
   translation refuses is translated as with the switch off, so turning it on never drops a program.
3. **The title's root word.** A peeled traversal keeps the title's test "the top level's root word is positive" in
   front of the ray query. Only the title's builder programs write that word, and with the sidecar they do not run.
   The peel notes the loads it proved (`rayquery_lower::set_root_loads`, the per-lane and the scalar form) and, while
   the host says the title's structures are not built (the user-data word `USER_BVH_EMPTY`, answered by the draw
   state as "the builder does not run"), such a load gives the word a built structure would have. Without this, 21
   programs whose loops were lifted never traced a ray.
4. **Hit normals (`VICTORY_NATIVE_RT_NORMALS=1`).** The reflection traces build the hit triangle's geometric normal
   from the console node's vertices, which DXR does not have. The sidecar keeps one packed normal per triangle of
   each bottom level (`dxr/normals.rs`, `normal.hlsl`), an instance table per top level (`patch.hlsl`) and a table by
   view-heap slot beside the structure's descriptor; the recognizer proves the code that makes the normal and gives
   it vertices made from the table (`rayquery_lift/normal.rs`).

**Compressed index streams.** Most of the title's geometry gives the builder an R16_TYPELESS "index buffer" that
is a compressed meshlet stream, not indices. `VICTORY_NATIVE_RT_DECODE=1` expands it on the card
(`dxr/decode.hlsl`) into R32 indices, every read bounds-checked and every triangle checked (a bad one becomes
(0, 0, 0) and is counted). Without it those builds are refused (fail closed). The 8-byte vertex that comes with
most of these streams is 24-24-16 quantized, with a 32-byte header before the vertices (`bias.xyz`, `swizzle`,
`scale.xyz`; swizzle 0 is a mirror, 1 a rotation of the axes) and the console builder's winding flag in bit 15 of
the vertex stride (as `XboxBvhBuilder.dll::LoadTriangles` reads them; found in trustno1's VIctory `hwrt.rs`). The
build reads its words 1-3 as UNORM16 with a geometry `Transform3x4` made from the header, which gives the console's
positions; without it the meshes were scaled, shifted and permuted, which made both large light and dark patches on
interior walls and most of the traversal cost in the city. The layout of the stream, little endian:

| at | what |
|---|---|
| 0 | u16 clusters, u16 flags (not needed to decode) |
| 4 | u32 triangles (= index count / 3) |
| 8 | u32 vertex-list entries |
| 12 | 16 bytes a cluster: u32 with vertices - 1 in bits 0-6 and triangles - 1 in bits 7-14; u32 with the vertex-list base (bits 0-15) and the triangle base (bits 16-31); 8 bytes not needed |
| 12 + 16 x clusters | a u32 a triangle: three local vertex numbers in bits 0-6, 7-13, 14-20, the cluster in bits 21-31 |
| then | the vertex list, u16 each: vertex = list[base of the cluster + local number] |

The vertices are 8 bytes: 4 x u16, x, y and z in words 1-3 as UNORM16 under the title's instance transforms
(`DECODE=1` binds them as R16G16B16A16_UNORM two bytes in). The tests build streams of this layout themselves; no
title data is in the repository.

**Memory.** The sidecar refuses an allocation when the process's card memory would pass the texture queue's
own line (the budget less 768 MiB or 5 %), or its own bytes pass `VICTORY_DXR_VRAM_CAP_MB` (a quarter of the
budget). With the sidecar on, the texture queue leaves it room (`VICTORY_CARD_ROOM_FOR_DXR_MB`, an eighth of the
budget, at most 2 GB, less what the sidecar holds): without that the textures filled the card to 95 % of its budget
and late builds were refused. All three follow the budget the rest of the layer uses, so `VICTORY_VRAM_BUDGET_MB`
plays a smaller card for the sidecar too, and the log says the numbers once at the start (`native RT memory:`).
The sidecar held 0.6-0.7 GB in the house and 1.0-1.5 GB in the city. (Until 2026-11-30 the cap was 12,800 MB,
`-RayTracing` set 22,000, the line for the process was 90 % and the room a fixed 2 GB: on a 16 GB card the
textures then waited for room, as a tester saw on an RTX 4070 Ti SUPER.) Every two seconds the log has the sidecar's counts (built, refused and why, decoded and
rejected triangles) and where its own bytes are (`own_mb`, `blas_live_mb`, `tlas_mb`, `scratch_mb`, ...).

## Turning it on

```
.\scripts\play-foxhound.ps1 -Exe ... -RayTracing
```

sets `VICTORY_NATIVE_RT=1`, `VICTORY_NATIVE_RT_DECODE=1`, `VICTORY_NATIVE_RT_NORMALS=1` and
`VICTORY_NATIVE_RT_FACE=decode+plain`. The run needs a card
and driver with DXR 1.1 (the host refuses to start without it when asked) and the title's `XboxBvhBuilder.dll`. The
shader cache keys on the switch, so the first run with it translates the trace programs again (the launcher's
prepare step does that). The screen-space stand-ins (`VICTORY_AMBIENT`, `VICTORY_AMBIENT_SPECULAR`,
`VICTORY_AMBIENT_AIR`) stay as they are; under native RT the diffuse one keeps the traced light in a band
(`VICTORY_AMBIENT_RT`). To see the traced light alone: `VICTORY_AMBIENT=0`, `VICTORY_AMBIENT_SPECULAR=0`,
`VICTORY_AMBIENT_AIR=0`.

| variable | default | does |
|---|---|---|
| `VICTORY_NATIVE_RT=1` | off | the switch: the lift in the translator and the sidecar |
| `VICTORY_NATIVE_RT_DECODE=1` / `=idx` | off | decode the compressed index streams on the card; `idx`: indices only, vertices as named |
| `VICTORY_DXR_VRAM_CAP_MB` | a quarter of the budget | the most of the card the sidecar's own bytes take |
| `VICTORY_CARD_ROOM_FOR_DXR_MB` | an eighth of the budget, at most 2048 | what the texture queue leaves for the sidecar (`0`: nothing) |
| `VICTORY_NATIVE_RT_FILTER=<id>,..` | all | lift only these programs (16 hex digits of the container's BLAKE3, or a part of its DXBC digest) |
| `VICTORY_NATIVE_RT_ANYHIT=0` | on | leave traversals with an AnyHit body in software |
| `VICTORY_NATIVE_RT_NORMALS=1` | off (`-RayTracing`: on) | the hit-normal tables; the reflection traces lift whole |
| `VICTORY_NATIVE_RT_NORMAL_FLIP=1` | off | the other orientation of those normals (an A/B switch) |
| `VICTORY_NATIVE_RT_SHARED_ONE=1` | off | version one shared-form traversal a program, as before |
| `VICTORY_AMBIENT_RT=<least>[,<most>]` | 1,4 | under native RT the diffuse stand-in keeps the traced light between least and most times its estimate; `0`: no stand-in for it |
| `VICTORY_BVH_BUILDER=1` | off | the title's own builder runs; the root word is then left as the title has it |
| `VICTORY_NATIVE_RT_TWO_PASS=0` | on | no two-pass (opaque, then non-opaque) candidate loop |
| `VICTORY_NATIVE_RT_FBT_TWOPASS` | checked | front/back-tracking traversals (the probes' "inside geometry" test): unset, two opaque hardware traces (back faces, then front faces up to the back face found), each checked for the face it committed; a lane that got the wrong face (a `TRIANGLE_CULL_DISABLE` instance) runs the candidate loop after all. `0`: the candidate loop for every lane (before); `1`: the two traces unchecked |
| `VICTORY_NATIVE_RT_FACE` | `decode` | compressed geometry and winding (host only): unset/`decode` the quantized vertices in the console's object space and every compressed triangle's second and third vertex swapped unless bit 15 of the stride says otherwise; `stream` the stream's order; `0` as before (UNORM16 words without the header, the stream's order); `all`, `mirror` experiments turning instances' winding over; `decode+plain` (what `-RayTracing` sets) the stream's order and every instance of a BLAS with uncompressed indices turned over |
| `VICTORY_NATIVE_RT_REFIT=1`, `_REFIT_PERIOD=<n>` | off, 64 | refit dynamic bottom levels instead of building them again |
| `VICTORY_DXR_STRICT_TLAS=1` | off | no top level reused in place |
| `VICTORY_NATIVE_RT_DUMP_INDICES=<dir>[,<n>]` | off | diagnostics: write the first n typeless index streams and their vertices to `<dir>` (layout in `dxr/dump.rs`) |
| `VICTORY_NATIVE_RT_TYPELESS_AS_UINT=1` | off | a refuted experiment: typeless streams taken as plain indices, clamped (65 % of the triangles came out degenerate) |
| `VICTORY_WAVE_WHY=1` | off | the translator says per program what was lifted, and why not |

## Measured (RTX 4090, 24 GB, DLSS Quality, no frame cap, nothing else running)

Release build of this branch, the character standing, one run each (good to about 2 fps); the frame time is
1000 / fps mean. "Stand-ins off" is `VICTORY_AMBIENT=0`, `VICTORY_AMBIENT_SPECULAR=0`, `VICTORY_AMBIENT_AIR=0`;
"on" is the launcher's default. The city is a save 70 % into the story, the house an interior.

| where | stand-ins | RT off | `-RayTracing` | RT costs |
|---|---|---|---|---|
| house | off | r320: 26.7 fps (37.5 ms), p10 23.5 | r332: 21.5 fps (46.5 ms), p10 18.8 | 9.1 ms, -19 % |
| house | on (default) | r322: 25.7 fps (38.9 ms), p10 22.2 | r333: 19.6 fps (51.0 ms), p10 18.0 | 12.1 ms, -24 % |
| city | off | r334: 24.7 fps (40.5 ms), p10 21.2 | r335: 11.1 fps (90.1 ms), p10 7.5 | 49.6 ms, -55 % |
| city | on (default) | r336: 23.6 fps (42.4 ms), p10 17.6 | r337: 11.5 fps (87.0 ms), p10 7.4 | 44.6 ms, -51 % |

- No device removal, hang or exception in any of these runs; `failed=0` structures in every RT run.
- Pictures (diagnostics build of this branch, `VICTORY_CAPTURE` with `VICTORY_CAPTURE_AT`, stand-ins off): in the
  house with RT off the room is black but for the window (the character a silhouette); with `-RayTracing` it is lit
  by the traced light alone (face, shoulders and back lit from the window side, walls bright, soft dark patches on
  them). In the city with RT off the street is clean and sunlit; with `-RayTracing` it is clean too, with deeper shade
  on the car's side and under it, and sharp shadows of the pole and the character.
- With `-RayTracing` a submission is prepared and sent by one thread (`VICTORY_SUBMIT_SPLIT`, a launcher default since
  v0.8.2, is not used with the sidecar), so the RT columns also pay for that.
- What runs on the RT cores, by program (the trace programs of a house or city frame; traversals lifted as opaque /
  front-back / AnyHit, from `VICTORY_WAVE_WHY=1 victory translate`):

| program | traversals on ray queries |
|---|---|
| `CS_ScreenProbes_TraceRays_RayBinning_BVH_Mixed_ShaderBinning_WithFar` (indirect light) | 5 of 5 (0/2/3) |
| `CS_Primary_GatherVBuffer_WithFar` | 8 of 8 (0/1/7) |
| `CS_IrradianceCache_GatherVBuffer_WithFar` | 8 of 8 (0/1/7) |
| `CS_GatherAlphaVBuffer_WithFar` | 4 of 4 (0/0/4) |
| `CS_IrradianceCache_ShadowTrace_WithFar` | 2 of 2 (2/0/0) |
| `sr_tracing:CS_RaytraceShadows_Mixed` | 3 of 3 (3/0/0) |
| `sr_tracing:CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar` (reflections) | 7 of 7 (0/1/6) |
| `rtdirectionalshadows:CS_RTDistantShadowTrace32_Tiled` | 4 of 4 (0/0/4) |
| `rtdirectionalshadows:CS_RTDistantShadowTraceTemporalUpsample4X32_Tiled` | 2 of 2 (0/0/2) |
| `rtdirectionalshadows:CS_RTDistantShadowTraceLeakPlug32_Tiled` | 5 of 5 (1/0/4) |
| `rtdirectionalshadows:CS_RTDistantShadowTraceLeakPlugTemporalUpsample4X32_Tiled` | 3 of 3 (1/0/2) |
| `deferred_tiled:CS_LaserLightShadowRaytracing` | 1 of 1 (1/0/0) |
| `shadowmask:CS_TraceShadowRays_Checkerboard` | 0 of 1: refused for its LDS use (`ds_read_b32` that may reach the traversal's stack ring) |

In all, 55 of the title's programs have traversals on ray queries. Behind the traces about 250
`<material>:CS_RaytracingResolve` programs shade the hits; they trace nothing.

## Known gaps

- **Cost.** See the PR's table; by pipeline (diagnostics build, `VICTORY_GPU_TIMING=1` with `VICTORY_D3D12_DRED=1`)
  the traces themselves are the cost, the structures' builds 3-4 ms a frame.
- **Interiors with the stand-ins off** now show the traced light evenly; the face convention against DXR's front face
  rests on A/B runs in one house (`VICTORY_NATIVE_RT_FACE`), not on the console's hardware definition. The
  launcher's `-RayTracing` sets `decode+plain`: the compressed streams in their own order (that arm does not swap
  them) and the instances of every BLAS with uncompressed indices turned over, i.e. every face the other way round
  from `decode`. Only that removed the dark cloud around the walking character (house r450-r455); turning over only
  the character's BLAS (mask 0x01, `TRIANGLE_CULL_DISABLE`, seen by the front/back "inside geometry" traversals
  only) did not. Under it the hit normals of those plain BLASes are not turned with them. Open: blur, noise and
  ghosting while moving, and light flicker over time.
- **Not on the RT cores:** `CS_TraceShadowRays_Checkerboard` (its own LDS data may reach the traversal's stack ring;
  proving it cannot is not done), the five computed-index `CS_TraceShadowRays_*` programs (they do not translate with
  RT on or off: a structure's descriptor used only as an address), and the four shared-form `CS_RaytraceVBuffer_*`
  reflection variants beyond their front/back loop (`shared-TLAS instance filter not recognized`; not used by the
  house or city frames measured).
- **Hit normals.** Their orientation rests on DXR's rule and one A/B comparison, not on the console's vertex order.
- **Not ported from VIctory-RTX:** its paired-lane Wave64 form (this layer runs a console wave64 as two host
  waves with a lane a thread, so each lane's query is its own; the wave64 parity test runs all 64 lanes), the
  frame recorder's DXR packets, budget admission of title-buffer copies, reusable-list replay, and its software
  twin of the replay kernel.
- Tested on one RTX 4090 under Windows only. Other vendors' DXR 1.1, Proton/vkd3d-proton and cards with 8 GB have
  not been tried.

## Off by default, and what it changes when off

With `VICTORY_NATIVE_RT` unset: no program is lifted (`rt_selected` is false, the lift plan empty), there is no
sidecar (`Host::dxr` is `None`, every submission is the `ExecuteCommandLists` it was), no title structure view is
treated differently, no native slot map is made, the shader cache key's switch part is unchanged and the thin stream
never holds a DXR op; submissions are split between two threads as the launcher asks. What remains is one `OnceLock`
check in `joinable`, `split_send` and in descriptor creation.

RT off, `victory translate --list` over the title's `shaders.rpf` (52,203 lines, outcome and DXIL hash of every
program) is the same before and after the RT fixes of this branch but for three `CS_RaytracingResolve` programs
(`ped_standard_lod_skin`, `ped_standard_muv_diffraction`, `ped_standard_muv_diffraction_secmo`): the lane-mask fix
from soldier16 fdd64a29 applies with RT on and off.

## Tests

- `cargo test --release -p victory-shader`: the recognizer and lowering, the wave64 fixture (all 64 lanes
  compared, on a card with SM 6.6), the RayQuery GPU tests and DXIL validation.
- `cargo test --release -p victory-gpu --lib -- dxr native_rt`: the sidecar on the card under the D3D12 debug
  layer (builds, compaction, top level, rehydrate, refit, inline traces, the decoder against synthetic streams
  with two corrupted triangles, steady rebuilds keeping the sidecar's memory flat, the hit-normal tables), and the
  shader cache key's native-RT part.

The hardware tests skip without a card that has DXR 1.1.
