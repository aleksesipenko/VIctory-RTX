# VIctory-RTX (Foxhound + Hardware DXR 1.1 Edition)

An **NVIDIA RTX** fork of **[readmet3xt-lab/foxhound](https://github.com/readmet3xt-lab/foxhound)** that runs an Xbox Series title
natively on Windows from files **you** supply. It combines foxhound's mature 2K DLSS Super Resolution, DLSS Frame Generation,
and 32 GB RAM streaming pipeline with **opt-in Hardware DXR 1.1 Ray Tracing** (SM 6.6 `RayQuery` + GPU XDXR compressed-index
decoding), native PlayStation DualSense haptics/triggers, 1440p/ultrawide UI layout fixes, and Wave32 compute correctness fixes.

> **Branch note (2026-12-01):** `main` has been rebased onto `readmet3xt-lab/foxhound` (`94c3c5f`) with our RTX, DXR 1.1,
> DualSense, UI-scale, and Wave32 patches ported on top. The earlier `VIctory-7900XTX`-based history (`2243460`) is preserved
> unchanged on branch [`legacy-victory-rtx`](https://github.com/aleksesipenko/VIctory-RTX/tree/legacy-victory-rtx).

> **This repository contains no game files, code or assets.** You need your own legally obtained copy of the
> title. This project is not affiliated with or endorsed by the title's developer or publisher, Microsoft/Xbox,
> NVIDIA or AMD. See [What is and is not here](#what-is-and-is-not-here) and [docs/asset-policy.md](docs/asset-policy.md).

## What VIctory-RTX adds over upstream foxhound

- **Hardware DXR 1.1 Ray Tracing (`-RayTracing` / `-PureRT`):** Ported from [Dastano/foxhound `native-rt`](https://github.com/Dastano/foxhound/tree/native-rt) (`602285e`, built on our original VIctory-RTX DXR 1.1 sidecar & SM 6.6 `RayQuery` lifter). Decodes compressed XDXR `R16_TYPELESS` index streams on the GPU (`VICTORY_NATIVE_RT_DECODE=1`), builds packed hit normals (`VICTORY_NATIVE_RT_NORMALS=1`), uses `VICTORY_NATIVE_RT_FACE=decode+plain`, supports `VICTORY_AMBIENT_RT` banding, and disables `VICTORY_AMBIENT_SPECULAR` under `-RayTracing` so real RT reflections are not overwritten by the 160×90 depth stand-in. Off by default with zero RT-off overhead. See [docs/ray-tracing-rt-cores.md](docs/ray-tracing-rt-cores.md).
- **Wave64 → Wave32 `v_readfirstlane_b32` cross-half fix:** Integrated from [PR #4](https://github.com/aleksesipenko/VIctory-RTX/pull/4) (`iugmojk`), preserving convergent first-lane reads across both Wave32 halves on NVIDIA/Intel compute hosts.
- **Native PlayStation DualSense & DualSense Edge:** USB (`0x02`) and Bluetooth (`0x31` + CRC-32) haptics and adaptive triggers with firmware-aware vibration flags (`COMPATIBLE_VIBRATION2` for fw ≥ `0x0500`) and hardened disconnect/exit reset.
- **1440p / 3440×1440 UI scale fix:** Dedicated `SETTINGS_CAVE` (`0x5E00000` UI pool) so in-game menus and HUD scale cleanly at native 1440p and ultrawide.
- **Release F3 telemetry overlay & streaming stand-ins:** Live F3 performance/VRAM/RAM HUD enabled in Release builds, plus neutral stand-in views for invalidated compressed texture slots (`foxhound` PR #336).

### Verified Live Baseline (RTX 4070 Ti SUPER 16 GB, i5-14600K, 32 GB RAM, 2560×1440 Series X, DLSS Quality Preset M + FrameGen)

| Mode | Session | Stability | Measured Frame Rate | Notes |
|---|---|---|---|---|
| **RT Off** | 35 min open-world soak | 0 crashes, 0 TDRs | **FG med 32 / p90 38 / max 48 FPS** (`Present` med `0.4 ms`) | Clean streaming, DualSense USB fw `0x0630` verified |
| **Native DXR 1.1 (`-RayTracing`)** | Live city & road test | 0 crashes, 0 TDRs | **Base med 15.7 / p90 19.6 FPS**, **FG med 30 / p90 36 / max 62 FPS** | `VICTORY_AMBIENT_SPECULAR=0`: smooth real RT car/glass reflections |
| **Native DXR 1.1 (`-PureRT`)** | 18 min open-world soak | 0 crashes, clean exit | **11–18 base FPS** (spikes to `3.5 FPS` once 16 GB VRAM fills*) | `2.34B` XDXR triangles decoded (`0` rejected) |

*\*Known open items on 16 GB cards with DXR enabled (next up):*
1. **DXR BLAS eviction / GC:** without slab eviction, driving across the open world fills the sidecar's `budget/8` (~1.8 GB) reserve after ~7 minutes and triggers `LOCAL peak guard` refusals + shared-RAM spill (`6–8 GB`). Porting the GPU `blas_last_epoch` sweep from `legacy-victory-rtx` (`426c5a2`) is planned next.
2. **Streamline `eWarnOutOfVRAM (39)` handling:** `streamline.rs` currently treats Streamline's non-fatal VRAM warning `39` as an evaluation error, skipping `output_written()`.
3. **Unlifted RT shadow passes & `-PureRT` deep shadows:** `CS_TraceShadowRays_Checkerboard`, five computed-index `CS_TraceShadowRays_*`, and four `CS_RaytraceVBuffer_*` variants remain unlifted ([docs/ray-tracing-rt-cores.md](docs/ray-tracing-rt-cores.md)); `-PureRT` (`VICTORY_AMBIENT=0`) can crush shaded overhangs to black compared to `-RayTracing` with a low `VICTORY_AMBIENT_RT` floor.

## Quick start: build and run (CLI / PowerShell)

```powershell
git clone https://github.com/aleksesipenko/VIctory-RTX
cd VIctory-RTX
cargo build --release --locked -p victory

# Standard 1440p Series X run (DLSS Quality + FrameGen, RT off)
.\scripts\play-foxhound.ps1 -Exe 'D:\Games\MyCopy' -Dlss quality -FrameGen

# Opt-in Hardware DXR 1.1 Ray Tracing (recommended RT preset)
.\scripts\play-foxhound.ps1 -Exe 'D:\Games\MyCopy' -Dlss quality -FrameGen -RayTracing

# Opt-in Pure RT (all screen-space ambient stand-ins off)
.\scripts\play-foxhound.ps1 -Exe 'D:\Games\MyCopy' -Dlss quality -FrameGen -PureRT
```

## Quick start: upstream foxhound launcher guide

No tools, no build, no AI assistant. You need your own copy of the title and about 10 minutes.

1. Download `foxhound-windows-x64.zip` from the [latest release](https://github.com/readmet3xt-lab/foxhound/releases)
   and unpack it anywhere. It holds `Foxhound.exe` (the launcher), `victory.exe` (the layer), a README and the
   licence. Nothing of the title and nothing of NVIDIA's is in it.
2. Start `Foxhound.exe`. Windows may warn about an unknown publisher (the programs are not signed): "More info",
   then "Run anyway". The release notes give each file's SHA-256, and you can build both programs yourself
   (below).
3. The first start asks once for **the folder that holds your copy of the title** (the folder with its `.exe`;
   the folder above it is found too) and puts a shortcut "Foxhound" on the desktop.
4. Choose your settings and press **Play**:

   | Setting | Choices |
   |---|---|
   | Resolution | 1080p class (Series S profile: lightest), 1440p (Series X profile, the tested one), 3440x1440 ultrawide (Series X profile, one display), 4K (Series X profile) |
   | DLSS | Off, DLAA, Quality, Balanced, Performance (NVIDIA; needs the Streamline folder, see *Set up*) |
   | Frame Generation | Off / On (RTX 40 or later, with DLSS) |
   | Display | Fullscreen (borderless), borderless window, window with a title bar |
   | VRAM limit | Auto (what Windows reports for your card), 6 to 24 GB |
   | Texture loading | Auto, all detail loaded (12 GB or more), detail on demand (less VRAM, can blur) |
   | Dark areas | how much of the indirect-light estimate is used (ray tracing is off) |
   | Frame rate | 30 fps (the title's own), 40, 60 (see *What frame rate will I get?*) |
   | Process priority, Log, further switches | as named |
   | Layer build | Release, or Diagnostics if you built `victory-diag.exe` and put it beside the launcher: F2 then saves the frame being drawn for a bug hunt |

   **DLSS and Frame Generation are greyed out** until the launcher knows where NVIDIA's Streamline SDK is.
   NVIDIA's licence does not let us ship it, so you download it once: `streamline-sdk-v2.14.16.zip` from
   <https://github.com/NVIDIA-RTX/Streamline/releases>, unpack it anywhere, then in the launcher window press the
   button in the **Streamline folder** row and choose the unpacked folder (or its `bin\x64`, which holds
   `sl.interposer.dll`). A folder named `streamline` beside `Foxhound.exe` is found without asking. No other
   DLL is needed.

5. Behind a loading screen the launcher translates the title's shaders (2 to 5 minutes, once per version of
   foxhound) and compiles the pipelines earlier runs asked for (seconds; minutes after an update of foxhound or
   of the graphics driver). Then the game starts.
6. While playing, **F1** opens the settings. Each one says whether it takes effect "at once" or "after restart";
   "Restart the game" and "Quit the game" are in the same menu.

**The very first run is slow, once.** A scene shown for the first time on your PC compiles its pipelines while
you play: for about a minute each the picture runs at a few frames a second and objects (faces too) are missing.
Every pipeline is written down; from the second start on the launcher compiles them all on the loading screen.
The list cannot be shipped: it is made from your copy of the title.

### Build it yourself instead

You need about 30 minutes and 10 GB of free disk space.

1. **Install the tools** (once). In a PowerShell window:

   ```powershell
   winget install Git.Git
   winget install Rustlang.Rustup
   winget install Microsoft.VisualStudio.2022.BuildTools --override "--add Microsoft.VisualStudio.Workload.VCTools --includeRecommended --passive"
   ```

   Close the window and open a new one, so that `git` and `cargo` are found.

2. **Get foxhound and build the release folder** (10-15 minutes the first time):

   ```powershell
   git clone https://github.com/readmet3xt-lab/foxhound
   cd foxhound
   .\scripts\build-launcher.ps1 -Package
   ```

   If PowerShell answers that running scripts is disabled, allow your own scripts once with
   `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` and start again. The folder
   `target\foxhound-windows-x64` is what the release's .zip holds: start `Foxhound.exe` in it.

Without the launcher: `cargo build --release --locked -p victory`, then `scripts\play-foxhound.ps1 -Exe <your
copy's folder or .exe>` (see *Run*).

## Where it stands

Tested on one PC: Windows 11, Ryzen 7 7800X3D, 32 GB RAM, **RTX 4070 SUPER 12 GB**, NVMe SSD; the supported Xbox
Series build of the title, Series X profile, 2560x1440 output, DLSS Quality, no Frame Generation. The
numbers are one scripted run through the launcher from the menu through the first scenes and 20 minutes of
driving (26 minutes in all), the window's frame time read once a second, with every pipeline compiled before
the run (a second start, not a first). 30 fps (33.3 ms) is the title's own limit.

| | Measured (2026-11-28) |
|---|---|
| 20 minutes of driving | median 33.3 ms, mean 34.4 ms; 97 of 1,175 seconds at 40 ms or more, the worst 50 ms (before this release, minutes 18 to 24: 47 to 51 ms) |
| First cutscenes | median 33.4 ms, mean 36.4 ms; 47 of 256 seconds at 40 ms or more |
| First 40 s of a new game | mean 36.8 ms (pre.1: 171 ms, objects missing, on every start) |
| Start of a scene | its first seconds at 40-55 ms while it streams in; the first scene's first second up to 0.4 s a frame |
| Heavier scenes later on | one played session: four minutes at 16 to 21 fps with 8,000 draws a frame (before this release) |
| Memory | flat for 25 minutes: 27 GB committed (keep the page file on), 14 to 21 GB of RAM in use, 11.7 GB of VRAM on the 12 GB card. Before this release: 25 GB growing to 34 GB in 20 minutes |

These are pre.3's. pre.4 was measured in shorter runs only (9 minutes through the launcher, three 7-minute
diagnostics runs): first cutscenes 36.0 ms mean (pre.3: 36.3), the first minute of driving 38.7 ms (40.2),
committed memory about 0.8 GB lower at the same point, no difference in the pictures. pre.5 was tested in
short runs (6 to 10 minutes): no change in frame time on the Series X profile; on the Series S profile with a 6 GB
limit, DLSS Quality and Frame Generation, median 27.9 fps with dips to 16 to 22 in the heaviest early shots.
v0.8 (the release after 0.2.0-pre.5) was tested in 80-second runs from the same early point (Series X, DLSS Quality), with a new line
that logs every frame's time: before the first scene cut every frame at 33.3 ms (p95 under 34 ms); from the cut on,
150 of 2,487 frames over 50 ms and 18 over 100 ms, the cut itself one frame of 3.3 s. Frame time over the whole
run matched pre.5's within the runs' scatter.

DLSS mode against cutscene frame time (same run, before the last fix; gameplay is 33.3 ms in all three):

| Mode | Mean | Seconds at 40 ms or more (of 256) |
|---|---|---|
| Quality | 36.8 ms | 61 |
| Balanced | 36.5 ms | 39 |
| Performance | 35.3 ms | 32 |

**It is not a stable 30 fps yet.** Where the frame rate falls, the card is idle a third of the time: one thread
of the layer (it prepares and submits every frame's work) is the limit, and in heavy scenes most of its time
goes to copying the title's changed buffers (17 to 25 ms a frame at 8,000 draws). That is the work ahead; 60 fps
needs the same thread at half of what it costs in the lightest gameplay today (26 ms).

What is known to be wrong:

- **No ray tracing.** The title traces its indirect light, reflections and lamp shadows in its own compute
  shaders. They are off (`VICTORY_BVH_BUILDER=1` turns them on: about 3 fps and a broken picture today). An
  estimate stands in for indirect light and for reflections on opaque surfaces and glass: rooms are lit,
  reflections are blurry, dark places can be too dark (launcher: "Dark areas"). **Water reflects the sky only**,
  not the objects on or above it.
- **First run:** every scene compiles its pipelines the first time it is shown on your PC: for about a minute the
  picture runs at a few frames a second and objects, faces among them, are missing. Once per scene. After an
  update of foxhound or of the graphics driver, or from a new folder, the driver compiles them all again on the
  loading screen (16 minutes for 88,604 pipelines here; "Skip" starts the game without waiting).
- **Start of a new game:** the picture stands still for 1 to 2 s at the first 3D picture (4 s before this
  release), a few frames of another scene show after it, and the first shot is too dark for about 4 s.
- **Reported, not reproduced here:** an all-white picture with only the HUD at 10 fps, and a bright white glare
  at night (both may have been the memory leak fixed below; tell us if they still show); objects that show or
  vanish for an instant; pixelated faces in some cutscenes; black patches on water around floating objects
  (first public build).
- **Small in-world screens are black or very dark** where the title shows a video on them in bright scenes
  (players report them working in other scenes). Traced in a captured frame: the screen's draw samples the right
  picture, and the brightness the title itself gives it (video x the material's 1.0 x the object's 2.0) reaches
  the lighting unchanged, but it is about 70 times weaker than the light around it in that bright place, so the
  glass's reflection covers it. Which input differs from the console is not found yet.
- **Left out:** the heat-haze / in-scattering pass (it smears blocks of pixels, also on water) and the decal
  heap's defragmentation (5.6 ms of GPU a frame). `VICTORY_LEAVE_OUT` names them.
- **Frame rate:** see above. The launcher's 40 and 60 fps settings tell the title to run faster; the layer does
  not reach them. DLSS Frame Generation shows twice the frames the title renders.
- **Reported in play past the first scenes:** water's surface texture too soft; flicker at the draw distance;
  objects that load only when near (with under 3 GB of RAM free the layer throttles its texture prefetch: close
  other programs).
- Nothing past the first scenes is tested by us. Frame-generation tools that work on the window from outside
  (Lossless Scaling) see uneven frame times and look unstable.

New in v0.8.2:

- **Heavy lighting runs much faster on NVIDIA cards.** Four kinds of the console's float instructions (max, min,
  median of three, and its "0 times anything is 0" multiply) are now written as the card's own instructions where
  they give the console's results to the bit (checked on the card, underflows and NaNs included). In replays of
  a night frame the title's GPU work took 8 to 10 ms less (the volumetric light pass 5.0 to 1.2 ms, the
  tiled lighting 4.1 to 0.2 ms) when the card was near its memory limit, as 8 and 12 GB cards are.
  `VICTORY_HOST_FLOAT=0` turns it off.
- **Less GPU time for our own change checks:** the card compares changed memory in one pass per resource instead
  of one per range (port of VIctory-NVIDIA 330d1c27).
- **Water without dark blocks** on NVIDIA cards (the tiled water lighting lit every tile).
- **Ground next to water** drawn from the right terrain pages (the terrain page table gets its host copy).
- **GPU particle emitters** that were dropped now translate.
- **CPU side:** the next submission is prepared while one is sent, the write watch is asked beside the first
  steps, and the memory a submission refreshes is guarded in one go (PR #80, by Grein). On by default in the launcher.
- **Launcher:** DLSS **Balanced** and a steady **30 fps** by default (60 can be chosen: more frames in light scenes, uneven in busy ones);
  AMD FSR 3 frame generation also with FidelityFX SDK 2.3.0's DLLs (PR #77, by kc01-8); Sony pads over raw HID and
  Windows kept awake while playing (PR #59); Windows 10 through a D3D12 runtime folder (PR #26); Wine/Proton keeps
  pipelines between starts (PR #66); DLSS works when the NVIDIA app overrides its mode (issue #10).
- **A water height map** is read back for the title's CPU on both consoles' layouts (PR #71, DoubleGhosty's
  code via kibagami-nc).
- Shaders are translated once more on the first start of v0.8.2 (several minutes; once).

Still open: black patches on some ground and building walls; 8 GB cards run short of memory (see issue #68);
in dense places the frame rate still drops into the mid 20s on the test PC.

Fixed since the first public build:

- **Text cut off in the launcher and the F1 menu above 100 % display scaling** (issue #38): the windows are laid
  out for 96 DPI and now scale with the display (checked at 150 % and 175 %; a window taller than the screen
  scrolls).
- **A call to the system's async API could be seen as still running after it had failed** (PR #23, by
  Jineggegg): its status is now published before a waiter can miss it.
- **Shader cache mixed up two water switches** (PR #25, by tv7): `VICTORY_LOOPS_WAVE` and `VICTORY_LDS_FIRST_INIT`
  are part of the cache's key, so a cache made with them is not served to a run without them. Shaders are
  translated once more on the first start of v0.8.1.
- **Pipeline names hashed with fewer copies** (PR #22, by Jineggegg); libraries on disk still load.
- **Less work per frame on the submitting and refresh threads** (PR #36, by Dilim0n): textures kept in the
  PC's memory come from a pool of 16 MiB blocks, upload buffers are reused, large copies to the card use AVX2
  streaming stores, and the refresh and descriptor paths take fewer locks and allocations. In the first scene on
  the test PC: median frame time 33.5 against 36.8 ms, frames over 50 ms 87 against 102 in 80 s.

- **Some in-world speaker sound was silent, reverb dry** (issue #24): the title sends that sound
  through the console's audio DSP, whose convolution streams gave zeros. Mono 1024-frame convolutions are
  computed now (port of Yve's work in [VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA) `eca45ac`;
  `VICTORY_DSP_CONVOLVE=0` turns it off, `VICTORY_DSP_GAIN` sets the level, 2 by default). Stereo and 512-frame
  streams still give zeros. Not yet heard in a long session here.
- **Device hangs and "out of VRAM" near the card's budget** (issues #27, #29): the texture queue counted free
  space inside its texture blocks as room, so it kept making textures with the card at 99-100 % of its budget.
  Now there is no room while the memory in use is within 256 MB of the budget (`VICTORY_ROOM_REAL=0`: as before).
  On the 12 GB test card frame times did not change; whether it ends the hangs on the reporters' PCs is not known.
- **Crashes with "Failed to allocate upload buffer" as the world loads** (issue #9): the launcher warned only for
  a page file of a fixed size. It now also warns when a page file that Windows manages cannot grow far enough
  (free space on its drive, or Windows' own cap of three times the RAM), and says what to change.
- **Speed work from [VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA)** and its contributors,
  each built, tested and run here: the refresh compares on AVX2, a lock-free check for pending card writes, the
  write watch's askings holding only their own pages, a shorter hold of the texture queue's lock, fewer
  allocations per draw, a pool for card-compare buffers, the pipeline library not saved again in the middle of a
  burst of new pipelines (a stutter on PCs with 32 GB), and NaN-safe light probes. On the test PC the frame time
  did not measurably change; their own measurements were on 6- and 8-core CPUs.
- **A frame-time line in the log** (`victory_gpu::frame_times`): median, p95, p99, longest frame and frames over
  50 and 100 ms each second, so a report can show stutter that an average hides (port of shawn's change).

- **Single long frames while the card's work comes back**: the thread that tells the title the card is done also
  released every object the layer had let go (a million slot references a second, and at a scene's start some
  4,700 objects whose memory is freed with them). A thread of its own does that now (`VICTORY_BURY_ASIDE=0`: as
  before). In the same 60 frames of a scene's start that stage went from 533 ms with twelve stalls of 10 to 27 ms
  to about 100 ms with none or one; frames over 60 ms from 6 to 3 and from 4 to 1.
- **Slow heavy scenes: textures uploaded again every frame**: single-channel textures of one level (what a video's
  frames are, but also masks and tables of the world) were uploaded again by every draw list, every frame, changed
  or not. They are uploaded when their bytes changed (`VICTORY_PLANE_SAME=0`: as before; a video still goes up
  every frame). In a heavy world cutscene that work fell from 21 % to 2 % of the submitting thread, and the
  frames there from about 48-69 ms to about 33-43 ms.
- **Cutscene stutter: the title's threads in the write-fault handler**: a write to a block that another thread
  was opening asked Windows whether the address was writable yet (`VirtualQuery`), 35 to 46 times a frame at 0.3
  to 0.4 ms each on the title's threads. The opening thread now says so with a bit and the write is made again
  (`VICTORY_FAULT_ASK=1`: as before). In a cutscene the handler's time fell from 29-30 ms to 7 ms a frame (summed
  over the title's threads), and frames over 40 ms in 60 frames from 3-14 to 1.
- **Cutscene stutter: plane uploads waiting for the title's remapping**: uploads of textures the CPU writes took
  the lock the runtime holds while the title remaps memory (85 to 375 times a frame while a scene streams in),
  19 waits and 4.9 ms a frame of the submitting thread. They read without it first (`VICTORY_PLANE_PIN=1`: as
  before); that wait is gone.
- **Stores into guarded memory** (`VICTORY_STORE_BESIDE=1`, `VICTORY_GUARD_HOT=50`, on in the launcher): waits for
  the guards 8.7 to 2.5 ms a frame, changes of page protection 14.3 to 8.7 ms (34 phases switched in one run).
- **Frame Generation 3x / 4x chosen while it was off gave 2x** (user report): the number of generated frames is
  asked for again once Frame Generation runs and says it can make more. Not verified here (needs an RTX 50).
- **Textures in the PC's memory stay there**: they are let go once the card has room again and made in the
  card's memory at their next use (`VICTORY_TEXTURES_BACK=0`: they stay). Seen to move a few hundred in a
  20-minute session; on a card that stays full nothing moves.
- **Launcher**: a "Cache folder" row (the caches are several GB; `VICTORY_CACHE_DIR`), and the 40 and 60 fps
  settings are named experimental (60 can stall: issue #20). A "Recommended settings" button looks at the PC
  (graphics card and its memory, monitor resolution and refresh rate, RAM, processor threads, Windows' GPU
  scheduling), shows what it would set and sets it after a yes; it is offered once at the first start. Measured on
  one PC only (RTX 4070 SUPER 12 GB, 1440p): for other hardware its choices are rules, not test results.

- **8 GB cards: black faces and black or missing textures** (issues #5, #15, #19): the launcher's "Auto" texture
  loading took detail levels on demand under 11 GB; on a full card those stayed blurry or missing (a test with a
  6 GB limit: 19,600 textures waiting, the first scene's models missing). Auto now loads every level. And a texture
  the card has no room for is made in the PC's memory, which the card reads over the bus, instead of staying
  black until room comes (`VICTORY_TEXTURES_IN_PC=0`: as before). In the same test the faces kept their colour
  and the frame rate matched the run without it (median 27.9 fps, Series S profile, DLSS Quality and Frame
  Generation).
- **DLSS and Frame Generation on the Series S profile** (the setting for cards under 12 GB), and 3x / 4x Multi
  Frame Generation on RTX 50 cards (untested here). Frame Generation now gets the title's real frame timing
  (latency markers where the title starts and ends a frame).
- **Profiles** (issue #11): up to four players on one PC, each with saves and settings of their own (launcher:
  "Profile").
- **Cutscene black on a first start** (issue #19): the scene's last whole picture stays while its pipelines are
  compiled (at most two minutes; `VICTORY_FIRST_HOLD=0` turns it off).
- **Wrong colours baked into clothes or faces** with `VICTORY_THIN=1` (issue #17; edsuuu and MrEjecutor):
  bake draws are translated at the title's call (`VICTORY_THIN_BAKE=2`).
- **Underwater transmission on wave32 cards** (PR #16 by JokerAttack).
- **Frame recorder** (issue #18): a capture is given up after `VICTORY_RECORD_LIMIT_S` (20 s) and the game goes on.
- **Guards lock** (issue #8): write faults no longer take it (`VICTORY_FAULT_UNLOCKED=1`).
- **Refused memory** (issue #9): the log names every resource or heap the title could not get.

- **DLSS greyed out on a PC with integrated graphics** (issue #14): the launcher took the card with the largest
  memory figure in the registry, which an integrated GPU can inflate, and the game made its device on Windows'
  first adapter, which can be the integrated one. The launcher, the warm-up, the game and DLSS now all take the card
  with the most memory of its own (`VICTORY_ADAPTER` names another).
- **Slower and slower over a long session on cards under 12 GB** (issue #12): each look for textures to let go
  went again through every texture already let go: 3 ms a look after a minute, 14 ms after 30 on a 10 GB card.
  Those are passed by now.
- **Crashes from Windows running out of memory**: the launcher warns before Play when RAM and page file are
  under 52 GB together, and the helper lists of the graphics driver's command lists are pooled (about 190 alive
  instead of about 1,100).
- **Memory leak in long play** (reports: 5 fps after 10 minutes, lag and stuttering sound): the title leaves
  leftover bytes in unused fields of the views it places in memory, so the layer took most of them for new ones
  and kept them all: about 3 GB more every 20 minutes, frame time past 45 ms. The unused fields are cleared now;
  in a 25-minute run memory stays flat and the frame time stays at 33 to 34 ms.
- **Squares of clear sky in clouds** for a second or two after a cut: the cloud pass's sort of its tiles lost
  about one tile in eleven (a group-wide wait stood in loops that each wave of the card takes on its own).
- **Violet vegetation**: distant trees and shore plants were tinted violet (whole canopies in some reports). The
  light estimate took violet leftovers of the title's probes for light; they are dropped now (Ahyildiz's fix,
  after Belobug). Green again in the shots tested here; tell us where it still shows.
- **The stand-still at the first 3D frame** is shorter: the 3,600 small buffers it asks for are made ahead.
- Dark rectangles on water beside objects and people; dark slabs along the horizon and where rocks,
  plants or objects meet the water; single dark tiles that flickered along the horizon (three faults in how
  64-lane compute programs are run on NVIDIA's 32-lane waves).
- Bright sky-coloured reflections in dark rooms, also on glass and spectacles.
- Shader stutter after "building the shaders": the launcher prepares them itself, with the run's own switches.
- **Magenta or violet casts** on surfaces lit mostly by the screen probes (papers on a wall, irises): the probes' ray activation pass was left out, so the probes kept stale values. It runs
  now (`VICTORY_ACTIVATE_RAYS`); found and measured by a tester (issue #2).
- **A crash a few seconds after start on Windows 10** (RTX 2080 Ti, RTX 2070 reports) is now a plain message
  (see "What you need").
- **"The title ended before its window appeared (code 1)"** with a changed executable (an FPS patch): the
  launcher now shows why, and names the unchanged copy beside it (`.bak`) when there is one (issue #6).
- **Slow scene starts on every run** (3 to 9 fps for the first 30 s of a new game, objects missing), also after
  the loading screen had compiled everything: the driver stores a compiled pipeline under the order in which the
  process made its static samplers, and that order differed from run to run, so the driver compiled the same
  pipelines again each time. The samplers are now made in one fixed order in every process
  (`VICTORY_SAMPLER_ORDER`). After this update the loading screen compiles every pipeline once more.
- "Access is denied (os error 5)" when the title's folder was given in place of its executable.
- Ported from other forks (see *Credits*): BC7 textures with rotation bits decoded right, raw buffer views kept
  inside their buffers, descriptor slots given back to the right heap.

## Questions people asked

**Is ray tracing on or off?** Off. The title does its ray tracing (indirect light, reflections, lamp shadows) in
its own compute shaders, which this layer cannot run fast enough yet. An estimate stands in for indirect light and
for reflections on opaque surfaces and glass. Water reflects the sky only; it does not mirror objects yet.

**Is DLSS on?** With Streamline set up, DLSS Super Resolution (Balanced by default) replaces the title's own upscaler by
default; the launcher has the other modes (Balanced and Performance take load off the card: fewer slow seconds
in cutscenes, see the table above). Frame Generation is off unless you turn it on. DLSS gets the title's own
motion vectors and depth: the layer answers the title's FidelityFX upscaler call with DLSS.

**I built the shaders and it still stutters at every new scene.** Two causes, both fixed in the launcher now.
(1) A translation is only found again by a run with the same switches; the older instructions translated with
other switches than the launcher sets, so the run translated everything again while playing. (2) The GPU driver
compiles a pipeline the first time it is drawn; the launcher now compiles every pipeline earlier sessions used
before the game starts. A scene you enter for the first time ever can still stutter once.

**It gets smoother after a few launches. Why?** That is (2) above: each session writes down the pipelines it
needed, and the next start compiles them ahead.

**Can it do 60 fps?** Not yet as rendered frames: the layer needs 26 ms a frame in the lightest gameplay. What
works today is DLSS Frame Generation (launcher: on), which shows 60 from 30 rendered, with NVIDIA Reflex on. The
launcher's 40 and 60 fps settings change what the title asks for; they help only where the layer is faster than
33 ms.

**The game looks like slow motion.** The title advances its world by a fixed step per frame and expects 30 frames
a second. Below 30 fps everything, sound aside, runs slower than real time.

**What frame rate will I get?** One CPU thread of the layer limits the frame rate in most scenes, so a CPU with
fast cores and a large cache matters more than the GPU. Reports from the first public build (not measured by us):

| GPU | CPU | RAM | Reported |
|---|---|---|---|
| RTX 4070 Ti | Ryzen 7 9800X3D | 48 GB | "nice frames", playable |
| RTX 4070 SUPER | Ryzen 7 7800X3D | 32 GB | 30 fps (this is the PC it is tuned on) |
| RTX 4070 SUPER | Ryzen 7 5800X3D | 32 GB DDR4 | about 30 fps, frequent stutter |
| RTX 4070 SUPER | Core i5-12600KF | 32 GB DDR4 | 10-15 fps in the first scene, 30 later |
| RTX 4090 | not given | 64 GB | below 30 half of the time, some stutter |
| RTX 3080 12 GB | Ryzen 7 5700X | 32 GB DDR4 | about 15 fps |
| RTX 2080 SUPER | Ryzen 5 2600 | not given | about 12 fps |
| RX 9060 XT 16 GB | Ryzen 5 7500F | 32 GB DDR5 | 10-25 fps |

**I have an AMD card.** It runs, but this fork's choices are made for NVIDIA cards. Try
[Belobug/VIctory-Belobug-AMD](https://github.com/Belobug/VIctory-Belobug-AMD), which is tuned on AMD cards.

**Does the game save?** Yes. Saves are in `%LOCALAPPDATA%\victory\data` and are kept between builds.

**Is this safe to run?** The release's two programs are built from this source by `scripts\build-launcher.ps1
-Package`; the release notes give their SHA-256, and you can build them yourself and compare what they do. They
are not signed, so Windows SmartScreen warns once. Neither goes online. They read your copy of the title and
write caches, logs and saves under `%LOCALAPPDATA%\victory` and settings and logs under
`%LOCALAPPDATA%\foxhound`; the launcher also makes one desktop shortcut. Nothing else.

**"My antivirus flags Foxhound.exe."** The launcher of 0.2.0-pre.2 was flagged by 3 of 68 engines on
VirusTotal (Symantec ML.Attribute.HighConfidence, Bkav and SecureAge: machine-learning and generic verdicts). It
did things malware also does: it read F1 and F2 while another program was in front, forced its menu to the front,
changed another program's window, made the desktop shortcut through the Windows Script Host and ended processes
with `taskkill`. Since 0.2.0-pre.3 the game's own window handles F1, F2 and its display mode, and the launcher does
none of those things. Neither program is signed (a code-signing certificate costs money every year). The release
lists the SHA-256 of every file, and the source builds both programs with one script, so you can compare.

**"Error: reading ...: Access is denied. (os error 5)".** `victory run` was given a folder where it wanted the
title's `.exe` (Windows answers a read of a folder that way). Since 2026-11-27 a folder is accepted and the
executable in it is used; the launcher asks for the folder only.

**I get 10 to 15 fps on a card like yours.** Three things to check. (1) The first run compiles pipelines while
you play (see *Quick start*): judge the second run. (2) The switch set matters: started with plain `victory run`
or another fork's script, most of what makes this fork fast is off. The launcher sets all of it. (3) Under 32 GB
of RAM or under 12 GB of VRAM the Series X profile swaps: choose "1080p class". If it is still slow, open an
issue with the newest file of `%LOCALAPPDATA%\foxhound\logs` (launcher: "Logs").

**Where do I get the title?** From your own console and your own purchase. No game files are here, none are
linked, and requests for them are closed without an answer.

## What you need

- **Windows 11 or Windows 10** (x64), a CPU with AVX2, 32 GB of RAM or more, an SSD. Windows 10's own Direct3D 12
  lacks the Shader Model 6.6 descriptor heaps that every translated shader uses. There `victory.exe` loads
  Microsoft's newer runtime (the D3D12 Agility SDK) from a `D3D12` folder beside it: `scripts\get-d3d12.ps1 -Dir
  <the folder of victory.exe>` fetches it from nuget.org and keeps it only when Microsoft signed it
  (`build-launcher.ps1 -Package` puts `agility\D3D12` into the release folder). On Windows 10 without it the
  launcher offers to fetch it before the first start; without the folder the program says so and stops. Tested on
  Windows 10 22H2.
- **RAM and page file together at least 52 GB**, or a page file whose size Windows manages (the default). While
  the game runs the test PC commits about 48 GB in all; past Windows' limit the title stops ("Failed to
  allocate ..."). The launcher warns before Play when the page file is off or too small, and says how to fix it.
- An NVIDIA GeForce RTX GPU with a recent driver for DLSS (RTX 40 or later for Frame Generation, with
  hardware-accelerated GPU scheduling on). Any Direct3D 12 GPU with shader model 6.6 and mesh shaders runs the
  layer without DLSS.
- **Your own copy** of the title's supported Xbox Series build (its folder).
  Other builds may start, but the image patches (1440p output, FidelityFX path, frame rate) check every byte
  they change and leave a differing build alone.
- [Rust](https://rustup.rs) (the toolchain is pinned in `rust-toolchain.toml`; rustup fetches it), and the
  **Visual Studio Build Tools** with "Desktop development with C++" (MSVC and a Windows SDK).
- For DLSS: NVIDIA's **Streamline SDK** (below). You download it yourself; nothing of NVIDIA's is in this
  repository.

## Build

```powershell
git clone https://github.com/readmet3xt-lab/foxhound
cd foxhound
cargo build --release --locked -p victory
```

The diagnostics build (frame timelines, captures, GPU timing) is optional:
`cargo build --locked --profile diag -p victory --features diagnostics`.

## Set up

1. **Point it at your copy.** Copy `victory.example.toml` to `victory.toml` (git-ignored) and set `game_dir` to
   your copy's folder. Keep your files **outside** this repository; the tools refuse otherwise.

   ```toml
   [paths]
   game_dir = 'D:\Games\MyCopy'
   ```

2. **DLSS (optional, recommended on RTX).** Download the Streamline SDK release from
   <https://github.com/NVIDIA-RTX/Streamline/releases> (tested: `streamline-sdk-v2.14.16.zip`; it comes under
   NVIDIA's RTX SDK license, which you accept yourself), unpack it **outside** the repository, and point foxhound
   at its `bin\x64` folder:

   ```powershell
   [Environment]::SetEnvironmentVariable('VICTORY_STREAMLINE_DIR', 'D:\sdk\streamline-sdk-v2.14.16\bin\x64', 'User')
   ```

   Check it without the title: `target\release\victory.exe upscaler-check --device` (and `--present` for Frame
   Generation). Details: [docs/dlss.md](docs/dlss.md). Without Streamline the launcher runs without DLSS.

3. **Nothing else.** The launcher translates the shaders and compiles the pipelines before each start
   (`-PrepareOnly` does only that; `-NoPrepare` skips it).

## Run

`Foxhound.exe` (see *Quick start*) is the way meant for playing. `Foxhound.exe --play` starts at once with the
saved settings; `--game <folder>` sets the game folder. The script below does the same from PowerShell, for
development:

```powershell
.\scripts\play-foxhound.ps1 -Exe 'D:\Games\MyCopy'
```

| Option | What |
|---|---|
| *(none)* | Series X profile, 2560x1440, DLSS Balanced (if Streamline is set up), all fixes on |
| `-Dlss off` / `dlaa` / `balanced` / `performance` | the title's own upscaling, or another DLSS mode |
| `-FrameGen` | DLSS Frame Generation (about +1.4 GB of VRAM) |
| `-SeriesS` | the Series S profile: 1280x720 inside, faster, softer |
| `-Res 1080to1440` / `4k` | scene at 1080p upscaled by the title / the stock 3840x2160 output |
| `-Build diag` | the diagnostics build |
| `-More @{VICTORY_X='1'}` | add or override any switch |
| `-PrepareOnly` / `-NoPrepare` | only translate shaders and compile pipelines / start without doing so |

Full screen: start the game, then run `.\scripts\fullscreen.ps1` in another window (borderless, the size of the
monitor the game is on).

Logs go to `%LOCALAPPDATA%\victory\logs`, saves to `%LOCALAPPDATA%\victory\data`. Close the game window to quit.

### Shaders and pipelines

Before the game window opens the launcher runs `victory.exe shaders` (the title's shaders translated, once per
build of foxhound and per set of switches: 2-4 minutes) and `victory.exe warm` (every pipeline that earlier sessions
asked for, compiled by the GPU driver: seconds, or minutes after a new build or driver). It runs both with the
switches of the run itself; translations made with other switches are not found by the run. Runs write down every
pipeline the title makes (`VICTORY_PIPELINE_BOOK=1`), so a scene stutters at most the first time it is ever seen.

The NVIDIA driver keeps its compiled pipelines **per program path**: a build run from another folder starts cold.

## Switches worth knowing

Every `VICTORY_...` switch is described in a comment where the code reads it. The launcher's full set is in
`scripts/play-foxhound.ps1`; these are the ones foxhound added or changed:

| Switch | Launcher | What |
|---|---|---|
| `VICTORY_DLSS`, `VICTORY_DLSS_MODE` | `quality` | DLSS Super Resolution through the title's FidelityFX dispatch |
| `VICTORY_FRAMEGEN` | off (`-FrameGen`) | DLSS Frame Generation, with the picture before the HUD tagged |
| `VICTORY_NATIVE_1440P` | on | Series X renders and outputs 2560x1440 (image patched) |
| `VICTORY_NATIVE_ULTRAWIDE` | off (launcher: Resolution 3440) | Series X renders and outputs 3440x1440 (image patched; same 1440p-tall profile, wider) |
| `VICTORY_SOFT_VIEWS` | `copies` | the title's tiled-heap page mappings kept without Windows views: no freezes at scene cuts |
| `VICTORY_WC_NO_BACK`, `_MIN_KB` | `1`, `1024` | shader writes into big write-combined copies are not copied back |
| `VICTORY_AMBIENT`, `VICTORY_AMBIENT_SPECULAR` | `0.8`, `1` | estimates of indirect light and of reflections (no ray tracing) |
| `VICTORY_EARLY_DEPTH` | on | pixel programs keep the console's early depth test |
| `VICTORY_LOOPS_WAVE` | `1` (in the code) | compute programs that depend on the GPU's waves keep each wave together through their loops (`2`: every compute program, `0`: off); fixes water tiles dropped on NVIDIA |
| `VICTORY_LDS_FIRST_INIT` | on (in the code) | a thread group's first thread always sets up its shared memory (`0`: only if its lane runs, as the console); fixes dark water tiles at edges |
| `VICTORY_DSTORAGE_PRIORITY`, `VICTORY_DSTORAGE_WORKERS` | `-1`, all processors (in the code) | the threads that unpack streamed assets run below normal priority, so the frame's threads get the processors first (`0`: normal, as before) |
| `VICTORY_PLACED_READS` | off | experimental: a fill of constants that reads what a buffer copy earlier in the same submission wrote is done on the card out of that copy's source, instead of waiting about 30 ms for the card. It takes 9 to 14 ms off every frame of an early cutscene (slow seconds 61 to 28 of 256), but in two of four runs one character's skin was drawn as coloured noise and dark blocks showed on water around objects. A guard for the cause found is in; it is not tested enough to be on |
| `VICTORY_BUFFERS_AHEAD` | 4096 (in the code) | buffers of 64 KiB made by a background thread before the title asks for thousands of them in one frame (`0`: each made when asked for) |
| `VICTORY_VRAM_BUDGET_MB` | launcher: "VRAM limit" | the most video memory the layer plans with (not given: what Windows reports) |
| `VICTORY_LDS_BOUNDS` | on (in the code) | compute programs' reads outside their shared memory give 0 and writes are dropped, as on the console (`0`: as before) |
| `VICTORY_RAW_VIEW_CLAMP` | on (in the code) | raw buffer views stay inside their buffer (from fxceless/victory-fork) |
| `VICTORY_LDS_LOOP_ATOMICS` | on (in the code) | shared-memory atomics in loops do not wait for the whole thread group (`0`: they do, as before): the cloud tiles' sort keeps all its tiles |
| `VICTORY_ACTIVATE_RAYS` | on (in the code) | the screen probes' ray activation pass runs (`0`: left out, as before: magenta and violet casts) |
| `VICTORY_SAMPLER_ORDER` | on (in the code) | static samplers are given to the driver in one fixed order in every process (list in the cache folder), so its shader cache finds the title's pipelines again (`0`: in the order each run makes them, as before) |
| `VICTORY_ADAPTER` | not set | the graphics card to run on, by a part of its name (not given: the card with the most memory of its own; the launcher shows the same one) |
| `VICTORY_TEXSPK_PASS_MS` | launcher: `8` | a frame's runs of the pass over textures picked by index take at most this many ms together; the rest waits a frame (`0`: each run 16 ms on its own). By Dastano (PR #13) |
| `VICTORY_PASSES_HOT` | launcher: `1` | the helper threads are woken at each submission's start (µs they wait awake; `0`: off). By Dastano (PR #13) |
| `VICTORY_PRELUDE_POOL` | on (in the code) | the small lists that run before a list's work come from a shared pool while that work runs (`0`: each list keeps its own: about 1,100 alive instead of about 190) |
| `VICTORY_WIDE_THREADS` | three eighths of the logical processors, 2 to 8 | the threads that copy changed title buffers for a submission (it was a quarter, 2 to 6) |
| `VICTORY_HELPER_PRIORITY` | `1` | the layer's threads that a frame waits for run above normal priority (`0`: normal) |
| `VICTORY_PRELUDE_UPLOADS`, `VICTORY_SHOW_NEW_LATER`, `VICTORY_TABLED_REREAD` | on | texture upload order and slot changes (flicker, device losses) |
| `VICTORY_SYNC_IN_PLACE`, `VICTORY_SPANS_QUICK`, `VICTORY_HEAP_SYNC_AT_SUBMIT` | on | cheaper descriptor-heap bookkeeping |
| `VICTORY_PORT_CONSTANTS` | off | the title's constants heap read in place: less CPU, but on a 12 GB card the GPU then waits (slower overall; measured again 2026-11-28: constant fills 4,693 to 68 a frame, the submitting thread 31.5 to 27.5 ms, the frame 34.3 to 37.2 ms) |
| `VICTORY_BURY_ASIDE` | on (in the code) | objects the layer let go are released by a thread of their own, not by the thread that tells the title the card is done (`0`: as before) |
| `VICTORY_PLANE_SAME` | on (in the code) | single-channel one-level textures are uploaded again only when their bytes changed (`0`: by every list, every frame) |
| `VICTORY_FAULT_ASK` | off | `1`: a write fault on a block another thread is opening asks Windows whether it is writable, as before (slow in cutscenes) |
| `VICTORY_PLANE_PIN` | off | `1`: uploads of CPU-written planes always take the runtime's mapping lock, as before |
| `VICTORY_STORE_BESIDE`, `VICTORY_GUARD_HOT` | launcher: `1`, `50` | the title's single stores into guarded memory are done beside the guard; a block written again and again is left open for that many ms |
| `VICTORY_TEXTURES_BACK` | on (in the code) | textures made in the PC's memory are made in the card's again once it has room (`0`: they stay) |
| `VICTORY_ALLOCATOR` | mimalloc (in the code) | the allocator of the layer's own code (`system`: the Windows heap, as before); the title's and the driver's memory are not touched |
| `VICTORY_ROOM_REAL` | on (in the code) | no room for new textures while the card's memory in use is within 256 MB of its budget, whatever lies free inside texture blocks (`0`: as before) |
| `VICTORY_DSP_CONVOLVE`, `VICTORY_DSP_GAIN` | on, `2` | the audio DSP's mono convolutions (in-world speakers, reverb); `0` turns them off, the gain sets their level |
| `VICTORY_SPLIT_SUBMIT` | off | `N`: a submission goes to the card as one call per N runs instead of one call; against device losses near a full card on AMD RDNA2 (PR #30, by Ingenioeren, after Belobug) |
| `VICTORY_RESIDENCY_LIMITED` | RAM test | `1`: the memory budgets of a PC with 32 GB or less, whatever the RAM (`0`: never); against device losses as the world streams in on AMD RDNA2 (PR #31, by Ingenioeren, after Belobug) |
| `VICTORY_FSR_RESET` | off | `1`: the title's own FidelityFX upscaling runs with its history reset every frame, against trails behind moving people on that path (PR #32, by Ingenioeren) |
| `VICTORY_HID_PADS` | on | `0`: gamepads from XInput only; on, DualShock 4, DualSense and DualSense Edge are also read over raw HID (USB and Bluetooth) in the slots XInput leaves free (PR #59, by hatefulpineapple) |
| `VICTORY_KEEP_AWAKE` | on | `0`: Windows may sleep while the game runs (a gamepad does not reset its idle timer) |
| `VICTORY_HDR_INFO`, `VICTORY_HDR_ENABLED` | off | tests only: fill the title's HDR display information, or answer that HDR is on (the picture is still SDR) |
| `VICTORY_ASK_HOLD_ALL` | off | `1`: a write-watch asking holds all memory, as before |
| `VICTORY_SCRATCH_WB` | on (in the code) | the lists' scratch memory is write-back memory the card reads (`0`: write-combined, as before) |
| `VICTORY_EXACT_POOL_MB` | 256-320 | buffers for card compares kept for reuse (`0`: none) |
| `VICTORY_LIBRARY_SAVE_BUSY_S` | `180` | how often the pipeline library may be saved while new pipelines keep coming (20: as before) |
| `VICTORY_SETTINGS_DUMP`, `VICTORY_SETTINGS_SET` | not set | diagnostics: the title's graphics settings written to a file when they change; single fields of them set (hex `offset:value`) |
| `VICTORY_WC_BAR`, `VICTORY_COPY_BESIDE` | off | measured 2026-11-28 and left off: the first flickers and breaks faces, the second makes textures load late |
| `VICTORY_FRAME_INTERVAL_MS` | off | experimental: the title's own 30 fps setting patched to a higher rate |
| `VICTORY_BVH_BUILDER` | off | the title's ray tracing (slow, broken) |

## How it works, and the findings

- [docs/architecture.md](docs/architecture.md): the layer's parts.
- [docs/findings.md](docs/findings.md): measurements behind the choices.
- [docs/dlss.md](docs/dlss.md): DLSS and Frame Generation.
- [docs/fork-ray-tracing.md](docs/fork-ray-tracing.md): the title's ray tracing and the light estimate.
- [docs/ray-tracing-rt-cores.md](docs/ray-tracing-rt-cores.md): hardware DXR 1.1 `RayQuery` lifting, XDXR compressed-index decoding, and known RT gaps.
- [docs/replay.md](docs/replay.md): recording a frame and replaying it.
- [docs/asset-policy.md](docs/asset-policy.md): what may and may not be in this repository.

## Contributing

Issues and pull requests are welcome. Never attach or commit anything from the game: files, shader dumps or
extracted data. Describe faults technically. `cargo xtask policy` (also the pre-commit hook in `.githooks/`)
checks the asset policy.

## Credits

A tree of other people's work with more on top. This repository starts from one commit; the history of the work
before it is in the projects named here, whose authors wrote most of this code.

- **[readmet3xt-lab/foxhound](https://github.com/readmet3xt-lab/foxhound)**: the NVIDIA RTX / DLSS / Frame Generation / 32 GB RAM base this tree is built on.
- **[Dastano/foxhound (`native-rt`)](https://github.com/Dastano/foxhound/tree/native-rt)**: GPU XDXR compressed-index decoder, hit normals, `decode+plain` face winding, AnyHit/front-back RayQuery lifting, `VICTORY_AMBIENT_RT`, and DXR budget tuning ([PR #3](https://github.com/aleksesipenko/VIctory-RTX/pull/3)).
- **iugmojk**: Wave64 → Wave32 convergent `v_readfirstlane_b32` cross-half exchange fix ([PR #4](https://github.com/aleksesipenko/VIctory-RTX/pull/4)).
- **Fran-co-F** ([Issue #1](https://github.com/aleksesipenko/VIctory-RTX/issues/1)) & **Ahyildiz** ([Issue #2](https://github.com/aleksesipenko/VIctory-RTX/issues/2)): compressed XDXR BVH4 leaf validation and Blackwell RTX 5080 testing/reports.
- **[VIctory](https://github.com/Marvisak/VIctory)** by Marvisak and its contributors: the loader, the runtime
  services, the Direct3D 12 back end and the shader recompiler.
- **[fxceless/victory-fork](https://github.com/fxceless/victory-fork)** and the people whose pull requests it carries.
- **[avatarmanz/VIctory-7900XTX](https://github.com/avatarmanz/VIctory-7900XTX)**: the submission line, write
  guards, relay and much of the speed work this fork starts from.
- **[codec-d/cool_fox](https://github.com/codec-d/cool_fox)**: the base this fork was taken from.
- **[DexNom/VIctory](https://github.com/DexNom/VIctory)**: native 1440p output, the FidelityFX path on Series X,
  ray tracing fixes.
- **[Belobug/VIctory-Belobug-AMD](https://github.com/Belobug/VIctory-Belobug-AMD)**: the light estimate, renderer
  ports (constants heap in place, heap records), texture upload order, the frame rate switch; ported commits name
  their source.
- Fixes taken as source patches, each read line by line: the BC7 rotation fix (fxceless), violet probe leftovers
  dropped from the light estimate (Ahyildiz, after Belobug), raw buffer views kept inside their buffer
  (lichenlang89, by way of CuteBooty/victory-8gb), dynamic descriptor slots given back only to their own heap
  (fxceless/victory-fork#1324), statistics kept out of release builds (LucaruluDev).
- **[trustno1-coder/VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA)** and the authors of the
  commits ported from it in v0.8, named in each commit: Yve (audio DSP convolution), qlfu, Ethan Anderson,
  Wiktorxd-1, 0xkn0wh3r3, harrisotiropoulos-jpg, mint17, BE29ZZ (with ToolxMaster, Miquella135, adrianmjim and
  Robotniq), Capt-Speed, henriazz10 and shawn.
- **[FQY55kai/ZJOU-VICTORY](https://github.com/FQY55kai/ZJOU-VICTORY)**, **[myokex/victory-amd](https://github.com/myokex/victory-amd)**
  (with Spexivus, joroyt and tightfall), Joshua Odom, **Geckomacabre** and **cxy0072019-sketch**.
- **[XCL](https://github.com/ivall/xcl)** (GPL-2.0-only) was read for how the same title behaves under another
  layer; no code of it is here.
- **[Microsoft silicon-rans](https://github.com/microsoft/silicon-rans)** (MIT): the rANS probability models of the
  BCPack decoder (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
- NVIDIA Streamline, DLSS and Reflex are NVIDIA's; they are loaded at run time from a folder you supply.
- Much of this fork's code was written with [Claude Code](https://claude.com/claude-code).

## Mods

Every `.dll` in `%LOCALAPPDATA%\victory\mods` is loaded, in name order, just before the title starts (PR #37, by
openragee). Each is named in the log, loaded or not. A mod runs inside the game's process with full access: only
put DLLs there that you trust, and say so when you report a crash.

## What is and is not here

- **No part of the title is in this repository or its releases**: no files, code, shaders, textures, audio,
  screenshots or footage, and no links to any of them. The places the image patches change are checked against
  the length and BLAKE3 hash of the stock bytes, not against copies of them; shader identifiers in the code are
  hashes and short names the layer looks for in your copy at run time.
- foxhound is a compatibility layer: it reads the files of **your own, legally obtained copy**, translates its
  graphics commands and shaders on your PC while it runs, and keeps the translations in a cache folder on your PC.
  Nothing it makes from your copy is uploaded or shared; neither program goes online.
- It is meant only for a copy of the title that you own and may run. It contains no game files, keys or
  decryption, and no tools or instructions to obtain, decrypt or extract a copy. Requests for game files, or posts
  that link to them, are deleted.
- **Official downloads come only from this repository's
  [Releases](https://github.com/readmet3xt-lab/foxhound/releases).** Repacks or bundles distributed elsewhere,
  especially ones that include game files, are not made, checked or endorsed by this project.
- foxhound is not affiliated with or endorsed by the title's developer or publisher, Microsoft/Xbox, NVIDIA or AMD.
  Names and trademarks belong to their owners.
- It is provided as is, without warranty of any kind (see [LICENSE](LICENSE)). Nothing here is legal advice.

## License

GPL-3.0-or-later, as VIctory. See [LICENSE](LICENSE); the one file that is not covered is named in
[docs/asset-policy.md](docs/asset-policy.md).
