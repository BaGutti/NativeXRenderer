# Changelog

NativeXRenderer's releases, newest first.

A version is `MAJOR.MINOR.PATCH` ([`include/native_x_renderer/version.h`](include/native_x_renderer/version.h)):

- **`MAJOR.MINOR` is the interface a game uses.** That interface is the headers in
  [`include/native_x_renderer/`](include/native_x_renderer/) (the hooks, the calls, the profile, the setup calls) and the
  public `native_x_renderer.*` settings, as [`docs/public-interface.md`](docs/public-interface.md) lists them. `MINOR`
  goes up whenever that interface changes. `MAJOR` stays 0 until the interface is declared stable.
- **`PATCH` goes up for a release that a game takes without changing its side.**

Each release is a git tag `vX.Y.Z`. The game's log names the version and the commit at the start, for example
`NativeXRenderer 0.12.0 (v0.12.0-3-g1a2b3c4)`. When you report a problem, quote that line. The decision numbers (`Dn`,
[`docs/decisions.md`](docs/decisions.md)) are this repository's own: a copy of it inside another project may give the
same numbers to other decisions.

## Lines

| Line | Branch | The ReXGlue SDK it builds with |
|---|---|---|
| 0.12 | `main` | ElGuslml/rexglue-sdk's [`main`](https://github.com/ElGuslml/rexglue-sdk) (`feat/sdk-0.13` until 2026-12-08): upstream's 0.13 with the fork's changes (D195); 0.12.1 and later need its change 143 (D200) |
| 0.11 | `0.11.x` | ElGuslml/rexglue-sdk's [`recomp`](https://github.com/ElGuslml/rexglue-sdk/tree/recomp) branch: upstream's nightly of 2026-10-02 with the shared fixes and changes 26-33 (D89) |

New work goes to `main`. A fix also goes to `0.11.x`, as a `PATCH` release there, while games that need it are still on
that line.

## Unreleased

### Changed

- **License: GPL 3.0 only, with additional terms** (D-next-8), instead of MIT. A game shared with this renderer has to be
  open source under GPL 3.0 and keep the credit in [`ADDITIONAL-TERMS.md`](ADDITIONAL-TERMS.md). Earlier versions
  stay MIT.

### Added

- `SetTextureCopy` (D-next-9): a texture that is the game's own copy of another takes the folder's image named by the
  original's hash.
- **Packs of images for the game's textures** (D-next-10): `SetTexturePacks` takes several folders, a later one's image over
  an earlier one's. An image may be a `.dds` file with its mips (BC1 to BC5, BC7, 8-bit RGBA); it is read when the game first draws
  its texture, and the images stay within `texture_memory_mb`. `texture_reload` reads again what changes while the
  game runs.
- Images for textures of every flat format, normal maps and one or two channel ones too.
- `Profile::fill_screen_edge` (D-next-11), off unless the game asks: at a render scale above 1, the picture's first row and
  column, which a full-screen background does not reach, no longer show the 3D scene behind a menu. The setting
  `native_x_renderer.fill_screen_edge` turns it off.
- `Profile::small_scene_width`, `small_scene_height` and `small_scene_resolve_outer_caller` (D-next-37), 0 unless the game
  names them: the scenes a game draws for a picture in a menu are drawn at twice the render scale and antialiased, with
  DLSS and FSR too.
- **Linux** (D-next-12), with the SDK's SDL window on X11 or Wayland. Nothing changes for a game on Windows. DLSS and FSR
  3.1 are not built there. The first three changes are Parker Rowe's.
- `ray_tracing_debug` (experimental, off by default): the main view's scene rebuilt for ray tracing, seen in place of
  the view (D-next-15).
- `ao_rays` (experimental, off by default): the ambient occlusion with rays through that scene too (D-next-16); their
  noise is cleaned before it is joined with the depth's, so that moving faces show no blotches (D-next-42). They pass
  the sides of a listed character's triangles (cartoon_textures) the game does not draw, which left black patches on
  hair made of layers (D-next-49).
- `reflections` (experimental, off by default): the 3D view's floor reflects the scene, by rays too (D-next-17), and so
  do shiny clothes, metal and instruments (D-next-18; `Profile::specular_map`).
- `bounced_light` (experimental, off by default): lit surfaces light the ones beside them, by the same rays (D-next-19).
  `SetBouncedLightLimit`: the game may hold it down for a while, without changing the setting (D-next-38).
- `ray_shadows` (experimental, off by default): the band and the stage cast shadows, by the same rays (D-next-20), of
  what lies within 4 meters (D-next-44). They
  and the bounced light reach what is cut out by its alpha too, such as ripped jeans (D-next-23).
- The reflections stay sharp near what they mirror (D-next-21).
- `dust` (off by default): motes of dust float in the main 3D view's lights (D-next-25); it needs no ray tracing.
- `smoke` (off by default): smoke rises through the main 3D view's light beams (D-next-26); it needs the ambient
  occlusion.
- `depth_of_field` (0, the game's own, by default) and `BlurBackground`: the depth of field at the output's resolution,
  with discs as a lens makes (D-next-27).
- `bloom` (0, the game's own, by default) and `SpreadBloom`: part of the game's bloom spread farther and smoother, as
  through a lens (D-next-29).
- On Linux, AMD FSR 4 behind `antialiasing`'s `fsr_*` modes (native antialiasing and upscaling), with the library that
  fsr4up-vk builds beside the game (`NATIVE_X_RENDERER_FSR4_LIBRARY`); SMAA without it or on a GPU that cannot run it
  (D-next-32).
- `highlights` with the upscaling modes too: the 3D view's reduced target in floats (D-next-33).
- FSR no longer stops the renderer's thread in the middle of each frame (D-next-34).
- Lamps shine as much with the upscaling modes as without them (D-next-35).
- `highlights` (off by default): the main 3D view drawn in floats instead of the game's 8 bits, so that what is brighter
  than white keeps its shape and its color, brought back below white at the view's end (D-next-31). Not with an
  upscaling mode yet.
- `lighter_rays` (on by default) and `SetTargetFrameRate`: the ray tracing sends fewer rays while the graphics card
  cannot keep the game's frame rate; the bounced light and the shadows cost less for the same image (D-next-30).
- `ray_quality` (ultra by default): how many rays the ray tracing sends, in four levels; `lighter_rays` now goes down
  through them, below high only while frames come late for a while (D-next-36).
- `hd_textures` (off by default): the game's textures from a pack of larger ones in BC7, read as they are first drawn
  and kept within `hd_textures_memory` (D-next-28).
- `cartoon` (0, off, by default) draws the characters listed in the file `cartoon_textures` as a cartoon (D-next-43): the light
  on them in a few steps, a black outline, thin or thick, or both, as the file says for each. `cartoon_step`,
  `cartoon_top` and `cartoon_soft` set the steps. `cartoon_outline` (2) limits the outline of all of them: 0 none, 1 thin,
  2 as the file says (D-next-46). `unlit=1` there keeps `bounced_light` and `ray_shadows` off a character
  whose colors take no light (D-next-50).

### Fixed

- A message of DiligentCore that repeats no longer fills the log: its first 5 are written, then only the 10th, 100th,
  1000th with the count. A game whose dynamic heap stayed full wrote 10 GB in nine minutes (D-next-48). DiligentCore patch
  0018: the heap's wait for space before it idles the GPU starts from zero, not from whatever the stack held. Patch 0019:
  a buffer that finds the heap full is named in the log, with its size and the pages taken since the last frame.
- An image in place of a texture that the game keeps as B, G, R, A (8_8_8_8, 1_5_5_5) had its red and blue swapped. An image
  already made with them swapped to make up for it shows them swapped now. `texture_dump` writes the 8_8_8_8 files with their
  colors as drawn.
- An image larger than a texture without mips shimmered: its own mips are used.
- On Linux: a fullscreen game drew at the size its window had before its first frame (D-next-13), and could crash as it
  closed (D-next-14).
- A program that a game loads both ways, from memory and inside a command, was copied again at every change between the two,
  and every copy was kept until the game closed (D-next-45). Memory grew faster than it should; some growth remains.

## 0.12.1 (2026-12-08)

A patch release of the 0.12 line: nothing changes on the game's side. It builds with ElGuslml/rexglue-sdk's `main` from
its change 143 on (D199, D200).

### Fixed

- The observer on the ReXGlue SDK 0.13 compares the draws again: the driver gives each executed draw the address of its
  packet, which the observer matches with the D3D call that wrote it (D200). Without it the observer said "0 of 0 draw
  calls" while the game drew. Needs the SDK fork's change 143 (`CommandProcessor::packet_address()`).

### Documentation

- [`docs/public-interface.md`](docs/public-interface.md): what a game may depend on. The headers, the profile and the
  settings are split into public ones (player options, game choices, tool modes), internal switches and diagnostics
  (D199).
- [`CONTRIBUTING.md`](CONTRIBUTING.md), and GitHub templates for bug reports, integration help, feature requests and
  pull requests.

## 0.12.0 (2026-12-08)

The line for the ReXGlue SDK 0.13. Decisions D195 to D198 on top of 0.11.0.

### Changed: the game's side must change

- **NativeXRenderer is a Xenos graphics driver of its own,** `gpu.driver = native`, served by a module of the game's
  executable (D195). SDK 0.13 removed the hooks into its GPU plugin that 0.11 used.
  - `Initialize(profile, graphics, window, cache_root)` is gone. The game now calls:
    - `RegisterSettings(registry)` in `OnConfigure`;
    - `SetProfile(profile)` before the graphics driver starts;
    - `RegisterModules(modules)` in `OnRegisterModules`.
  - The game sets `gpu.driver = native` when `Requested()` is true.
  - The tool modes (`ToolModeRequested`, `RunToolMode`) run from the app's `GetRequirements` and `OnInit`.
  - The Beatles: Rock Band's `src/tbrb_app.h` is the example, and [`docs/integrating-a-game.md`](docs/integrating-a-game.md)
    has the steps.
- **There is no fallback to the Xenos path at run time.** If the renderer cannot start, the title does not launch, and
  the launcher offers the Xenos path.
- **The settings are `native_x_renderer.*` settings of one owner.** Their old flat names (`native_x_renderer_*`) are
  still read as aliases. `native_x_renderer.enabled` is the old `native_x_renderer`.
- `hooks.h` includes the SDK 0.13 header `<rex/ppc/hook.h>`.

### Fixed

- Closing the game no longer hangs: the driver's `DetachTitle` stops the renderer's thread and destroys the draw path
  before the SDK unloads the title (D196).

### Added

- `native_x_renderer.nvidia_present_method` (`native`, `dxgi`, `auto`; empty leaves the driver alone) writes NVIDIA's
  "Vulkan/OpenGL present method" into the driver's profile for the game's executable (D197). With the driver's `auto`,
  overlays show D3D12 until the first Alt+Tab and Vulkan after it.
- The version: `version.h`, `kVersionPatch`, `kVersionString`, `NATIVE_X_RENDERER_VERSION` in CMake, and the commit in
  the startup log's line (D198).

## 0.11.0 (2026-12-08)

The first tagged release, on the `0.11.x` branch: decisions D1 to D194. It builds with ElGuslml/rexglue-sdk's `recomp`
branch. The games call `Initialize(profile, graphics, window, cache_root)`, and the Xenos path stays as the fallback if
the renderer cannot start.

What it does:

- **Drawing.** It draws the game's XDK Direct3D calls on DiligentCore (Vulkan), at any resolution and aspect ratio, with:
  - the game's textures, occlusion queries and display gamma;
  - a persistent pipeline cache, and a pipeline list compiled before the game starts (D129).
- **Image quality.** SMAA, FXAA, NVIDIA DLAA and DLSS, AMD FSR 3.1, AMD FSR 1 and NVIDIA Image Scaling.
- **Ambient occlusion.** Its own, XeGTAO.
- **Tools.** The trace and the observer, for mapping a new game's D3D layer.
- **The last decisions before the tag:**
  - the pipeline list's shader scan looks at every byte (D189);
  - a lost Vulkan device logs the driver's fault (D190);
  - no ambient occlusion on a view whose depth only blended draws wrote (D191);
  - occlusion queries answered per use, with each query's end submitting the frame's commands so far (D192, D193);
  - a query's count is not rounded to 0 at the game's resolution (D194).

The interface's versions before the tags (`kVersionMinor`; no releases were made of them):

| Version | Date | What changed for the game |
|---|---|---|
| 0.11 | 2026-11-21 | The log measures the PC it runs on (D181) |
| 0.10 | 2026-11-11 | The view's jitter for the draws after the upscale point that test its depth (D161) |
| 0.9 | 2026-11-10 | A view over two frames: DLSS and FSR 3.1 run once a pair (D159) |
| 0.8 | 2026-11-10 | DLSS's model, and the history reset at camera cuts (D156-D158) |
| 0.7 | 2026-11-08 | The pipeline list beside the game, and its tool modes (D129) |
| 0.6 | 2026-10-16 | Depth resolves, and the scene resolve named by two return addresses (D64, D65) |
| 0.5 | 2026-10-15 | The profile describes what changes between XDK versions (D59, GRAW) |
| 0.4 | 2026-10-14 | The launcher's renderer row |
| 0.3 | 2026-10-13 | The sync-only command processor and the swap chain (Phase 2) |
| 0.2 | 2026-10-13 | The trace, the observer and the hooks (Phase 1) |
| 0.1 | 2026-10-13 | The project (Phase 0) |
