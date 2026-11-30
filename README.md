# Worm's Garden Adventure 3D

A 2D-to-3D conversion of the supplied `Start2Dto3D.py` garden-maze game, written entirely with
**Python + NumPy + Pillow + Pygame**. No game engine and no third-party 3D renderer is used: all
meshes, 4x4 transforms, camera maths, near-plane clipping, rasterisation, depth testing, shading
and texture sampling are implemented in this repository.

Course: Computer Graphics Programming (GEIAL31L-B2a), Institute of Informatics, University of Miskolc.

---

## Quick start

```bash
python -m pip install -r requirements.txt
python worms_garden_3d.py
```

Tested with **Python 3.12.11**, **NumPy 1.26.4**, **Pygame 2.6.1**, **Pillow 10.x** on Linux.
Windows and macOS work with the same commands (use `py` instead of `python` if needed).

No external asset files are required: the grass texture is generated procedurally with Pillow at
start-up.

## Controls

| Key | Action |
| --- | --- |
| `W` `A` `S` `D` / arrows | Move the worm (camera-relative) |
| `SPACE` | Jump (real vertical motion, gravity-based) |
| `Q` / `E` | Orbit the camera left / right |
| `P` | Toggle **perspective / orthographic** projection |
| `C` | Toggle third-person follow / elevated camera |
| `F` | Toggle distance fog (graphics extension) |
| `M` | Toggle minimap (gameplay extension) |
| `F1` | Toggle wireframe overlay (debug) |
| `F3` | Toggle FAST painter renderer / software **Z-buffer** renderer |
| `R` | Restart the level |
| `ESC` | Quit |

## What is in the box

```
worms_garden_3d/
├── worms_garden_3d.py      # the whole game + software renderer (single file)
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
├── screenshots/            # evidence images (see below)
└── tests/
    └── test_graphics.py    # numerical + gameplay assertions, no pytest needed
```

Run the tests:

```bash
python tests/test_graphics.py
```

## Feature map (handbook Part A)

| Requirement | Where |
| --- | --- |
| World-space geometry, 1 unit = 1 maze cell | `cell_center()`, `PLAYER_SPEED`, `WALL_*` |
| Meshes from vertices/triangles, wall boxes, merged wall runs | `add_box()`, `build_wall_boxes()`, `merge_wall_runs()`, `build_static_scene()` |
| 4x4 translation / rotation / scale, homogeneous coords | `translation()`, `rotation_y()`, `scale_matrix()` |
| Camera basis (eye, target, up) | `camera_matrix()` |
| Perspective and orthographic projection | `project_camera()`, `P` key |
| Near-plane clipping (Sutherland-Hodgman) | `clip_triangle_near()` |
| Back-face culling, distance culling | `prepare_projected_triangles()` |
| Triangle rasterisation with barycentric weights | `raster_triangle()` |
| Depth buffer (z-buffer) and depth-sorted painter path | `render_zbuffer()`, `render_fast()` |
| Ambient + diffuse shading from face normals | `triangle_lighting()`, intensity term in `prepare_projected_triangles()` |
| Pillow-generated texture + perspective-correct UV | `make_grass_texture()`, UV interpolation in `raster_triangle()` |
| Jump with gravity, height-aware collisions | `update_game()`, `JUMP_*` |
| Apples (3 x 50 + 1 golden x 100), birds, water hazards, scoring, levels | `make_level_objects()`, `apple_values`, `update_game()`, `check_finish()`, `next_level()` |
| 3D animation (bird flap, apple bob, worm orientation) | `build_dynamic_scene()` |
| 3D particles (sparks, fireworks) | `particles`, `add_octahedron()` calls |
| HUD / minimap drawn after the 3D pass | `draw_ui()` |
| Numerical self-test at start-up | `numerical_self_test()` |

## Two renderers

`F3` switches between two paths that share the same world data, camera and projection maths:

1. **FAST painter path** (default): 3D triangles are transformed, culled, clipped, depth-sorted
   and filled with `pygame.draw.polygon`. Smooth interaction on modest CPUs.
2. **Software Z-buffer path**: per-pixel barycentric rasteriser in NumPy with perspective-correct
   UV sampling of the Pillow grass texture, plus fog. This is the "textbook" renderer and is
   deliberately slower; it exists to demonstrate correct hidden-surface removal.

## Measured performance (this machine, 1100x720 window)

Measured as render-only time per frame (mean of several frames, full 23x15 maze, ~1170 triangles,
1100x720 window, Linux cloud CPU):

| Renderer | Render time | Implied upper bound |
| --- | --- | --- |
| FAST painter (perspective, fog on) | 21-27 ms | ~40-45 fps |
| Software Z-buffer (perspective, texture, fog) | 210-280 ms | ~4-5 fps |

Pure-Python/NumPy software rasterisation is pixel-bound, so the Z-buffer path is intended for
stills and for the correctness demonstration; normal play uses the FAST path. Numbers depend
heavily on the CPU; re-measure on your own machine before quoting them in the report.

## Extensions (Part B)

* **Graphics extension - distance fog.** Depth-based blending towards the sky colour
  (`FOG_START`, `FOG_END`, `fog_enabled`). Toggle with `F` and compare the same view with fog on
  and off: far corridors fade out and the far-clip boundary becomes invisible.
* **Second feature - live minimap.** A screen-space reconstruction of the maze wall flags with
  apples, start, finish and the worm, toggled with `M`.

## Known limitations

* Walls are shaded with flat colours (no stone texture); the Pillow texture is mapped on the
  ground plane. Adding a wall texture would cost extra texels with little visual gain at this
  viewing distance.
* The painter path can still show minor ordering artefacts when two wall faces are nearly the
  same distance from the camera; `F3` (z-buffer) is the reference for correctness.
* Jump collision against birds is resolved by a height check, so the worm can clear a bird but
  cannot pass through a wall whose top is higher than the jump apex.
* The floor is split into 2x2-cell quads (not one giant quad) so the painter path's depth sort can
  order it against the walls; a single huge floor triangle would be drawn over near geometry.

## Screenshots

| File | Shows |
| --- | --- |
| `screenshots/screenshot_01_fast_painter.png` | Full maze, FAST renderer, third-person camera |
| `screenshots/screenshot_02_zbuffer_texture.png` | Same scene through the software Z-buffer with grass texture + fog |
| `screenshots/screenshot_03_orthographic.png` | Orthographic projection of the same maze |
| `screenshots/screenshot_04_wireframe_elevated.png` | Wireframe overlay, elevated camera (mesh/edge inspection) |
| `screenshots/screenshot_05_fog_on.png` | Extension A: distance fog enabled |
| `screenshots/screenshot_06_fog_off.png` | Extension A: identical camera, fog disabled (before/after pair) |
| `screenshots/screenshot_07_closeup_worm.png` | Close third-person camera: segmented worm, minding the corridor |

## Submission notes

* Video demonstration (2-4 min) and the technical report are attached to the GitHub **Releases**
  page to keep the repository small, and are linked here:
  * Demo video: `<add link>`
  * Technical report (PDF): `<add link>`
* Third-party code/assets: none. All geometry, textures and maths are generated in this file.
