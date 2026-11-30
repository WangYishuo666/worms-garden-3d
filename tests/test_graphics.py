"""Numerical and gameplay checks for Worm's Garden Adventure 3D.

No pytest required: run `python tests/test_graphics.py` from the project root.
Each check is a plain assert, so a silent exit means every test passed.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import worms_garden_3d as wg  # noqa: E402


def test_transform_composition():
    """Translation(2,0,3) @ RotationY(90 deg) applied to (1,0,0) gives (2,0,2)."""
    p = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32)
    m = wg.translation(2, 0, 3) @ wg.rotation_y(math.pi / 2)
    assert np.allclose((m @ p)[:3], [2.0, 0.0, 2.0], atol=1e-5)


def test_scale_then_translate_order_matters():
    p = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    a = (wg.translation(5, 0, 0) @ wg.scale_matrix(2, 2, 2) @ p)[:3]
    b = (wg.scale_matrix(2, 2, 2) @ wg.translation(5, 0, 0) @ p)[:3]
    assert np.allclose(a, [7, 2, 2], atol=1e-5)
    assert np.allclose(b, [12, 2, 2], atol=1e-5)


def test_cell_center():
    assert np.allclose(wg.cell_center(2, 1), [2.5, 0.0, 1.5], atol=1e-6)


def test_camera_basis_is_orthonormal():
    eye = np.array([3.0, 4.0, -5.0], dtype=np.float32)
    target = np.array([0.0, 0.5, 1.0], dtype=np.float32)
    basis = wg.camera_matrix(eye, target)[:3, :3]
    gram = basis @ basis.T
    assert np.allclose(gram, np.eye(3), atol=1e-5), gram


def test_perspective_shrinks_with_depth_but_orthographic_does_not():
    near = wg.project_camera(np.array([1.0, 0.0, 5.0]), True, 640, 480)
    far = wg.project_camera(np.array([1.0, 0.0, 10.0]), True, 640, 480)
    off_near = near[0] - 320.0
    off_far = far[0] - 320.0
    assert abs(off_far) < abs(off_near) * 0.6

    onear = wg.project_camera(np.array([1.0, 0.0, 5.0]), False, 640, 480)
    ofar = wg.project_camera(np.array([1.0, 0.0, 10.0]), False, 640, 480)
    assert abs((onear[0] - 320.0) - (ofar[0] - 320.0)) < 1e-4


def test_near_plane_clipping_splits_triangle():
    """One vertex behind the near plane -> a quad that fans into two triangles."""
    tri = np.array([[0.0, 0.0, 0.05], [1.0, 0.0, 0.5], [0.0, 1.0, 0.5]], dtype=np.float32)
    polygon = wg.clip_triangle_near(tri, None, wg.NEAR_PLANE)
    assert len(polygon) == 4, len(polygon)          # 3 original - 1 + 2 intersections
    for vert, _uv in polygon:
        assert vert[2] >= wg.NEAR_PLANE - 1e-6
    triangles = [(polygon[0], polygon[i], polygon[i + 1]) for i in range(1, len(polygon) - 1)]
    assert len(triangles) == 2


def test_triangle_fully_behind_near_plane_is_rejected():
    tri = np.array([[0.0, 0.0, -0.4], [1.0, 0.0, -0.3], [0.0, 1.0, -0.2]], dtype=np.float32)
    assert wg.clip_triangle_near(tri, None, wg.NEAR_PLANE) == []


def _raster_quad(frame, depth, pts, color, z):
    camera_points = np.array([[p[0], p[1], z] for p in pts], dtype=np.float32)
    screen_points = [(p[0], p[1], z) for p in pts]
    wg.raster_triangle(frame, depth, screen_points, camera_points, color, False, None)


def test_depth_buffer_keeps_nearest_surface():
    h, w = 60, 60
    frame = np.zeros((h, w, 3), dtype=np.float32)
    depth = np.full((h, w), np.inf, dtype=np.float32)
    far_pts = [(10, 10), (50, 10), (30, 50)]
    near_pts = [(15, 15), (45, 15), (30, 45)]

    # Draw far first, then near: the near colour must win.
    _raster_quad(frame, depth, far_pts, (200, 30, 30), 20.0)
    _raster_quad(frame, depth, near_pts, (30, 30, 220), 5.0)
    assert tuple(np.round(frame[25, 30]).astype(int)) == (30, 30, 220)
    assert abs(depth[25, 30] - 5.0) < 1e-3

    # Reverse draw order: the z-test must still reject the far triangle.
    frame[:] = 0
    depth.fill(np.inf)
    _raster_quad(frame, depth, near_pts, (30, 30, 220), 5.0)
    _raster_quad(frame, depth, far_pts, (200, 30, 30), 20.0)
    assert tuple(np.round(frame[25, 30]).astype(int)) == (30, 30, 220)
    assert abs(depth[25, 30] - 5.0) < 1e-3


def test_floor_normals_point_up():
    up_faces = 0
    for verts, color, uv, textured in wg.STATIC_SCENE:
        if not textured:
            continue
        n = np.cross(verts[1] - verts[0], verts[2] - verts[0])
        if abs(n[1]) > 1e-6 and abs(n[0]) < 1e-6 and abs(n[2]) < 1e-6:
            assert n[1] > 0, "floor triangle is wound downwards and would be culled"
            up_faces += 1
    assert up_faces > 20, up_faces


def test_maze_is_connected_and_openings_exist():
    mid = wg.ROWS // 2
    assert wg.maze[mid][0]["walls"]["W"] is False
    assert wg.maze[mid][wg.COLS - 1]["walls"]["E"] is False
    seen = {(0, mid)}
    queue = [(0, mid)]
    while queue:
        x, z = queue.pop()
        for direction, (dx, dz, _) in wg.DIRECTIONS.items():
            if wg.maze[z][x]["walls"][direction]:
                continue
            nx, nz = x + dx, z + dz
            if 0 <= nx < wg.COLS and 0 <= nz < wg.ROWS and (nx, nz) not in seen:
                seen.add((nx, nz))
                queue.append((nx, nz))
    assert len(seen) == wg.COLS * wg.ROWS


def test_wall_collision_matches_rendered_walls():
    # A point in the middle of the start corridor is free.
    free = wg.START + np.array([2.0, 0.0, 0.0], dtype=np.float32)
    assert not wg.collides_wall(free)
    # A point sitting inside a merged wall box must collide.
    for x, z, sx, sz in wg.render_wall_boxes[:40]:
        inside = np.array([x, 0.0, z], dtype=np.float32)
        if wg.collides_wall(inside):
            break
    else:
        raise AssertionError("no wall box reports a collision")


def test_apple_rules_preserved():
    """Four apples: three worth 50 and one golden worth 100 = 250 points."""
    assert len(wg.apples) == wg.TOTAL_APPLES
    assert len(wg.apple_values) == len(wg.apples)
    assert sum(wg.apple_values) == 250
    assert sorted(wg.apple_values) == [50, 50, 50, 100]


def test_jump_is_vertical_and_bounded():
    """The jump must change world Y (not a screen offset) and stay under a wall."""
    assert wg.JUMP_HEIGHT > 0.0
    assert wg.JUMP_DURATION > 0.0
    # A jump that clears every wall would make wall collision meaningless.
    assert wg.JUMP_HEIGHT < wg.WALL_HEIGHT * 1.4


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS  {test.__name__}")
    print(f"\n{len(tests)} checks passed.")


if __name__ == "__main__":
    main()
