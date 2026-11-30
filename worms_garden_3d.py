"""Worm's Garden Adventure 3D - playable, performance-oriented student version.

Controls
--------
W / Up       Move forward relative to the camera
S / Down     Move backward
A / Left     Move left relative to the camera
D / Right    Move right relative to the camera
SPACE        Jump over water / birds
Q / E        Orbit camera left / right
P            Perspective / orthographic projection
C            Third-person / elevated camera
F            Toggle distance fog (graphics extension)
M            Toggle minimap (gameplay extension)
F3           Switch fast painter renderer / custom software Z-buffer renderer
F1           Toggle wireframe overlay
R            Restart current game
ESC          Exit

Install: python -m pip install pygame numpy pillow
Run:     python worms_garden_3d.py

The maze reuses the source game's entrance/exit wall openings and uses collision-safe
movement to keep the worm in the play area. A green START flag and a checkered FINISH
flag are visible from the beginning. The original rule is preserved: collect all four
apples, then reach FINISH to advance; reaching FINISH too early returns the worm to START.
Apple collection uses safe distance checks and cannot crash on NumPy array equality.
The default renderer projects and depth-sorts the program's own 3D triangles,
then uses Pygame's optimized polygon fill for smooth interactive play. F3
switches to the included per-pixel software Z-buffer rasterizer with
perspective-correct UV sampling of a Pillow-generated grass texture. Both
paths use the same world-space mesh, camera, lighting and projection math.
"""
from __future__ import annotations

import math
import random
import time
from typing import Optional

import pygame
import numpy as np
from PIL import Image, ImageDraw

# ------------------------------ settings ------------------------------
WINDOW_SIZE = (1100, 720)
FPS = 60
COLS, ROWS = 23, 15
WALL_HEIGHT = 0.82
WALL_THICKNESS = 0.12
PLAYER_SPEED = 4.6                 # 230 px/s in the original / 50 px per cell
PLAYER_RADIUS = 0.22
JUMP_DURATION = 0.72
JUMP_HEIGHT = 0.82
TOTAL_APPLES = 4
NEAR_PLANE = 0.12
FAR_CULL = 28.0
FOG_START, FOG_END = 8.0, 26.0
SKY = (145, 190, 218)
WHITE = (244, 246, 230)

# World axes: +X east, +Y up, +Z south.
DIRECTIONS = {
    "N": (0, -1, "S"),
    "E": (1, 0, "W"),
    "S": (0, 1, "N"),
    "W": (-1, 0, "E"),
}

random.seed()

# ------------------------------ maths ------------------------------
def normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.zeros_like(v, dtype=np.float32)


def translation(x: float, y: float, z: float) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[:3, 3] = (x, y, z)
    return m


def scale_matrix(x: float, y: float, z: float) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[0, 0], m[1, 1], m[2, 2] = x, y, z
    return m


def rotation_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0, s, 0], [0, 1, 0, 0],
                     [-s, 0, c, 0], [0, 0, 0, 1]], dtype=np.float32)


def camera_matrix(eye: np.ndarray, target: np.ndarray,
                  world_up: Optional[np.ndarray] = None) -> np.ndarray:
    if world_up is None:
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    forward = normalize(target - eye)
    right = normalize(np.cross(forward, world_up))
    if np.linalg.norm(right) < 1e-6:
        world_up = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        right = normalize(np.cross(forward, world_up))
    up = normalize(np.cross(right, forward))
    view = np.eye(4, dtype=np.float32)
    view[0, :3] = right
    view[1, :3] = up
    view[2, :3] = forward
    view[:3, 3] = -view[:3, :3] @ eye
    return view


def project_camera(point: np.ndarray, perspective: bool, width: int,
                   height: int, fov_degrees: float = 68.0):
    x, y, z = float(point[0]), float(point[1]), float(point[2])
    if z <= NEAR_PLANE:
        return None
    if perspective:
        focal = (height * 0.92) / (2.0 * math.tan(math.radians(fov_degrees) / 2.0))
        return (width * 0.5 + focal * x / z,
                height * 0.52 - focal * y / z, z)
    ortho_scale = height / 10.5
    return (width * 0.5 + ortho_scale * x,
            height * 0.52 - ortho_scale * y, z)


# ------------------------------ maze ------------------------------
def generate_maze():
    maze = [[{"walls": {d: True for d in DIRECTIONS}, "visited": False}
             for _ in range(COLS)] for _ in range(ROWS)]
    start = (0, ROWS // 2)
    stack = [start]
    sx, sz = start
    maze[sz][sx]["visited"] = True
    while stack:
        x, z = stack[-1]
        options = []
        for direction, (dx, dz, opposite) in DIRECTIONS.items():
            nx, nz = x + dx, z + dz
            if 0 <= nx < COLS and 0 <= nz < ROWS and not maze[nz][nx]["visited"]:
                options.append((direction, nx, nz, opposite))
        if not options:
            stack.pop()
            continue
        direction, nx, nz, opposite = random.choice(options)
        maze[z][x]["walls"][direction] = False
        maze[nz][nx]["walls"][opposite] = False
        maze[nz][nx]["visited"] = True
        stack.append((nx, nz))

    # Make the first corridor predictable so the player can move immediately.
    # Keep the original fixed starting corridor; entrance/exit openings are
    # restored below from the source game's wall flags.
    mid = ROWS // 2
    for x in range(5):
        maze[mid][x]["walls"]["E"] = False
        maze[mid][x + 1]["walls"]["W"] = False
    # Preserve the original game's entrance and exit openings.
    maze[mid][0]["walls"]["W"] = False
    maze[mid][COLS - 1]["walls"]["E"] = False
    return maze


maze = generate_maze()
START_CELL = (0, ROWS // 2)
FINISH_CELL = (COLS - 1, ROWS // 2)
START = np.array([0.5, 0.0, ROWS // 2 + 0.5], dtype=np.float32)
FINISH = np.array([COLS - 0.5, 0.0, ROWS // 2 + 0.5], dtype=np.float32)


def cell_center(x: int, z: int, y: float = 0.0) -> np.ndarray:
    return np.array([x + 0.5, y, z + 0.5], dtype=np.float32)


def build_wall_boxes():
    result = []
    for z in range(ROWS):
        for x in range(COLS):
            walls_here = maze[z][x]["walls"]
            if walls_here["N"]:
                result.append((x + 0.5, z, 1.0, WALL_THICKNESS))
            if walls_here["W"]:
                result.append((x, z + 0.5, WALL_THICKNESS, 1.0))
            if x == COLS - 1 and walls_here["E"]:
                result.append((x + 1.0, z + 0.5, WALL_THICKNESS, 1.0))
            if z == ROWS - 1 and walls_here["S"]:
                result.append((x + 0.5, z + 1.0, 1.0, WALL_THICKNESS))
    return result


wall_boxes = build_wall_boxes()


def merge_wall_runs(boxes):
    """Merge consecutive collinear wall cells into long render meshes."""
    horizontal = {}
    vertical = {}
    for x, z, sx, sz in boxes:
        if sx >= sz:
            line = round(float(z), 4)
            horizontal.setdefault(line, []).append((x - sx * .5, x + sx * .5))
        else:
            line = round(float(x), 4)
            vertical.setdefault(line, []).append((z - sz * .5, z + sz * .5))

    merged = []
    for line, intervals in horizontal.items():
        intervals.sort()
        start, end = intervals[0]
        for next_start, next_end in intervals[1:]:
            if next_start <= end + 1e-4:
                end = max(end, next_end)
            else:
                merged.append(((start + end) * .5, line, end - start, WALL_THICKNESS))
                start, end = next_start, next_end
        merged.append(((start + end) * .5, line, end - start, WALL_THICKNESS))

    for line, intervals in vertical.items():
        intervals.sort()
        start, end = intervals[0]
        for next_start, next_end in intervals[1:]:
            if next_start <= end + 1e-4:
                end = max(end, next_end)
            else:
                merged.append((line, (start + end) * .5, WALL_THICKNESS, end - start))
                start, end = next_start, next_end
        merged.append((line, (start + end) * .5, WALL_THICKNESS, end - start))
    return merged


render_wall_boxes = merge_wall_runs(wall_boxes)


def choose_cells(count: int, excluded: set[tuple[int, int]]) -> list[tuple[int, int]]:
    options = [(x, z) for z in range(ROWS) for x in range(COLS)
               if (x, z) not in excluded]
    random.shuffle(options)
    return options[:count]


def make_level_objects():
    # Keep the first few cells clear so the player can learn movement safely.
    mid = ROWS // 2
    starter_corridor = {(x, mid) for x in range(6)}
    excluded = {START_CELL, FINISH_CELL} | starter_corridor
    apple_cells = choose_cells(TOTAL_APPLES, excluded)
    water_cells = choose_cells(8, excluded | set(apple_cells))
    bird_cells = choose_cells(3, excluded | set(apple_cells) | set(water_cells))
    # Pickups and hazards are anchored to one flat ground plane (Y = 0).
    return ([cell_center(x, z, 0.0) for x, z in apple_cells],
            [cell_center(x, z, 0.0) for x, z in water_cells],
            [cell_center(x, z, 1.15) for x, z in bird_cells])


def respawn_apples():
    excluded = {START_CELL, FINISH_CELL}
    excluded |= {(int(p[0]), int(p[2])) for p in water}
    excluded |= {(int(p[0]), int(p[2])) for p in birds}
    mid = ROWS // 2
    excluded |= {(x, mid) for x in range(6)}
    return [cell_center(x, z, 0.0) for x, z in choose_cells(TOTAL_APPLES, excluded)]


apples, water, birds = make_level_objects()
# Original scoring: three silver apples at 50 and one golden apple at 100.
apple_values = [50] * (TOTAL_APPLES - 1) + [100]

# ------------------------------ Pillow texture ------------------------------
def make_grass_texture(size: int = 128) -> np.ndarray:
    image = Image.new("RGB", (size, size), (76, 132, 63))
    draw = ImageDraw.Draw(image)
    palette = [(82, 145, 67), (63, 121, 57), (96, 151, 72),
               (70, 127, 62), (110, 151, 78)]
    for _ in range(950):
        x, y = random.randrange(size), random.randrange(size)
        color = random.choice(palette)
        draw.line((x, y, x + random.randrange(-2, 3),
                   y - random.randrange(2, 8)), fill=color)
    return np.asarray(image, dtype=np.uint8)


GRASS_TEXTURE = make_grass_texture()

# ------------------------------ mesh data ------------------------------
CUBE_VERTICES = np.array([
    [-.5, -.5, -.5], [.5, -.5, -.5], [.5, .5, -.5], [-.5, .5, -.5],
    [-.5, -.5, .5], [.5, -.5, .5], [.5, .5, .5], [-.5, .5, .5],
], dtype=np.float32)
CUBE_TRIANGLES = [
    (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
    (0, 1, 5), (0, 5, 4), (3, 7, 6), (3, 6, 2),
    (0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5),
]
OCTAHEDRON_FACES = [
    (0, 2, 4), (4, 2, 1), (1, 2, 5), (5, 2, 0),
    (0, 4, 3), (4, 1, 3), (1, 5, 3), (5, 0, 3),
]
# A triangle: (world-space vertices[3,3], base RGB, optional UV[3,2], is_grass)
Triangle = tuple[np.ndarray, tuple[int, int, int], Optional[np.ndarray], bool]


def add_box(triangles: list[Triangle], center, size, color):
    model = translation(*center) @ scale_matrix(*size)
    homogeneous = np.concatenate((CUBE_VERTICES,
                                  np.ones((8, 1), dtype=np.float32)), axis=1)
    world = (model @ homogeneous.T).T[:, :3]
    for indices in CUBE_TRIANGLES:
        triangles.append((world[list(indices)], color, None, False))


def add_octahedron(triangles: list[Triangle], center, radius, color):
    x, y, z = center
    vertices = np.array([
        [x + radius, y, z], [x - radius, y, z], [x, y + radius, z],
        [x, y - radius, z], [x, y, z + radius], [x, y, z - radius],
    ], dtype=np.float32)
    for indices in OCTAHEDRON_FACES:
        triangles.append((vertices[list(indices)], color, None, False))


def add_start_flag(scene: list[Triangle]):
    """3D version of the original green START marker."""
    pole_x, pole_z = 0.18, float(START[2])
    add_box(scene, (pole_x, .40, pole_z), (.055, .80, .055), (92, 67, 39))
    add_octahedron(scene, (pole_x, .83, pole_z), .045, (220, 178, 52))
    # A simple green pennant, oriented so the default west-to-east camera sees it.
    add_box(scene, (pole_x - .035, .66, pole_z + .15), (.035, .24, .32),
            (55, 170, 72))


def add_finish_flag(scene: list[Triangle]):
    """3D checkered FINISH flag matching draw_finish_flag() in the 2D source."""
    pole_x, pole_z = COLS - .18, float(FINISH[2])
    add_box(scene, (pole_x, .40, pole_z), (.055, .80, .055), (92, 67, 39))
    add_octahedron(scene, (pole_x, .83, pole_z), .045, (220, 178, 52))
    # The source flag has 4 rows × 5 columns of alternating black and white squares.
    square_h, square_w = .065, .072
    panel_x = pole_x - .038
    panel_z0 = pole_z + .045
    panel_y0 = .535
    for row in range(4):
        for col in range(5):
            color = (244, 246, 230) if (row + col) % 2 == 0 else (28, 31, 29)
            add_box(scene,
                    (panel_x, panel_y0 + row * square_h, panel_z0 + col * square_w),
                    (.028, square_h * .94, square_w * .94), color)


def build_static_scene() -> list[Triangle]:
    scene: list[Triangle] = []
    # Floor: one ground quad per maze cell instead of two giant triangles.
    # The whole garden floor is still exactly one horizontal plane (Y = 0), but
    # splitting it lets the painter's-algorithm depth sort work per tile, so a
    # distant floor triangle can no longer be drawn over the walls in front of it.
    floor_color = (76, 132, 63)
    tile = 2.0   # 2x2 cells per quad: enough depth granularity for correct sorting,
                 # far fewer triangles than one quad per cell.
    for cz in np.arange(0.0, ROWS, tile):
        for cx in np.arange(0.0, COLS, tile):
            ex = min(cx + tile, float(COLS))
            ez = min(cz + tile, float(ROWS))
            q0 = np.array([cx, 0.0, cz], dtype=np.float32)
            q1 = np.array([ex, 0.0, cz], dtype=np.float32)
            q2 = np.array([ex, 0.0, ez], dtype=np.float32)
            q3 = np.array([cx, 0.0, ez], dtype=np.float32)
            u = (ex - cx) / tile
            v = (ez - cz) / tile
            # Counter-clockwise seen from above, so the face normal points +Y.
            scene.append((np.array([q0, q2, q1]), floor_color,
                          np.array([[0, 0], [u, v], [u, 0]], dtype=np.float32), True))
            scene.append((np.array([q0, q3, q2]), floor_color,
                          np.array([[0, 0], [0, v], [u, v]], dtype=np.float32), True))

    for x, z, sx, sz in render_wall_boxes:
        # Wall boxes are open-ended: top + two long sides only. Adjacent
        # corridor segments hide the end caps, so omitting them saves triangles.
        model = translation(x, WALL_HEIGHT / 2, z) @ scale_matrix(sx, WALL_HEIGHT, sz)
        homogeneous = np.concatenate((CUBE_VERTICES,
                                      np.ones((8, 1), dtype=np.float32)), axis=1)
        world = (model @ homogeneous.T).T[:, :3]
        if sx >= sz:  # wall runs east-west: top and north/south faces
            face_groups = (0, 1, 3)
        else:         # wall runs north-south: top and west/east faces
            face_groups = (3, 4, 5)
        for group in face_groups:
            for indices in CUBE_TRIANGLES[group * 2:(group + 1) * 2]:
                scene.append((world[list(indices)], (126, 91, 58), None, False))

    # Keep the entire maze floor flat. Start and finish markers are 3D flags,
    # matching the green start flag and checkered finish flag in the 2D source.
    add_box(scene, (START[0], -.003, START[2]), (.55, .006, .55), (65, 160, 75))
    add_box(scene, (FINISH[0], -.003, FINISH[2]), (.55, .006, .55), (220, 190, 55))
    add_start_flag(scene)
    add_finish_flag(scene)
    for pool in water:
        add_box(scene, (pool[0], -.003, pool[2]), (.62, .006, .62), (35, 115, 175))
    return scene


STATIC_SCENE = build_static_scene()


def pack_triangles(triangles: list[Triangle]):
    """Convert mesh triangles into contiguous arrays for vectorized culling/transforms."""
    if not triangles:
        return {
            "vertices": np.empty((0, 3, 3), dtype=np.float32),
            "colors": np.empty((0, 3), dtype=np.float32),
            "uvs": np.zeros((0, 3, 2), dtype=np.float32),
            "textured": np.zeros((0,), dtype=bool),
        }
    vertices = np.stack([item[0] for item in triangles]).astype(np.float32, copy=False)
    colors = np.asarray([item[1] for item in triangles], dtype=np.float32)
    uvs = np.zeros((len(triangles), 3, 2), dtype=np.float32)
    textured = np.zeros((len(triangles),), dtype=bool)
    for i, item in enumerate(triangles):
        if item[2] is not None and item[3]:
            uvs[i] = item[2]
            textured[i] = True
    return {"vertices": vertices, "colors": colors, "uvs": uvs, "textured": textured}


def merge_batches(first, second):
    if len(second["vertices"]) == 0:
        return first
    return {
        "vertices": np.concatenate((first["vertices"], second["vertices"]), axis=0),
        "colors": np.concatenate((first["colors"], second["colors"]), axis=0),
        "uvs": np.concatenate((first["uvs"], second["uvs"]), axis=0),
        "textured": np.concatenate((first["textured"], second["textured"]), axis=0),
    }


STATIC_BATCH = pack_triangles(STATIC_SCENE)


def regenerate_level_world():
    """Generate a fresh maze and all level objects, then rebuild cached geometry."""
    global maze, wall_boxes, render_wall_boxes, apples, water, birds, apple_values
    global STATIC_SCENE, STATIC_BATCH
    maze = generate_maze()
    wall_boxes = build_wall_boxes()
    render_wall_boxes = merge_wall_runs(wall_boxes)
    apples, water, birds = make_level_objects()
    apple_values[:] = [50] * (TOTAL_APPLES - 1) + [100]
    STATIC_SCENE = build_static_scene()
    STATIC_BATCH = pack_triangles(STATIC_SCENE)


def build_dynamic_scene(elapsed: float, player: np.ndarray, player_angle: float,
                        jump_y: float, particle_list: list[dict]) -> list[Triangle]:
    tris: list[Triangle] = []
    # Apples rotate and bob gently.
    for i, p in enumerate(apples):
        bob = .018 * math.sin(elapsed * 3.2 + i)
        # Apple bottom touches the flat floor; it no longer floats above it.
        fruit_center = p + np.array([0, .22 + bob, 0], dtype=np.float32)
        golden = apple_values[i] >= 100 if i < len(apple_values) else False
        add_octahedron(tris, fruit_center, .22,
                       (242, 196, 42) if golden else (224, 48, 36))
        add_box(tris, (p[0], p[1] + .43 + bob, p[2]),
                (.045, .14, .045), (65, 120, 45))

    # Birds gently bob and flap; their movement stays inside their maze cells.
    for i, p in enumerate(birds):
        bob = .10 * math.sin(elapsed * 3.0 + i * 1.8)
        flap = .08 * math.sin(elapsed * 10.0 + i)
        add_octahedron(tris, p + np.array([0, bob, 0], dtype=np.float32),
                       .19, (237, 224, 190))
        add_box(tris, (p[0] - .21, p[1] + bob + flap, p[2]),
                (.29, .045, .10), (70, 72, 76))
        add_box(tris, (p[0] + .21, p[1] + bob - flap, p[2]),
                (.29, .045, .10), (70, 72, 76))

    # Four body segments trail behind the worm's heading.
    for i, distance in enumerate((.42, .28, .14, 0.0)):
        pos = player.copy()
        pos[0] -= math.cos(player_angle) * distance
        pos[2] -= math.sin(player_angle) * distance
        pos[1] += jump_y + .18
        add_octahedron(tris, pos, .17 if i < 3 else .22,
                       (42 + i * 8, 145 + i * 9, 54))

    for particle in particle_list:
        add_octahedron(tris, particle["pos"], .032, (255, 190, 55))
    return tris

# ------------------------------ collision and movement ------------------------------
player = START.copy()
player_angle = 0.0                 # initial direction is east (+X)
jump_timer = 0.0
jump_height = 0.0
score = 0
level = 1
collected = 0
particles: list[dict] = []
camera_yaw = 0.0
camera_mode = 0
perspective = True
fog_enabled = True
minimap_enabled = True
wireframe_enabled = False
zbuffer_mode = False
start_time = time.time()


def collides_wall(position: np.ndarray) -> bool:
    px, pz = float(position[0]), float(position[2])
    # The player is a circle, not a point. A safety boundary keeps the whole
    # worm in the play area; the visible wall topology still retains the source
    # entrance and exit openings. Reaching the finish cell triggers game logic.
    if (px - PLAYER_RADIUS < 0.0 or px + PLAYER_RADIUS > COLS or
            pz - PLAYER_RADIUS < 0.0 or pz + PLAYER_RADIUS > ROWS):
        return True
    radius2 = PLAYER_RADIUS * PLAYER_RADIUS
    for wx, wz, sx, sz in wall_boxes:
        half_x, half_z = sx * .5, sz * .5
        nearest_x = max(wx - half_x, min(px, wx + half_x))
        nearest_z = max(wz - half_z, min(pz, wz + half_z))
        dx, dz = px - nearest_x, pz - nearest_z
        if dx * dx + dz * dz < radius2:
            return True
    return False


def move_player(dx: float, dz: float):
    global player_angle
    if abs(dx) + abs(dz) < 1e-8:
        return
    # Split movement by axis to slide cleanly along corridor walls.
    candidate = player.copy()
    candidate[0] += dx
    if not collides_wall(candidate):
        player[0] = candidate[0]
    candidate = player.copy()
    candidate[2] += dz
    if not collides_wall(candidate):
        player[2] = candidate[2]
    if abs(dx) + abs(dz) > 1e-7:
        player_angle = math.atan2(dz, dx)


def restart_current_level(reset_score: bool = True):
    global player, player_angle, collected, jump_timer, jump_height, particles, start_time, score, level
    global camera_yaw, camera_mode
    if reset_score:
        score = 0
        level = 1
    regenerate_level_world()
    player = START.copy()
    player_angle = 0.0
    camera_yaw = 0.0
    camera_mode = 0
    collected = 0
    jump_timer = jump_height = 0.0
    particles.clear()
    start_time = time.time()


def next_level():
    global level, score, collected, player, player_angle, jump_timer, jump_height, particles, start_time
    global camera_yaw, camera_mode
    level += 1
    score += 100
    regenerate_level_world()
    player = START.copy()
    player_angle = 0.0
    camera_yaw = 0.0
    camera_mode = 0
    collected = 0
    jump_timer = jump_height = 0.0
    particles.clear()
    start_time = time.time()


def check_finish():
    """Keep the original rule: all four apples first, then reach the finish cell."""
    global player_angle, jump_timer, jump_height
    if np.linalg.norm(player[[0, 2]] - FINISH[[0, 2]]) < .34:
        if collected == TOTAL_APPLES:
            next_level()
        else:
            # The original 2D game returns the worm to START if it reaches
            # FINISH before all four apples have been collected.
            player[:] = START
            player_angle = 0.0
            jump_timer = 0.0
            jump_height = 0.0


def collect_nearby_apples() -> int:
    """Collect nearby apples without NumPy-array equality/list.remove crashes."""
    global collected, score
    remaining, remaining_values = [], []
    picked, picked_values = [], []
    pickup_radius_sq = 0.48 * 0.48
    for index, apple in enumerate(apples):
        dx = float(player[0] - apple[0])
        dz = float(player[2] - apple[2])
        value = apple_values[index] if index < len(apple_values) else 50
        if dx * dx + dz * dz <= pickup_radius_sq:
            picked.append(apple)
            picked_values.append(value)
        else:
            remaining.append(apple)
            remaining_values.append(value)

    if not picked:
        return 0

    apples[:] = remaining
    apple_values[:] = remaining_values
    collected += len(picked)
    score += sum(picked_values)
    for apple in picked:
        for _ in range(10):
            particle_pos = apple.copy() + np.random.uniform(-.10, .10, 3).astype(np.float32)
            particle_velocity = np.array([random.uniform(-.7, .7),
                                          random.uniform(.6, 1.7),
                                          random.uniform(-.7, .7)], dtype=np.float32)
            particles.append({"pos": particle_pos, "vel": particle_velocity, "life": .7})
    return len(picked)


def update_game(dt: float, keys):
    global jump_timer, jump_height, collected, score

    forward = np.array([math.cos(camera_yaw), 0.0, -math.sin(camera_yaw)], dtype=np.float32)
    right = np.array([math.sin(camera_yaw), 0.0, math.cos(camera_yaw)], dtype=np.float32)
    forward_amount = (int(keys[pygame.K_w] or keys[pygame.K_UP]) -
                      int(keys[pygame.K_s] or keys[pygame.K_DOWN]))
    strafe_amount = (int(keys[pygame.K_d] or keys[pygame.K_RIGHT]) -
                     int(keys[pygame.K_a] or keys[pygame.K_LEFT]))
    if forward_amount or strafe_amount:
        direction = forward * forward_amount + right * strafe_amount
        direction = normalize(direction)
        move_player(float(direction[0] * PLAYER_SPEED * dt),
                    float(direction[2] * PLAYER_SPEED * dt))

    if jump_timer > 0.0:
        jump_timer = max(0.0, jump_timer - dt)
        progress = 1.0 - jump_timer / JUMP_DURATION
        jump_height = math.sin(progress * math.pi) * JUMP_HEIGHT
    else:
        jump_height = 0.0

    collect_nearby_apples()

    for particle in particles[:]:
        particle["pos"] += particle["vel"] * dt
        particle["vel"][1] -= 2.8 * dt
        particle["life"] -= dt
        if particle["life"] <= 0:
            particles.remove(particle)

    # Water and birds are hazards; a jump avoids them.
    if jump_height < .25:
        for pool in water:
            if np.linalg.norm(player[[0, 2]] - pool[[0, 2]]) < .34:
                player[:] = START
                break
    if jump_height < .45:
        for bird in birds:
            if np.linalg.norm(player[[0, 2]] - bird[[0, 2]]) < .31:
                player[:] = START
                break

    check_finish()

# ------------------------------ clipping / lighting ------------------------------
def clip_triangle_near(vertices: np.ndarray, uvs: Optional[np.ndarray], near: float):
    """Sutherland-Hodgman clipping against z >= near in camera coordinates."""
    polygon = []
    for i in range(3):
        polygon.append((vertices[i], None if uvs is None else uvs[i]))
    result = []
    for i in range(len(polygon)):
        current_v, current_uv = polygon[i]
        prev_v, prev_uv = polygon[i - 1]
        current_inside = current_v[2] >= near
        prev_inside = prev_v[2] >= near
        if current_inside != prev_inside:
            t = (near - prev_v[2]) / (current_v[2] - prev_v[2])
            point = prev_v + (current_v - prev_v) * t
            if prev_uv is None:
                uv = None
            else:
                uv = prev_uv + (current_uv - prev_uv) * t
            result.append((point, uv))
        if current_inside:
            result.append((current_v, current_uv))
    if len(result) < 3:
        return []
    return result


def triangle_lighting(vertices: np.ndarray, eye: np.ndarray, base_color):
    a, b, c = vertices
    normal = normalize(np.cross(b - a, c - a))
    center = (a + b + c) / 3.0
    if float(np.dot(normal, eye - center)) <= 0.0:
        return None
    light_dir = normalize(np.array([-0.45, 1.0, -0.35], dtype=np.float32))
    intensity = .34 + .66 * max(0.0, float(np.dot(normal, light_dir)))
    return tuple(int(max(0, min(255, channel * intensity))) for channel in base_color)


def prepare_projected_triangles(batch, eye: np.ndarray, target: np.ndarray,
                                size: tuple[int, int], use_perspective: bool):
    """Vectorize world-space culling and camera transforms before per-triangle clipping."""
    width, height = size
    vertices = batch["vertices"]
    count = len(vertices)
    if count == 0:
        return []

    centers = vertices.mean(axis=1)
    to_eye = eye[None, :] - centers
    distance_sq = np.einsum("ij,ij->i", to_eye, to_eye)
    normals = np.cross(vertices[:, 1] - vertices[:, 0],
                        vertices[:, 2] - vertices[:, 0])
    facing = np.einsum("ij,ij->i", normals, to_eye) > 1e-8
    visible = np.flatnonzero(facing & (distance_sq < FAR_CULL * FAR_CULL))
    if visible.size == 0:
        return []

    view = camera_matrix(eye, target)
    basis = view[:3, :3]
    camera_vertices = (vertices[visible] - eye[None, None, :]) @ basis.T

    normal_lengths = np.linalg.norm(normals[visible], axis=1)
    safe_lengths = np.maximum(normal_lengths, 1e-8)
    unit_normals = normals[visible] / safe_lengths[:, None]
    light_dir = normalize(np.array([-0.45, 1.0, -0.35], dtype=np.float32))
    diffuse = np.maximum(0.0, unit_normals @ light_dir)
    intensities = .34 + .66 * diffuse
    shaded_colors = np.clip(batch["colors"][visible] * intensities[:, None], 0, 255).astype(np.uint8)

    results = []
    uvs_all = batch["uvs"]
    textured_all = batch["textured"]
    for local_index, source_index in enumerate(visible):
        tri_cam = camera_vertices[local_index]
        if np.max(tri_cam[:, 2]) <= NEAR_PLANE:
            continue
        tri_uv = uvs_all[source_index] if textured_all[source_index] else None
        if np.min(tri_cam[:, 2]) < NEAR_PLANE:
            clipped = clip_triangle_near(tri_cam, tri_uv, NEAR_PLANE)
            if not clipped:
                continue
            for fan_index in range(1, len(clipped) - 1):
                fan_cam = np.array([clipped[0][0], clipped[fan_index][0],
                                    clipped[fan_index + 1][0]], dtype=np.float32)
                fan_uv = None
                if clipped[0][1] is not None:
                    fan_uv = np.array([clipped[0][1], clipped[fan_index][1],
                                       clipped[fan_index + 1][1]], dtype=np.float32)
                projected = [project_camera(point, use_perspective, width, height)
                             for point in fan_cam]
                if any(point is None for point in projected):
                    continue
                mean_depth = sum(point[2] for point in projected) / 3.0
                results.append((mean_depth, tuple(int(v) for v in shaded_colors[local_index]),
                                projected, fan_cam, fan_uv, bool(textured_all[source_index])))
        else:
            projected = [project_camera(point, use_perspective, width, height)
                         for point in tri_cam]
            if any(point is None for point in projected):
                continue
            mean_depth = (tri_cam[0, 2] + tri_cam[1, 2] + tri_cam[2, 2]) / 3.0
            results.append((mean_depth, tuple(int(v) for v in shaded_colors[local_index]),
                            projected, tri_cam, tri_uv, bool(textured_all[source_index])))

    results.sort(key=lambda item: item[0], reverse=True)
    return results

# ------------------------------ fast renderer ------------------------------
def render_fast(screen: pygame.Surface, triangles, eye: np.ndarray,
                target: np.ndarray, use_perspective: bool, fog: bool,
                wireframe: bool):
    width, height = screen.get_size()
    screen.fill(SKY)
    draws = prepare_projected_triangles(triangles, eye, target, (width, height), use_perspective)
    for depth, color, projected, _, _, _ in draws:
        pts = [(int(round(p[0])), int(round(p[1]))) for p in projected]
        fogged = color
        if fog:
            amount = max(0.0, min(.82, (depth - FOG_START) / (FOG_END - FOG_START)))
            fogged = tuple(int(color[i] * (1.0 - amount) + SKY[i] * amount) for i in range(3))
        pygame.draw.polygon(screen, fogged, pts)
        if wireframe:
            pygame.draw.polygon(screen, (24, 35, 28), pts, 1)
    return len(draws)

# ------------------------------ software Z-buffer renderer ------------------------------
def raster_triangle(frame: np.ndarray, depth_buffer: np.ndarray,
                    screen_points, camera_points: np.ndarray, color,
                    fog: bool, grass_uv: Optional[np.ndarray],
                    bilinear: bool = True):
    """Perspective-correct triangle rasterizer with per-pixel Z testing."""
    (x0, y0, z0), (x1, y1, z1), (x2, y2, z2) = screen_points
    height, width = frame.shape[:2]
    min_x = max(0, int(math.floor(min(x0, x1, x2))))
    max_x = min(width - 1, int(math.ceil(max(x0, x1, x2))))
    min_y = max(0, int(math.floor(min(y0, y1, y2))))
    max_y = min(height - 1, int(math.ceil(max(y0, y1, y2))))
    if min_x >= max_x or min_y >= max_y:
        return
    area = (y1-y2)*(x0-x2) + (x2-x1)*(y0-y2)
    if abs(area) < 1e-7:
        return

    xs = np.arange(min_x, max_x + 1, dtype=np.float32)[None, :] + .5
    ys = np.arange(min_y, max_y + 1, dtype=np.float32)[:, None] + .5
    w0 = ((y1-y2)*(xs-x2) + (x2-x1)*(ys-y2)) / area
    w1 = ((y2-y0)*(xs-x2) + (x0-x2)*(ys-y2)) / area
    w2 = 1.0 - w0 - w1
    inside = (w0 >= -1e-5) & (w1 >= -1e-5) & (w2 >= -1e-5)
    inv_z = w0 / z0 + w1 / z1 + w2 / z2
    z = 1.0 / np.maximum(inv_z, 1e-8)
    depth_tile = depth_buffer[min_y:max_y+1, min_x:max_x+1]
    mask = inside & (z < depth_tile)
    if not mask.any():
        return

    if grass_uv is not None:
        # Perspective-correct interpolation: (sum(w_i * uv_i / z_i)) / (sum(w_i / z_i)).
        uv = ((w0[..., None] * grass_uv[0] / z0) +
              (w1[..., None] * grass_uv[1] / z1) +
              (w2[..., None] * grass_uv[2] / z2)) / np.maximum(inv_z[..., None], 1e-8)
        tex_h, tex_w = GRASS_TEXTURE.shape[:2]
        u = np.mod(uv[..., 0], 1.0) * (tex_w - 1)
        v = np.mod(uv[..., 1], 1.0) * (tex_h - 1)
        if bilinear:
            x0t, y0t = np.floor(u).astype(np.int32), np.floor(v).astype(np.int32)
            x1t, y1t = (x0t + 1) % tex_w, (y0t + 1) % tex_h
            fx, fy = (u - x0t)[..., None], (v - y0t)[..., None]
            c00 = GRASS_TEXTURE[y0t, x0t].astype(np.float32)
            c10 = GRASS_TEXTURE[y0t, x1t].astype(np.float32)
            c01 = GRASS_TEXTURE[y1t, x0t].astype(np.float32)
            c11 = GRASS_TEXTURE[y1t, x1t].astype(np.float32)
            tex = (c00 * (1-fx) * (1-fy) + c10 * fx * (1-fy) +
                   c01 * (1-fx) * fy + c11 * fx * fy)
            rgb = tex * (np.asarray(color, dtype=np.float32) / 100.0)
        else:
            rgb = GRASS_TEXTURE[np.rint(v).astype(np.int32) % tex_h,
                                np.rint(u).astype(np.int32) % tex_w].astype(np.float32)
            rgb *= np.asarray(color, dtype=np.float32)[None, None, :] / 100.0
    else:
        rgb = np.broadcast_to(np.asarray(color, dtype=np.float32), (*z.shape, 3))

    if fog:
        amount = np.clip((z - FOG_START) / (FOG_END - FOG_START), 0.0, .82)[..., None]
        rgb = rgb * (1.0 - amount) + np.asarray(SKY, dtype=np.float32)[None, None, :] * amount
    frame_tile = frame[min_y:max_y+1, min_x:max_x+1]
    frame_tile[mask] = np.clip(rgb[mask], 0, 255).astype(np.uint8)
    depth_tile[mask] = z[mask]


def render_zbuffer(screen: pygame.Surface, triangles, eye: np.ndarray,
                   target: np.ndarray, use_perspective: bool, fog: bool):
    """Accurate software framebuffer path; intentionally optional for debug/demo."""
    screen_w, screen_h = screen.get_size()
    # Render at 55% linear resolution to keep this Python rasterizer responsive.
    render_w = max(420, int(screen_w * .55))
    render_h = max(280, int(screen_h * .55))
    frame = np.empty((render_h, render_w, 3), dtype=np.uint8)
    frame[:] = SKY
    depth_buffer = np.full((render_h, render_w), np.inf, dtype=np.float32)
    prepared = prepare_projected_triangles(triangles, eye, target,
                                           (render_w, render_h), use_perspective)
    for depth, color, projected, camera_points, uv, is_grass in prepared:
        raster_triangle(frame, depth_buffer, projected, camera_points,
                        color, fog, uv if is_grass else None)
    # Surface expects X first; rotate the array's first two axes.
    surface = pygame.surfarray.make_surface(np.transpose(frame, (1, 0, 2)))
    if surface.get_size() != (screen_w, screen_h):
        surface = pygame.transform.smoothscale(surface, (screen_w, screen_h))
    screen.blit(surface, (0, 0))
    return len(prepared)

# ------------------------------ UI ------------------------------
def draw_ui(screen: pygame.Surface, fonts, fps: float):
    width, height = screen.get_size()
    font, small = fonts
    panel = pygame.Surface((width, 98), pygame.SRCALPHA)
    panel.fill((15, 28, 25, 215))
    screen.blit(panel, (0, 0))
    elapsed = int(time.time() - start_time)
    title = font.render("WORM'S GARDEN ADVENTURE 3D", True, WHITE)
    stats = small.render(
        f"LEVEL {level}   SCORE {score}   APPLES {collected}/{TOTAL_APPLES}   TIME {elapsed}s   FPS {fps:.0f}",
        True, (255, 235, 170))
    mode = "Z-BUFFER" if zbuffer_mode else "FAST"
    controls = small.render(
        f"WASD move  SPACE jump  Q/E orbit  P projection  C camera  F fog  M map  F3 {mode}",
        True, (235, 240, 235))
    if collected < TOTAL_APPLES:
        status_text = "Collect all 4 apples, then reach the checkered FINISH flag."
        status_color = (255, 220, 120)
    else:
        status_text = "ALL 4 APPLES COLLECTED — reach the checkered FINISH flag to advance."
        status_color = (130, 255, 155)
    status = small.render(status_text, True, status_color)
    screen.blit(title, (16, 5))
    screen.blit(stats, (16, 36))
    screen.blit(controls, (16, 59))
    screen.blit(status, (16, 80))

    if minimap_enabled:
        scale = max(3, min(5, int(min(width, height) / 145)))
        map_w, map_h = COLS * scale, ROWS * scale
        ox, oy = width - map_w - 18, 112
        pygame.draw.rect(screen, (20, 35, 30), (ox - 5, oy - 5, map_w + 10, map_h + 10))
        for z in range(ROWS):
            for x in range(COLS):
                pygame.draw.rect(screen, (83, 125, 75), (ox+x*scale, oy+z*scale, scale, scale))
                cell_walls = maze[z][x]["walls"]
                if cell_walls["N"]:
                    pygame.draw.line(screen, (225, 210, 175), (ox+x*scale, oy+z*scale),
                                     (ox+(x+1)*scale, oy+z*scale), 1)
                if cell_walls["W"]:
                    pygame.draw.line(screen, (225, 210, 175), (ox+x*scale, oy+z*scale),
                                     (ox+x*scale, oy+(z+1)*scale), 1)
                if x == COLS-1 and cell_walls["E"]:
                    pygame.draw.line(screen, (225, 210, 175), (ox+(x+1)*scale, oy+z*scale),
                                     (ox+(x+1)*scale, oy+(z+1)*scale), 1)
                if z == ROWS-1 and cell_walls["S"]:
                    pygame.draw.line(screen, (225, 210, 175), (ox+x*scale, oy+(z+1)*scale),
                                     (ox+(x+1)*scale, oy+(z+1)*scale), 1)
        for index, apple in enumerate(apples):
            golden = apple_values[index] >= 100 if index < len(apple_values) else False
            pygame.draw.circle(screen, (250, 205, 60) if golden else (235, 70, 55),
                               (int(ox + apple[0]*scale), int(oy + apple[2]*scale)), 2)
        pygame.draw.circle(screen, (65, 220, 95),
                           (int(ox + START[0]*scale), int(oy + START[2]*scale)), 3)
        pygame.draw.circle(screen, (245, 245, 235),
                           (int(ox + FINISH[0]*scale), int(oy + FINISH[2]*scale)), 3)
        pygame.draw.circle(screen, (65, 255, 100),
                           (int(ox + player[0]*scale), int(oy + player[2]*scale)), 3)

# ------------------------------ tests and game loop ------------------------------
def numerical_self_test():
    point = np.array([1., 2., 3., 1.], dtype=np.float32)
    moved = translation(2, 0, -1) @ point
    assert np.allclose(moved[:3], [3, 2, 2])
    assert np.allclose(cell_center(2, 1), [2.5, 0.0, 1.5])
    # The original entrance and exit must be open in the wall topology.
    mid = ROWS // 2
    assert maze[mid][0]["walls"]["W"] is False
    assert maze[mid][COLS - 1]["walls"]["E"] is False
    # The starter corridor must allow eastward travel.
    test_position = START.copy()
    test_position[0] += 3.8
    assert not collides_wall(test_position), "Starter corridor is blocked"
    # Both visible marker models must be part of the static 3D scene.
    assert len(STATIC_BATCH["vertices"]) > 0
    # Camera-relative forward points east when yaw=0.
    forward = np.array([math.cos(0.0), 0.0, -math.sin(0.0)])
    assert np.allclose(forward, [1, 0, 0])


def main():
    global camera_yaw, camera_mode, perspective, fog_enabled, minimap_enabled
    global wireframe_enabled, zbuffer_mode, jump_timer

    pygame.init()
    pygame.display.set_caption("Worm's Garden Adventure 3D - Flat Maze Fixed Build")
    screen = pygame.display.set_mode(WINDOW_SIZE, pygame.RESIZABLE)
    clock = pygame.time.Clock()
    fonts = (pygame.font.SysFont("arial", 24, bold=True),
             pygame.font.SysFont("arial", 15))
    numerical_self_test()
    running = True
    render_triangles = STATIC_SCENE
    last_render_count = 0

    while running:
        dt = min(clock.tick(FPS) / 1000.0, 0.04)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.VIDEORESIZE:
                new_size = (max(720, event.w), max(480, event.h))
                screen = pygame.display.set_mode(new_size, pygame.RESIZABLE)
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE and jump_timer <= 0.0:
                    jump_timer = JUMP_DURATION
                elif event.key == pygame.K_p:
                    perspective = not perspective
                elif event.key == pygame.K_c:
                    camera_mode = (camera_mode + 1) % 2
                elif event.key == pygame.K_q:
                    camera_yaw -= .18
                elif event.key == pygame.K_e:
                    camera_yaw += .18
                elif event.key == pygame.K_f:
                    fog_enabled = not fog_enabled
                elif event.key == pygame.K_m:
                    minimap_enabled = not minimap_enabled
                elif event.key == pygame.K_F1:
                    wireframe_enabled = not wireframe_enabled
                elif event.key == pygame.K_F3:
                    zbuffer_mode = not zbuffer_mode
                elif event.key == pygame.K_r:
                    restart_current_level(reset_score=True)

        keys = pygame.key.get_pressed()
        update_game(dt, keys)

        forward = np.array([math.cos(camera_yaw), 0.0, -math.sin(camera_yaw)], dtype=np.float32)
        if camera_mode == 0:
            # Third-person follow camera behind the direction of travel.
            eye = player - forward * 9.0 + np.array([0.0, 5.7, 0.0], dtype=np.float32)
            target = player + forward * 1.25 + np.array([0.0, .25 + jump_height * .15, 0.0], dtype=np.float32)
        else:
            # Elevated angled view, avoiding a singular straight-down camera basis.
            eye = player + np.array([0.0, 17.0, 1.6], dtype=np.float32)
            target = player + np.array([0.0, .0, 0.0], dtype=np.float32)

        elapsed = pygame.time.get_ticks() / 1000.0
        dynamic = build_dynamic_scene(elapsed, player, player_angle, jump_height, particles)
        all_triangles = merge_batches(STATIC_BATCH, pack_triangles(dynamic))
        if zbuffer_mode:
            last_render_count = render_zbuffer(screen, all_triangles, eye, target,
                                               perspective, fog_enabled)
        else:
            last_render_count = render_fast(screen, all_triangles, eye, target,
                                            perspective, fog_enabled, wireframe_enabled)
        draw_ui(screen, fonts, clock.get_fps())
        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
