import math
import sys
import time
from pathlib import Path

import numpy as np
import pygame

TAU = np.pi * 2
GOLDEN = np.pi * (3.0 - np.sqrt(5.0))
LOOP = 24.0

# Animation timeline (seconds)
T_WATER = (0.0, 1.1)
T_PIER = (0.4, 1.65)
T_AFRAME = (1.35, 2.65)
T_HUB = 2.60
T_WHEEL = (2.70, 4.35)
T_GONDOLAS = (4.05, 5.15)
T_LIGHTS = (5.05, 6.20)
T_SPIN = 5.45
FLASH = 0.48

# Waterfront & Ferris Wheel dimensions
WATER_Y = -0.82
PIER_Y = -0.66
HUB_Y = 0.42
WHEEL_R = 0.88
INNER_R = 0.56
WHEEL_HZ = 0.14
N_SPOKES = 16

C = lambda ch: ord(ch) - 32
SLOPE = np.array([C(c) for c in "-/|\\-"], dtype=np.int32)

# Night waterfront & carnival neon palette
WHITE = np.array([1.00, 0.99, 0.98], np.float32)
STAR_COL = np.array([0.92, 0.95, 1.00], np.float32)
SEA_DARK = np.array([0.05, 0.11, 0.24], np.float32)
SEA_MID = np.array([0.10, 0.21, 0.40], np.float32)
PIER_WOOD = np.array([0.42, 0.26, 0.18], np.float32)
STEEL_COL = np.array([0.52, 0.62, 0.78], np.float32)
STEEL_BRIGHT = np.array([0.78, 0.88, 1.00], np.float32)
GOLD = np.array([1.00, 0.84, 0.34], np.float32)
WARM_LAMP = np.array([1.00, 0.78, 0.36], np.float32)
NEON_PINK = np.array([1.00, 0.26, 0.64], np.float32)
NEON_CYAN = np.array([0.20, 0.94, 1.00], np.float32)
NEON_VIOLET = np.array([0.74, 0.40, 1.00], np.float32)
NEON_CORAL = np.array([1.00, 0.36, 0.28], np.float32)
NEON_MINT = np.array([0.26, 0.98, 0.68], np.float32)

CABIN_ROOFS = np.array([NEON_CORAL, NEON_CYAN, NEON_PINK, GOLD, NEON_VIOLET, NEON_MINT], np.float32)
FW_PALETTES = [
    (NEON_PINK, GOLD),
    (NEON_CYAN, NEON_VIOLET),
    (GOLD, NEON_CORAL),
    (NEON_MINT, WHITE),
    (NEON_CORAL, NEON_PINK),
]


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def span(t, between):
    return float(smooth((t - between[0]) / max(between[1] - between[0], 1e-6)))


def unit(v):
    v = np.asarray(v, np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def fib_sphere(n):
    i = np.arange(n, dtype=np.float32) + 0.5
    y = 1.0 - 2.0 * i / n
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    return np.stack([r * np.cos(GOLDEN * i), y, r * np.sin(GOLDEN * i)], 1).astype(np.float32)


def slope_char(dx, dy):
    ang = np.degrees(np.arctan2(dy, dx)) % 180.0
    return SLOPE[np.digitize(ang, [25, 72, 108, 155])]


def neon_rainbow(phase):
    p = np.asarray(phase, np.float32)
    r = 0.58 + 0.42 * np.sin(p)
    g = 0.52 + 0.46 * np.sin(p + 2.094)
    b = 0.62 + 0.38 * np.sin(p + 4.188)
    return np.stack([r, g, b], axis=-1).astype(np.float32)


# ===================== STATIC PIER, A-FRAME & LOCAL GONDOLA GEOMETRY =====================
def build_pier():
    # Solid wooden waterfront pier deck with planking + pilings dipping into the bay + 4 vintage pier lamps
    px, pz = np.meshgrid(
        np.linspace(-1.26, 1.26, 86, dtype=np.float32),
        np.linspace(-0.42, 0.44, 30, dtype=np.float32),
        indexing="ij",
    )
    px, pz = px.ravel(), pz.ravel()
    plank = 0.82 + 0.18 * (((px + 1.26) / 0.075) % 1.0 > 0.16)
    edge_trim = (np.abs(px) > 1.20) | (pz > 0.39) | (pz < -0.37)

    deck_p = np.stack([px, np.full_like(px, PIER_Y), pz], 1)
    deck_col = np.where(edge_trim[:, None], PIER_WOOD * 1.25, PIER_WOOD * plank[:, None])
    deck_ch = np.where(edge_trim, C("="), C("-"))
    deck_app = T_PIER[0] + (T_PIER[1] - T_PIER[0]) * (np.abs(px) / 1.26)

    # Front pier apron beam (gives solid thickness above the water)
    ax, ay = np.meshgrid(
        np.linspace(-1.26, 1.26, 86, dtype=np.float32),
        np.linspace(PIER_Y - 0.055, PIER_Y, 4, dtype=np.float32),
        indexing="ij",
    )
    apron_p = np.stack([ax.ravel(), ay.ravel(), np.full(ax.size, 0.44, np.float32)], 1)
    apron_col = np.tile(PIER_WOOD * 0.78, (len(apron_p), 1))
    apron_ch = np.full(len(apron_p), C("#"), np.int32)
    apron_app = T_PIER[0] + (T_PIER[1] - T_PIER[0]) * (np.abs(ax.ravel()) / 1.26)

    # Timber support pilings reaching down into the dark bay water
    piling_segs = []
    for x_p in (-1.14, -0.74, -0.34, 0.34, 0.74, 1.14):
        for z_p in (-0.36, 0.38):
            piling_segs.append(([x_p, WATER_Y - 0.04, z_p], [x_p, PIER_Y, z_p]))

    # 4 vintage waterfront lamp posts flanking the pier
    lamp_positions = [(-1.12, 0.34), (-0.78, 0.34), (0.78, 0.34), (1.12, 0.34)]
    lamp_segs = []
    lamp_bulbs = []
    for lx, lz in lamp_positions:
        lamp_segs.append(([lx, PIER_Y, lz], [lx, PIER_Y + 0.24, lz]))
        lamp_bulbs.append(np.array([lx, PIER_Y + 0.26, lz], np.float32))

    # Pier safety railing along back & front edges
    rail_segs = [
        ([-1.24, PIER_Y + 0.10, -0.40], [1.24, PIER_Y + 0.10, -0.40]),
        ([-1.24, PIER_Y + 0.09, 0.42], [-0.62, PIER_Y + 0.09, 0.42]),
        ([0.62, PIER_Y + 0.09, 0.42], [1.24, PIER_Y + 0.09, 0.42]),
    ]

    return (
        np.concatenate([deck_p, apron_p]).astype(np.float32),
        np.concatenate([deck_col, apron_col]).astype(np.float32),
        np.concatenate([deck_ch, apron_ch]).astype(np.int32),
        np.concatenate([deck_app, apron_app]).astype(np.float32),
        np.array(piling_segs, np.float32),
        np.array(lamp_segs, np.float32),
        np.array(rail_segs, np.float32),
        np.array(lamp_bulbs, np.float32),
    )


def build_aframe():
    # 4 main angled steel A-frame support legs + horizontal tie crossbars + central axle
    segs = []
    for sgn_z in (-1.0, 1.0):
        hz = sgn_z * (WHEEL_HZ + 0.055)
        fz = sgn_z * (WHEEL_HZ + 0.135)
        hub_pt = [0.0, HUB_Y, hz]
        l_foot = [-0.52, PIER_Y, fz]
        r_foot = [0.52, PIER_Y, fz]
        segs.append((l_foot, hub_pt))
        segs.append((r_foot, hub_pt))
        # Structural cross-braces at 38% and 68% height
        for u in (0.36, 0.68):
            lx = l_foot[0] * (1.0 - u)
            rx = r_foot[0] * (1.0 - u)
            y_b = PIER_Y + (HUB_Y - PIER_Y) * u
            z_b = fz + (hz - fz) * u
            segs.append(([lx, y_b, z_b], [rx, y_b, z_b]))

    # Side tie struts connecting front & back A-frame footings + main hub axle
    for sgn_x in (-1.0, 1.0):
        segs.append(([sgn_x * 0.52, PIER_Y, -(WHEEL_HZ + 0.135)], [sgn_x * 0.52, PIER_Y, WHEEL_HZ + 0.135]))
    segs.append(([0.0, HUB_Y, -(WHEEL_HZ + 0.08)], [0.0, HUB_Y, WHEEL_HZ + 0.08]))
    return np.array(segs, np.float32)


def build_gondola_template():
    # Crisp 3D hanging cabin: hanger strut + colored roof canopy + glowing warm cabin interior + base
    pts, is_win, is_roof, is_strut = [], [], [], []

    # Short vertical hanger rod from crossbar (y=0) down to roof (y=-0.045)
    hy = np.linspace(0.0, -0.048, 5, dtype=np.float32)
    pts.append(np.stack([np.zeros_like(hy), hy, np.zeros_like(hy)], 1))
    is_win.append(np.zeros(5, dtype=bool))
    is_roof.append(np.zeros(5, dtype=bool))
    is_strut.append(np.ones(5, dtype=bool))

    # Cabin box: x in [-0.055, 0.055], y in [-0.145, -0.048], z in [-0.068, 0.068]
    u, v = np.meshgrid(np.linspace(-1.0, 1.0, 7, dtype=np.float32), np.linspace(-1.0, 1.0, 7, dtype=np.float32))
    uf, vf = u.ravel(), v.ravel()
    hx, hy_h, hz = 0.056, 0.048, 0.068
    yc = -0.096

    for axis in range(3):
        others = [i for i in range(3) if i != axis]
        for sgn in (-1.0, 1.0):
            p = np.zeros((len(uf), 3), np.float32)
            p[:, axis] = sgn
            p[:, others[0]] = uf
            p[:, others[1]] = vf
            p[:, 0] *= hx
            p[:, 1] = p[:, 1] * hy_h + yc
            p[:, 2] *= hz

            roof_m = (axis == 1 and sgn > 0) | (p[:, 1] > yc + hy_h * 0.55)
            # Warm illuminated glass windows around the middle band of the cabin
            win_m = (axis != 1) & (np.abs(p[:, 1] - (yc + 0.004)) < hy_h * 0.45) & (
                np.abs(p[:, 0]) < hx * 0.86 if axis == 2 else np.abs(p[:, 2]) < hz * 0.86
            )
            pts.append(p)
            is_roof.append(np.broadcast_to(roof_m, (len(uf),)).copy())
            is_win.append(np.broadcast_to(win_m, (len(uf),)).copy())
            is_strut.append(np.zeros(len(uf), dtype=bool))

    return (
        np.concatenate(pts).astype(np.float32),
        np.concatenate(is_win),
        np.concatenate(is_roof),
        np.concatenate(is_strut),
    )


def build_hub_template():
    # Glowing central decorative Ferris wheel medallion drum
    a, r = np.meshgrid(
        np.linspace(0.0, TAU, 36, endpoint=False, dtype=np.float32),
        np.linspace(0.0, 0.115, 7, dtype=np.float32),
        indexing="ij",
    )
    pts, is_ring = [], []
    for sgn_z in (-1.0, 1.0):
        z_f = sgn_z * (WHEEL_HZ + 0.025)
        p = np.stack([r.ravel() * np.cos(a.ravel()), HUB_Y + r.ravel() * np.sin(a.ravel()), np.full(r.size, z_f, np.float32)], 1)
        pts.append(p)
        is_ring.append(r.ravel() > 0.082)
    return np.concatenate(pts).astype(np.float32), np.concatenate(is_ring)


PIER_P, PIER_COL, PIER_CH, PIER_APP, PILING_SEGS, LAMP_SEGS, RAIL_SEGS, LAMP_BULBS = build_pier()
AFRAME_SEGS = build_aframe()
GOND_P, GOND_WIN, GOND_ROOF, GOND_STRUT = build_gondola_template()
HUB_P, HUB_RING = build_hub_template()

# Distant waterfront harbor skyline lights along the horizon
_RNG = np.random.default_rng(88)
N_HARBOR = 68
HARBOR_X = _RNG.uniform(-6.5, 6.5, N_HARBOR).astype(np.float32)
HARBOR_Z = np.full(N_HARBOR, -6.2, np.float32)
HARBOR_Y = (WATER_Y + 0.03 + 0.16 * (_RNG.random(N_HARBOR) ** 2.2)).astype(np.float32)
HARBOR_P = np.stack([HARBOR_X, HARBOR_Y, HARBOR_Z], 1)
HARBOR_PH = _RNG.random(N_HARBOR).astype(np.float32)
HARBOR_COL = np.array([WARM_LAMP, GOLD, WHITE, NEON_CYAN, NEON_PINK], np.float32)[_RNG.integers(0, 5, N_HARBOR)]

# Stars in upper night sky
SKY_DIRS = unit(
    np.stack(
        [
            _RNG.uniform(-1.40, 1.40, 190),
            _RNG.uniform(0.05, 0.95, 190),
            _RNG.uniform(-1.0, -0.35, 190),
        ],
        1,
    )
)
SKY_PH = _RNG.random((190, 2)).astype(np.float32)


# Fireworks bursting cleanly behind the upper flanks of the Ferris wheel
FIREWORK_SPECS = [
    (10.0, -1.18, 1.38, -1.85, 0, 0),
    (11.3,  1.24, 1.48, -2.05, 1, 1),
    (12.9, -0.96, 1.62, -2.20, 2, 2),
    (14.5,  1.08, 1.34, -1.80, 0, 3),
    (16.1, -1.26, 1.46, -2.10, 3, 4),
    (17.7,  1.20, 1.60, -2.15, 1, 0),
    (19.3, -0.82, 1.56, -2.00, 2, 1),
]


def make_firework(tb, bx, by, bz, kind, pal_idx, seed):
    rng = np.random.default_rng(300 + seed * 29)
    n = 76 if kind != 2 else 54
    way = fib_sphere(n)[rng.permutation(n)]
    if kind == 2:  # crisp expanding ring
        ang = np.linspace(0.0, TAU, n, endpoint=False, dtype=np.float32)
        way = np.stack([np.cos(ang), np.sin(ang), rng.normal(0.0, 0.08, n)], 1).astype(np.float32)
        way = unit(way)
    spd = (1.15 * (0.55 + 0.55 * rng.random(n))) if kind != 2 else np.full(n, 1.05, np.float32)
    vel = (way * spd[:, None]).astype(np.float32)
    c1, c2 = FW_PALETTES[pal_idx % len(FW_PALETTES)]
    life = (1.55 + 0.45 * rng.random(n)).astype(np.float32)
    ph = (rng.random(n) * TAU).astype(np.float32)
    return (tb, np.array([bx, by, bz], np.float32), vel, c1, c2, kind, life, ph, seed)


FIREWORKS = [make_firework(tb, x, y, z, k, p, i) for i, (tb, x, y, z, k, p) in enumerate(FIREWORK_SPECS)]

FOCAL = 2.68
MIDDLE = 0.50

# Heroic low-angle upward shot -> graceful 3/4 waterfront orbit -> opposite 3/4 fireworks -> loop
CAM_SHOTS = [
    (0.0,  4.45, -4.5, -10.0, 0.24),  # Heroic low-angle looking up from near the water
    (5.6,  4.45, -4.5, -10.0, 0.24),  # Hold dramatic upward angle through full assembly & ignition
    (11.4, 5.05,  7.5,  29.0, 0.08),  # Sweep into elevated right 3/4 orbit (twin rims + reflections!)
    (17.6, 5.10,  6.0, -26.0, 0.10),  # Sweep across to left 3/4 vista as fireworks burst behind wheel
    (24.0, 4.45, -4.5, -10.0, 0.24),  # Return seamlessly to heroic low angle
]


def auto_camera(t):
    for i in range(len(CAM_SHOTS) - 1):
        t0, d0, p0, y0, ty0 = CAM_SHOTS[i]
        t1, d1, p1, y1, ty1 = CAM_SHOTS[i + 1]
        if t0 <= t <= t1:
            u = float(smooth((t - t0) / max(t1 - t0, 1e-6)))
            return (
                d0 + (d1 - d0) * u,
                math.radians(p0 + (p1 - p0) * u),
                math.radians(y0 + (y1 - y0) * u),
                ty0 + (ty1 - ty0) * u,
            )
    _, d, p, y, ty = CAM_SHOTS[-1]
    return d, math.radians(p), math.radians(y), ty


def camera_basis(dist, pitch, cam_yaw, target_y):
    target = np.array([0.0, target_y, 0.0], np.float32)
    r_xz = dist * math.cos(pitch)
    eye = np.array([r_xz * math.sin(cam_yaw), target_y + dist * math.sin(pitch), r_xz * math.cos(cam_yaw)], np.float32)
    fwd = unit(target - eye)
    right = unit(np.cross(fwd, np.array([0.0, 1.0, 0.0], np.float32)))
    up = np.cross(right, fwd)
    return eye, right, up, fwd


_GRID_UV = {}


def get_screen_uv(rows, cols, aspect):
    key = (rows, cols, round(aspect, 4))
    if key not in _GRID_UV:
        u = (((np.arange(cols, dtype=np.float32) + 0.5) / cols) - 0.5) * (2.0 * aspect / FOCAL)
        v = (MIDDLE - ((np.arange(rows, dtype=np.float32) + 0.5) / rows)) * (2.0 / FOCAL)
        _GRID_UV[key] = np.meshgrid(u, v)
    return _GRID_UV[key]


def draw_flare(char, col, glow_m, steady, cy, cx, reach, rgb, strength=1.0):
    rows, cols = char.shape
    for dist in range(1, reach + 1):
        fade = (1.0 - dist / (reach + 1)) * strength
        arms = [(0, 1, "-"), (0, -1, "-"), (1, 0, "|"), (-1, 0, "|")]
        if dist <= max(1, reach // 2):
            arms += [(1, 1, "\\"), (-1, -1, "\\"), (1, -1, "/"), (-1, 1, "/")]
        for dy, dx, ch in arms:
            yy, xx = cy + dy * dist, cx + dx * dist * (2 if dy == 0 else 1)
            k = fade * (0.72 if dx and dy else 1.0)
            if 0 <= yy < rows and 0 <= xx < cols and col[yy, xx].max() < k * 1.1:
                char[yy, xx] = C(ch)
                col[yy, xx] = np.clip(rgb * k, 0.0, 1.42)
                glow_m[yy, xx] = True
                steady[yy, xx] = False
    if 0 <= cy < rows and 0 <= cx < cols:
        char[cy, cx] = C("*")
        col[cy, cx] = np.clip(WHITE * (1.35 * strength), 0.0, 1.42)
        glow_m[cy, cx] = True
        steady[cy, cx] = False


def raster_segments(segs, colors, glow_flags, proj_fn, char, col, dep, glow_m, body, cols, rows, cw, ch, steps=26):
    # Vectorized 3D line-segment rasterizer: 100% continuous steel trusses with exact directional strokes
    if len(segs) == 0:
        return
    p0 = segs[:, 0, :]
    p1 = segs[:, 1, :]
    sx0, sy0, z0 = proj_fn(p0)
    sx1, sy1, z1 = proj_fn(p1)

    # Exact screen-pixel slope glyph per segment
    seg_glyph = slope_char((sx1 - sx0) * cw, -(sy1 - sy0) * ch)

    u = np.linspace(0.0, 1.0, steps, dtype=np.float32)[None, :, None]
    pts = (1.0 - u) * p0[:, None, :] + u * p1[:, None, :]
    sx, sy, sz = proj_fn(pts.reshape(-1, 3))

    g_rep = np.repeat(seg_glyph, steps)
    c_rep = np.repeat(colors, steps, axis=0)
    gl_rep = np.repeat(glow_flags, steps)

    ix, iy = np.round(sx).astype(int), np.round(sy).astype(int)
    ok = (ix >= 0) & (ix < cols) & (iy >= 0) & (iy < rows) & (sz > 0.25)
    if not ok.any():
        return

    ix, iy, sz = ix[ok], iy[ok], sz[ok]
    g_rep, c_rep, gl_rep = g_rep[ok], c_rep[ok], gl_rep[ok]

    # Depth-sort far-to-near so nearer beams cleanly occlude rear beams
    ord_z = np.argsort(-sz)
    ix, iy, sz = ix[ord_z], iy[ord_z], sz[ord_z]
    g_rep, c_rep, gl_rep = g_rep[ord_z], c_rep[ord_z], gl_rep[ord_z]

    closer = sz < dep[iy, ix]
    if not closer.any():
        return
    ix, iy, sz = ix[closer], iy[closer], sz[closer]
    g_rep, c_rep, gl_rep = g_rep[closer], c_rep[closer], gl_rep[closer]

    dep[iy, ix] = sz
    char[iy, ix] = g_rep
    col[iy, ix] = np.clip(c_rep, 0.0, 1.40)
    glow_m[iy, ix] = gl_rep
    body[iy, ix] = True


def stamp_points(pts, glyphs, colors, glow_flags, steady_flag, proj_fn, char, col, dep, glow_m, steady, body, cols, rows, mark_body=True, z_bias=0.0):
    if len(pts) == 0:
        return
    sx, sy, sz = proj_fn(pts)
    ix, iy = np.round(sx).astype(int), np.round(sy).astype(int)
    ok = (ix >= 0) & (ix < cols) & (iy >= 0) & (iy < rows) & (sz > 0.25)
    if not ok.any():
        return
    ix, iy, sz = ix[ok], iy[ok], sz[ok]
    g_v = glyphs[ok] if np.ndim(glyphs) > 0 else np.full(len(ix), glyphs, np.int32)
    c_v = colors[ok] if np.ndim(colors) == 2 else np.tile(colors, (len(ix), 1))
    gl_v = glow_flags[ok] if np.ndim(glow_flags) > 0 else np.full(len(ix), glow_flags, dtype=bool)

    ord_z = np.argsort(-sz)
    ix, iy, sz = ix[ord_z], iy[ord_z], sz[ord_z]
    g_v, c_v, gl_v = g_v[ord_z], c_v[ord_z], gl_v[ord_z]

    closer = (sz - z_bias) < dep[iy, ix]
    if not closer.any():
        return
    ix, iy, sz = ix[closer], iy[closer], sz[closer]
    g_v, c_v, gl_v = g_v[closer], c_v[closer], gl_v[closer]

    if mark_body:
        dep[iy, ix] = sz
        body[iy, ix] = True
    char[iy, ix] = g_v
    col[iy, ix] = np.clip(c_v, 0.0, 1.42)
    glow_m[iy, ix] = gl_v
    if not steady_flag:
        steady[iy, ix] = False


def frame(t, auto_cam, extra_yaw, extra_pitch, extra_dist, extra_fireworks, cols, rows, cw, ch):
    aspect = (cols * cw) / (rows * ch)

    if auto_cam:
        dist, pitch, cam_yaw, target_y = auto_camera(t)
    else:
        dist, pitch, cam_yaw, target_y = 4.95, math.radians(5.0), math.radians(-16.0), 0.14

    dist = float(np.clip(dist + extra_dist, 2.8, 7.2))
    pitch = float(np.clip(pitch + extra_pitch, math.radians(-10.0), math.radians(32.0)))
    cam_yaw += extra_yaw

    eye, right, up, fwd = camera_basis(dist, pitch, cam_yaw, target_y)

    def proj(pts):
        rel = pts - eye
        x = rel @ right
        y = rel @ up
        z = rel @ fwd
        zz = np.maximum(z, 0.2)
        return (0.5 + x / zz * FOCAL * 0.5 / aspect) * cols, (MIDDLE - y / zz * FOCAL * 0.5) * rows, z

    char = np.zeros((rows, cols), np.int32)
    col = np.zeros((rows, cols, 3), np.float32)
    dep = np.full((rows, cols), 99.0, np.float32)
    glow_m = np.zeros((rows, cols), dtype=bool)
    steady = np.ones((rows, cols), dtype=bool)
    body = np.zeros((rows, cols), dtype=bool)
    water_mask = np.zeros((rows, cols), dtype=bool)

    # Collect glowing 3D points above WATER_Y so they cast live rippling reflections in the bay!
    refl_pts, refl_cols, refl_k = [], [], []

    def add_reflection(p, c, k):
        if len(p) == 0:
            return
        above = p[:, 1] > WATER_Y + 0.03
        if not above.any():
            return
        refl_pts.append(p[above].astype(np.float32))
        c_arr = c[above] if np.ndim(c) == 2 else np.tile(np.asarray(c, np.float32), (int(above.sum()), 1))
        k_arr = k[above] if np.ndim(k) > 0 else np.full(int(above.sum()), float(k), np.float32)
        refl_cols.append(c_arr.astype(np.float32))
        refl_k.append(k_arr.astype(np.float32))

    # ===================== 1. NIGHT BAY WATER PLANE & HORIZON =====================
    water_q = span(t, T_WATER)
    if water_q > 0.02:
        U_s, V_s = get_screen_uv(rows, cols, aspect)
        D_ray = unit(U_s[..., None] * right + V_s[..., None] * up + fwd)
        D_fwd = (D_ray * fwd).sum(axis=-1)
        Dy = D_ray[..., 1]
        in_sea = Dy < -0.005
        if in_sea.any():
            wy_i, wx_i = np.nonzero(in_sea)
            Dw = D_ray[wy_i, wx_i]
            t_w = (WATER_Y - eye[1]) / Dw[:, 1]
            ok_w = (t_w > 0.2) & (t_w < 22.0)
            if ok_w.any():
                wy_i, wx_i, Dw, t_w = wy_i[ok_w], wx_i[ok_w], Dw[ok_w], t_w[ok_w]
                wx = eye[0] + t_w * Dw[:, 0]
                wz = eye[2] + t_w * Dw[:, 2]
                z_w = t_w * D_fwd[wy_i, wx_i]

                wave = 0.5 + 0.5 * np.sin(wx * 3.8 + wz * 4.2 - t * 2.4) * np.cos(wx * 1.9 - wz * 5.6 + t * 1.5)
                dist_f = np.exp(-t_w / 10.5)
                w_lum = (0.35 + 0.45 * wave) * (0.30 + 0.70 * dist_f) * water_q
                w_col = (SEA_DARK * (1.0 - wave)[:, None] + SEA_MID * wave[:, None]) * (0.65 + 0.55 * dist_f)[:, None] * water_q

                water_mask[wy_i, wx_i] = True
                dep[wy_i, wx_i] = z_w
                char[wy_i, wx_i] = np.where(wave > 0.74, C("~"), np.where(wave > 0.40, C("-"), C(".")))
                col[wy_i, wx_i] = np.clip(w_col * (0.85 + 0.45 * w_lum)[:, None], 0.0, 1.0)

    # ===================== 2. DISTANT HARBOR HORIZON LIGHTS & SKY STARS =====================
    if water_q > 0.1:
        htw = (0.48 + 0.42 * np.sin(t * 2.2 + HARBOR_PH * 35.0)) * water_q
        stamp_points(
            HARBOR_P,
            np.where(htw > 0.72, C("+"), C(".")),
            HARBOR_COL * (0.68 * htw)[:, None],
            htw > 0.65,
            True,
            proj,
            char,
            col,
            dep,
            glow_m,
            steady,
            body,
            cols,
            rows,
            mark_body=False,
        )
        add_reflection(HARBOR_P, HARBOR_COL, 0.40 * htw)

        sx_s = (SKY_DIRS @ right) / np.maximum(SKY_DIRS @ fwd, 0.1)
        sy_s = (SKY_DIRS @ up) / np.maximum(SKY_DIRS @ fwd, 0.1)
        sc = ((0.5 + sx_s * FOCAL * 0.5 / aspect) * cols).astype(int)
        sr = ((MIDDLE - sy_s * FOCAL * 0.5) * rows).astype(int)
        in_f = (SKY_DIRS @ fwd > 0.1) & (sc >= 0) & (sc < cols) & (sr >= 0) & (sr < rows)
        sc, sr, sph = sc[in_f], sr[in_f], SKY_PH[in_f]
        free_st = (char[sr, sc] == 0) & (~water_mask[sr, sc])
        sc, sr, sph = sc[free_st], sr[free_st], sph[free_st]
        tw = (0.18 + 0.65 * (np.clip(np.sin(t * (1.0 + 2.0 * sph[:, 0]) + sph[:, 1] * 45.0), 0.0, 1.0) ** 3)) * water_q
        char[sr, sc] = np.where(tw < 0.36, C("."), np.where(tw < 0.64, C("+"), C("*")))
        col[sr, sc] = STAR_COL * tw[:, None]
        glow_m[sr, sc] = tw > 0.58

    # ===================== 3. WATERFRONT PIER, PILINGS & LAMPS =====================
    pier_q = span(t, T_PIER)
    if pier_q > 0.01:
        vis_p = t >= PIER_APP
        if vis_p.any():
            p_age = t - PIER_APP[vis_p]
            p_sp = p_age < 0.10
            p_g = np.where(p_sp, C("*"), PIER_CH[vis_p])
            p_c = np.where(p_sp[:, None], GOLD * 1.25, PIER_COL[vis_p])
            stamp_points(
                PIER_P[vis_p], p_g, p_c, p_sp, True, proj, char, col, dep, glow_m, steady, body, cols, rows, mark_body=True
            )

        # Pier pilings & safety railings
        if pier_q > 0.25:
            pil_cols = np.tile(PIER_WOOD * 0.72, (len(PILING_SEGS), 1))
            raster_segments(
                PILING_SEGS, pil_cols, np.zeros(len(PILING_SEGS), dtype=bool),
                proj, char, col, dep, glow_m, body, cols, rows, cw, ch, steps=12,
            )
            rail_cols = np.tile(STEEL_COL * 0.78, (len(RAIL_SEGS), 1))
            raster_segments(
                RAIL_SEGS, rail_cols, np.zeros(len(RAIL_SEGS), dtype=bool),
                proj, char, col, dep, glow_m, body, cols, rows, cw, ch, steps=36,
            )
            lamp_cols = np.tile(STEEL_COL * 0.90, (len(LAMP_SEGS), 1))
            raster_segments(
                LAMP_SEGS, lamp_cols, np.zeros(len(LAMP_SEGS), dtype=bool),
                proj, char, col, dep, glow_m, body, cols, rows, cw, ch, steps=14,
            )

        # Glowing warm waterfront pier lamps
        if t >= T_PIER[1] - 0.2:
            lq = float(smooth((t - (T_PIER[1] - 0.2)) / 0.45))
            l_tw = 0.92 + 0.10 * np.sin(t * 4.0 + np.arange(len(LAMP_BULBS)) * 1.7)
            stamp_points(
                LAMP_BULBS,
                C("*"),
                WARM_LAMP * (1.28 * lq * l_tw)[:, None],
                True,
                True,
                proj,
                char,
                col,
                dep,
                glow_m,
                steady,
                body,
                cols,
                rows,
                mark_body=False,
                z_bias=0.06,
            )
            add_reflection(LAMP_BULBS, WARM_LAMP, 0.95 * lq * l_tw)

    # ===================== 4. 3D STEEL A-FRAME SUPPORT LEGS =====================
    af_q = span(t, T_AFRAME)
    if af_q > 0.01:
        # Grow each leg upward progressively from pier footing to central hub
        segs_cur = AFRAME_SEGS.copy()
        segs_cur[:, 1, :] = segs_cur[:, 0, :] + (segs_cur[:, 1, :] - segs_cur[:, 0, :]) * af_q
        af_cols = np.tile(STEEL_COL * 0.95, (len(segs_cur), 1))
        raster_segments(
            segs_cur, af_cols, np.zeros(len(segs_cur), dtype=bool),
            proj, char, col, dep, glow_m, body, cols, rows, cw, ch, steps=38,
        )
        if af_q < 0.99:
            tips = segs_cur[:4, 1, :]
            stamp_points(tips, C("*"), GOLD * 1.35, True, False, proj, char, col, dep, glow_m, steady, body, cols, rows, mark_body=False, z_bias=0.10)

    # ===================== 5. 3D TWIN-RIM SPOKED FERRIS WHEEL & CHASING NEON =====================
    wheel_q = span(t, T_WHEEL)
    lights_q = span(t, T_LIGHTS)
    spin_time = max(0.0, t - T_SPIN)
    spin_ang = spin_time * 0.28 * float(smooth(spin_time / 1.5))

    # Central glowing hub medallion pops on
    if t >= T_HUB:
        hq = float(smooth((t - T_HUB) / 0.30))
        h_fl = float(max(0.0, 1.0 - (t - T_HUB) / FLASH) ** 2)
        h_col = np.where(HUB_RING[:, None], GOLD * 1.15, NEON_PINK * 0.85 + GOLD * 0.25)
        h_col = h_col + (WHITE - np.clip(h_col, 0.0, 1.0)) * (0.80 * h_fl)
        h_g = np.where(HUB_RING, C("@"), C("*"))
        stamp_points(
            HUB_P, h_g, h_col * hq, True, True, proj, char, col, dep, glow_m, steady, body, cols, rows, mark_body=True
        )
        add_reflection(np.array([[0.0, HUB_Y, 0.0]], np.float32), GOLD, 0.95 * hq)

    if wheel_q > 0.01:
        max_ang = TAU * wheel_q
        w_segs, w_cols, w_glow = [], [], []

        # Outer twin rims & inner concentric truss rings (48 segments per ring for silky roundness)
        n_arc = 48
        arc_angs = np.linspace(0.0, TAU, n_arc + 1, dtype=np.float32) + spin_ang
        for ring_r, col_base, is_outer in ((WHEEL_R, STEEL_BRIGHT, True), (INNER_R, STEEL_COL * 0.92, False)):
            for sgn_z in (-1.0, 1.0):
                z_r = sgn_z * WHEEL_HZ
                for i in range(n_arc):
                    local_u = i / n_arc
                    if local_u > wheel_q:
                        continue
                    a0, a1 = float(arc_angs[i]), float(arc_angs[i + 1])
                    p0 = [ring_r * math.cos(a0), HUB_Y + ring_r * math.sin(a0), z_r]
                    p1 = [ring_r * math.cos(a1), HUB_Y + ring_r * math.sin(a1), z_r]
                    w_segs.append((p0, p1))
                    # Subtle neon tint reflected onto outer rims once lights ignite
                    c_seg = col_base if (lights_q < 0.05 or not is_outer) else (col_base * 0.65 + neon_rainbow(a0 * 2.0 - t * 1.6) * (0.55 * lights_q))
                    w_cols.append(c_seg)
                    w_glow.append(is_outer and lights_q > 0.3)

        # 16 Radial Spokes (front + back) & 3D depth crossbars connecting the twin rims
        for k in range(N_SPOKES):
            if (k / N_SPOKES) > wheel_q:
                continue
            ang = TAU * k / N_SPOKES + spin_ang
            ca, sa = math.cos(ang), math.sin(ang)
            ox, oy = WHEEL_R * ca, HUB_Y + WHEEL_R * sa
            ix, iy = INNER_R * ca, HUB_Y + INNER_R * sa

            for sgn_z in (-1.0, 1.0):
                z_r = sgn_z * WHEEL_HZ
                w_segs.append(([0.0, HUB_Y, z_r], [ox, oy, z_r]))
                w_cols.append(STEEL_COL * (0.95 if sgn_z > 0 else 0.72))
                w_glow.append(False)

            # Outer & inner crossbars joining front rim to back rim
            w_segs.append(([ox, oy, -WHEEL_HZ], [ox, oy, WHEEL_HZ]))
            w_cols.append(STEEL_BRIGHT * 0.95)
            w_glow.append(False)
            w_segs.append(([ix, iy, -WHEEL_HZ], [ix, iy, WHEEL_HZ]))
            w_cols.append(STEEL_COL * 0.80)
            w_glow.append(False)

        if w_segs:
            raster_segments(
                np.array(w_segs, np.float32),
                np.array(w_cols, np.float32),
                np.array(w_glow, dtype=bool),
                proj,
                char,
                col,
                dep,
                glow_m,
                body,
                cols,
                rows,
                cw,
                ch,
                steps=22,
            )

        # Leading drawing spark racing around the outer rim during build
        if wheel_q < 0.99:
            sa_tip = max_ang + spin_ang
            tip_pts = np.array(
                [
                    [WHEEL_R * math.cos(sa_tip), HUB_Y + WHEEL_R * math.sin(sa_tip), WHEEL_HZ],
                    [WHEEL_R * math.cos(sa_tip), HUB_Y + WHEEL_R * math.sin(sa_tip), -WHEEL_HZ],
                ],
                np.float32,
            )
            stamp_points(tip_pts, C("*"), WHITE * 1.4, True, False, proj, char, col, dep, glow_m, steady, body, cols, rows, mark_body=False, z_bias=0.12)

    # ===================== 6. 16 SWINGING PASSENGER GONDOLAS =====================
    if t >= T_GONDOLAS[0]:
        g_pts_all, g_col_all, g_ch_all, g_gl_all = [], [], [], []
        g_refl_p, g_refl_c = [], []

        for k in range(N_SPOKES):
            tk = T_GONDOLAS[0] + (T_GONDOLAS[1] - T_GONDOLAS[0]) * (k / N_SPOKES)
            age_g = t - tk
            if age_g < 0.0:
                continue
            pop_fl = float(max(0.0, 1.0 - age_g / FLASH) ** 2)
            pop_sc = float(smooth(age_g / 0.22)) * (1.0 + 0.25 * pop_fl)

            ang = TAU * k / N_SPOKES + spin_ang
            pivot = np.array([WHEEL_R * math.cos(ang), HUB_Y + WHEEL_R * math.sin(ang), 0.0], np.float32)

            # Gentle gravity pendulum swing as the wheel rotates
            sway = 0.075 * math.sin(t * 2.1 + k * 0.95) * (0.4 + 0.6 * lights_q)
            cs, ss = math.cos(sway), math.sin(sway)

            lp = GOND_P * pop_sc
            rx = lp[:, 0] * cs - lp[:, 1] * ss
            ry = lp[:, 0] * ss + lp[:, 1] * cs
            wp = np.stack([pivot[0] + rx, pivot[1] + ry, pivot[2] + lp[:, 2]], axis=1)

            roof_c = CABIN_ROOFS[k % len(CABIN_ROOFS)]
            warm_on = 0.55 + 0.55 * lights_q
            c_arr = np.where(
                GOND_WIN[:, None],
                WARM_LAMP * (1.18 * warm_on),
                np.where(GOND_ROOF[:, None], roof_c * 0.95, STEEL_COL * 0.80),
            )
            if pop_fl > 0.01:
                c_arr = c_arr + (WHITE - np.clip(c_arr, 0.0, 1.0)) * (0.82 * pop_fl)

            ch_arr = np.where(GOND_STRUT, C("|"), np.where(GOND_WIN, C("#"), np.where(GOND_ROOF, C("="), C(":"))))
            gl_arr = GOND_WIN | (pop_fl > 0.20)

            g_pts_all.append(wp)
            g_col_all.append(c_arr)
            g_ch_all.append(ch_arr)
            g_gl_all.append(gl_arr)

            # Gondola cabin light reflects down into the bay water
            g_refl_p.append(pivot + np.array([0.0, -0.10, 0.0], np.float32))
            g_refl_c.append(WARM_LAMP * 0.65 + roof_c * 0.45)

        if g_pts_all:
            stamp_points(
                np.concatenate(g_pts_all),
                np.concatenate(g_ch_all),
                np.concatenate(g_col_all),
                np.concatenate(g_gl_all),
                True,
                proj,
                char,
                col,
                dep,
                glow_m,
                steady,
                body,
                cols,
                rows,
                mark_body=True,
            )
            add_reflection(np.array(g_refl_p, np.float32), np.array(g_refl_c, np.float32), 0.78)

    # ===================== 7. CHASING NEON RIM & SPOKE LIGHT SHOW =====================
    if lights_q > 0.01:
        # Smoothly blend between carnival show modes every ~6 seconds
        mode_q = (t * 0.18) % 3.0
        n_rim = 48
        ra = np.linspace(0.0, TAU, n_rim, endpoint=False, dtype=np.float32) + spin_ang
        rim_pts, rim_cols, rim_ch = [], [], []

        for sgn_z in (-1.0, 1.0):
            z_r = sgn_z * (WHEEL_HZ + 0.008)
            p_r = np.stack([WHEEL_R * np.cos(ra), HUB_Y + WHEEL_R * np.sin(ra), np.full(n_rim, z_r, np.float32)], 1)
            # Sweeping chase pulse around the rim
            chase = 0.55 + 0.55 * (0.5 + 0.5 * np.sin(ra * 4.0 - t * 6.5)) ** 2
            c_gold = GOLD * (0.75 + 0.45 * chase)[:, None]
            c_neon = neon_rainbow(ra * 2.0 - t * 2.2) * (0.75 + 0.50 * chase)[:, None]
            c_duo = np.where((np.sin(ra * 8.0 - t * 5.0) > 0.0)[:, None], NEON_CYAN, NEON_PINK) * (0.75 + 0.50 * chase)[:, None]

            w1 = float(smooth(1.0 - abs(mode_q - 0.5)))
            w2 = float(smooth(1.0 - abs(mode_q - 1.5)))
            w3 = max(0.0, 1.0 - w1 - w2)
            c_mix = (c_gold * w1 + c_duo * w2 + c_neon * w3) * lights_q
            rim_pts.append(p_r)
            rim_cols.append(c_mix)
            rim_ch.append(np.where(chase > 0.92, C("@"), C("*")))

        rim_p_all = np.concatenate(rim_pts)
        rim_c_all = np.concatenate(rim_cols)
        rim_g_all = np.concatenate(rim_ch)
        stamp_points(
            rim_p_all, rim_g_all, rim_c_all, True, True, proj, char, col, dep, glow_m, steady, body, cols, rows, mark_body=False, z_bias=0.05
        )
        add_reflection(rim_p_all, rim_c_all, 0.90 * lights_q)

        # Radial pulsing spoke LEDs rippling outward from the hub to the outer rim!
        sp_pts, sp_cols, sp_ch = [], [], []
        radii_led = np.linspace(0.20, WHEEL_R - 0.10, 5, dtype=np.float32)
        for k in range(N_SPOKES):
            ang = TAU * k / N_SPOKES + spin_ang
            ca, sa = math.cos(ang), math.sin(ang)
            wave_r = 0.45 + 0.70 * (0.5 + 0.5 * np.sin(radii_led * 7.5 - t * 6.0 + k * 0.4)) ** 2
            c_sp = neon_rainbow(ang * 2.0 + radii_led * 3.0 - t * 2.0) * (wave_r * lights_q)[:, None]
            for sgn_z in (-1.0, 1.0):
                p_s = np.stack([radii_led * ca, HUB_Y + radii_led * sa, np.full_like(radii_led, sgn_z * (WHEEL_HZ + 0.006))], 1)
                sp_pts.append(p_s)
                sp_cols.append(c_sp)
                sp_ch.append(np.where(wave_r > 0.95, C("*"), C("+")))

        sp_p_all = np.concatenate(sp_pts)
        sp_c_all = np.concatenate(sp_cols)
        sp_g_all = np.concatenate(sp_ch)
        stamp_points(
            sp_p_all, sp_g_all, sp_c_all, True, True, proj, char, col, dep, glow_m, steady, body, cols, rows, mark_body=False, z_bias=0.04
        )
        add_reflection(sp_p_all[::2], sp_c_all[::2], 0.65 * lights_q)

    # ===================== 8. LAUNCHING WATERFRONT FIREWORKS =====================
    rise_dur = 0.95
    drag, tails, tail_gap = 1.65, 3, 0.038

    for tb, center, vel, c1, c2, kind, life, ph_f, sid in FIREWORKS + extra_fireworks:
        # Climbing rocket shell from behind the bay water
        sa = t - (tb - rise_dur)
        if 0.0 <= sa < rise_dur:
            y0_fw = WATER_Y + 0.04
            sh_pts, sh_ch, sh_cols = [], [], []
            for j in range(12, 0, -1):
                aj = sa - 0.028 * j
                if aj < 0.0:
                    continue
                u_s = aj / rise_dur
                px = float(center[0]) + 0.03 * math.sin(7.0 * u_s + sid)
                py = float(center[1]) - (float(center[1]) - y0_fw) * ((1.0 - u_s) ** 2)
                sh_pts.append([px, py, float(center[2])])
                sh_ch.append(C("|") if j < 5 else C("."))
                sh_cols.append(GOLD * ((1.0 - j / 13.0) ** 0.85))
            u_h = sa / rise_dur
            hx = float(center[0]) + 0.03 * math.sin(7.0 * u_h + sid)
            hy = float(center[1]) - (float(center[1]) - y0_fw) * ((1.0 - u_h) ** 2)
            sh_pts.append([hx, hy, float(center[2])])
            sh_ch.append(C("*"))
            sh_cols.append(WHITE * 1.35)
            stamp_points(
                np.array(sh_pts, np.float32), np.array(sh_ch, np.int32), np.array(sh_cols, np.float32),
                True, False, proj, char, col, dep, glow_m, steady, body, cols, rows, mark_body=False,
            )

        age = t - tb
        if not 0.0 <= age < 2.2:
            continue

        if age < 0.38:
            fl_f = (1.0 - age / 0.38) ** 2
            fx, fy, fz = proj(center[None])
            ic_f, ir_f = int(fx[0]), int(fy[0])
            if 0 <= ic_f < cols and 0 <= ir_f < rows and fz[0] < dep[ir_f, ic_f]:
                draw_flare(char, col, glow_m, steady, ir_f, ic_f, 2 + int(4 * fl_f), c1 * 0.5 + WHITE * 0.5, 1.30 * fl_f)

        def fw_pos(a):
            p = center[None] + vel * (1.0 - math.exp(-drag * max(a, 0.0))) / drag
            p[:, 1] -= 0.14 * (a * a)
            return p

        head = fw_pos(age)
        back = fw_pos(age - tail_gap)
        hx_s, hy_s, _ = proj(head)
        bx_s, by_s, _ = proj(back)
        st_g = slope_char((hx_s - bx_s) * cw, -(hy_s - by_s) * ch)

        u_life = np.clip(age / life, 0.0, 1.0)
        mix = np.clip((u_life - 0.25) / 0.45, 0.0, 1.0)
        base_c = c1[None] * (1.0 - mix)[:, None] + c2[None] * mix[:, None]
        hot = max(0.0, 1.0 - age / 0.25)
        rgb_f = base_c + (WHITE - base_c) * hot

        dying = age > life - 0.55
        flick = np.where(dying, np.sin(age * 36.0 + ph_f) > -0.2, True)
        fade = np.clip((life - age) / 0.55, 0.0, 1.0) * flick
        live = fade > 0.06
        if not live.any():
            continue

        for j in range(tails, 0, -1):
            if age - tail_gap * j > 0.0:
                tp = fw_pos(age - tail_gap * j)[live]
                tg = np.where(dying[live], C("."), st_g[live])
                tc = rgb_f[live] * (fade[live] * (0.78 - 0.18 * j))[:, None]
                stamp_points(tp, tg, tc, True, False, proj, char, col, dep, glow_m, steady, body, cols, rows, mark_body=False)

        hp = head[live]
        hg = np.where(dying[live], C("+"), C("*"))
        hc = rgb_f[live] * (fade[live] * 1.28)[:, None]
        stamp_points(hp, hg, hc, True, False, proj, char, col, dep, glow_m, steady, body, cols, rows, mark_body=False)
        # Shimmering firework reflections dancing in the bay water below!
        add_reflection(hp[::2], rgb_f[live][::2], 0.82 * fade[live][::2])

    # ===================== 9. REAL 3D RIPPLING BAY WATER REFLECTIONS =====================
    if water_q > 0.05 and refl_pts:
        rp = np.concatenate(refl_pts)
        rc = np.concatenate(refl_cols)
        rk = np.concatenate(refl_k)

        # Planar mirror across WATER_Y + realistic horizontal sinusoidal water ripple distortion
        h_above = np.maximum(rp[:, 1] - WATER_Y, 0.02)
        rp_mir = rp.copy()
        rp_mir[:, 1] = 2.0 * WATER_Y - rp[:, 1]
        ripple = (0.032 + 0.028 * np.minimum(h_above, 1.6)) * np.sin(h_above * 14.0 - t * 4.2 + rp[:, 0] * 3.5 + rp[:, 2] * 4.0)
        rp_mir[:, 0] += ripple

        sx, sy, sz = proj(rp_mir)
        ix, iy = np.round(sx).astype(int), np.round(sy).astype(int)
        ok_r = (ix >= 0) & (ix < cols) & (iy >= 0) & (iy < rows) & (sz > 0.25)
        if ok_r.any():
            ix, iy, sz, rc, rk, ha = ix[ok_r], iy[ok_r], sz[ok_r], rc[ok_r], rk[ok_r], h_above[ok_r]
            # Draw reflections STRICTLY on visible open water (never bleeding over the pier or pilings!)
            on_water = water_mask[iy, ix] & (~body[iy, ix])
            if on_water.any():
                ix, iy, rc, rk, ha = ix[on_water], iy[on_water], rc[on_water], rk[on_water], ha[on_water]
                atten = np.exp(-ha / 2.2) * (0.52 + 0.25 * np.sin(ha * 18.0 - t * 5.0)) * water_q
                strength = np.clip(rk * atten, 0.0, 1.15)
                ord_r = np.argsort(strength)
                ix, iy, rc, strength = ix[ord_r], iy[ord_r], rc[ord_r], strength[ord_r]

                # Wide shimmering horizontal ripple strokes on the water
                for dx_off, w_off in ((0, 1.0), (-1, 0.55), (1, 0.55)):
                    xx = np.clip(ix + dx_off, 0, cols - 1)
                    valid_x = water_mask[iy, xx] & (~body[iy, xx])
                    if not valid_x.any():
                        continue
                    vy, vx = iy[valid_x], xx[valid_x]
                    st_v = strength[valid_x] * w_off
                    col_v = rc[valid_x] * st_v[:, None]
                    char[vy, vx] = np.where(st_v > 0.52, C("="), np.where(st_v > 0.26, C("~"), C("-")))
                    col[vy, vx] = np.maximum(col[vy, vx], np.clip(col_v, 0.0, 1.15))
                    glow_m[vy, vx] |= st_v > 0.42

    # Subtle hub ignition burst flare
    if T_HUB <= t < T_HUB + 0.65:
        fl_h = (1.0 - (t - T_HUB) / 0.65) ** 2
        hx, hy, _ = proj(np.array([[0.0, HUB_Y, WHEEL_HZ + 0.04]], np.float32))
        draw_flare(char, col, glow_m, steady, int(hy[0]), int(hx[0]), 2 + int(5 * fl_h), GOLD + (WHITE - GOLD) * fl_h, 1.35 * fl_h)

    loop_fade = float(smooth((LOOP - t) / 0.65))
    if loop_fade < 0.999:
        col *= loop_fade

    return char, col, glow_m, steady


# Window & crisp selective-bloom ASCII renderer
TITLE = "3D Night Ferris Wheel by the Water"
CW, CH, FONT_PX = 6, 9, 10
COLS, ROWS = 136, 118
W, H = COLS * CW, ROWS * CH
MONO = "consolas,menlo,dejavusansmono,couriernew,monospace"
TRAIL = 0.38


class Renderer:
    def __init__(self, cols=COLS, rows=ROWS, cw=CW, ch=CH, font_px=FONT_PX):
        self.cols, self.rows, self.cw, self.ch = cols, rows, cw, ch
        self.w, self.h = cols * cw, rows * ch
        font = pygame.font.SysFont(MONO, font_px, bold=True)
        atlas = []
        for code in range(32, 127):
            s = pygame.Surface((cw, ch))
            g = font.render(chr(code), True, (255, 255, 255))
            s.blit(g, ((cw - g.get_width()) // 2, (ch - g.get_height()) // 2))
            atlas.append(pygame.surfarray.array3d(s).transpose(1, 0, 2))
        self.atlas = np.stack(atlas)

        self.art = pygame.Surface((self.w, self.h))
        self.trail = pygame.Surface((self.w, self.h))
        self.out = pygame.Surface((self.w, self.h))
        self.tint = pygame.Surface((cols, rows))
        self.moving = pygame.Surface((self.w, self.h))
        self.still = pygame.Surface((self.w, self.h))
        self.glow_src = pygame.Surface((self.w, self.h))
        self.backdrop = self._make_backdrop()
        self.last_t = None

    def _make_backdrop(self):
        ys = np.linspace(0.0, 1.0, self.h)[None, :]
        arr = np.empty((self.w, self.h, 3), np.uint8)
        arr[:, :, 0] = np.clip(4 + 7 * (1.0 - np.abs(ys - 0.58) * 1.6), 0, 255)
        arr[:, :, 1] = np.clip(6 + 10 * (1.0 - np.abs(ys - 0.58) * 1.5), 0, 255)
        arr[:, :, 2] = np.clip(15 + 22 * (1.0 - np.abs(ys - 0.58) * 1.4), 0, 255)
        return pygame.surfarray.make_surface(arr)

    @staticmethod
    def blur(src, size, radius):
        small = pygame.transform.smoothscale(src, size)
        if hasattr(pygame.transform, "gaussian_blur"):
            small = pygame.transform.gaussian_blur(small, max(1, radius))
        return small

    def selective_glow(self, col, glow_m):
        if not glow_m.any():
            return
        w, h = self.w, self.h
        self.tinted(col * glow_m[..., None], self.glow_src)
        tight = self.blur(self.glow_src, (w // 5, h // 5), 1)
        wide = self.blur(tight, (w // 10, h // 10), 2)
        for layer, amount in ((tight, 0.74), (wide, 0.44)):
            layer = pygame.transform.smoothscale(layer, (w, h))
            layer.fill((int(255 * amount),) * 3, special_flags=pygame.BLEND_MULT)
            self.out.blit(layer, (0, 0), special_flags=pygame.BLEND_ADD)

    def tinted(self, col, into):
        pygame.surfarray.blit_array(self.tint, (np.clip(col, 0.0, 1.0) * 255).astype(np.uint8).transpose(1, 0, 2))
        pygame.transform.scale(self.tint, (self.w, self.h), into)
        into.blit(self.art, (0, 0), special_flags=pygame.BLEND_MULT)
        return into

    def draw(self, t, auto_cam, extra_yaw, extra_pitch, extra_dist, extra_fireworks):
        w, h = self.w, self.h
        char, col, glow_m, steady = frame(
            t, auto_cam, extra_yaw, extra_pitch, extra_dist, extra_fireworks,
            self.cols, self.rows, self.cw, self.ch,
        )
        pygame.surfarray.blit_array(self.art, self.atlas[char].transpose(1, 3, 0, 2, 4).reshape(w, h, 3))

        if self.last_t is None or t < self.last_t:
            self.trail.fill((0, 0, 0))
        self.last_t = t

        self.trail.fill((int(TRAIL * 255),) * 3, special_flags=pygame.BLEND_MULT)
        self.trail.blit(self.tinted(col * (~steady)[..., None], self.moving), (0, 0), special_flags=pygame.BLEND_MAX)

        self.out.blit(self.backdrop, (0, 0))
        self.out.blit(self.trail, (0, 0), special_flags=pygame.BLEND_ADD)
        self.out.blit(self.tinted(col * steady[..., None], self.still), (0, 0), special_flags=pygame.BLEND_MAX)
        self.selective_glow(col, glow_m)
        return self.out


def window_size():
    info = pygame.display.Info()
    k = 1.0
    if info.current_w > 0 and info.current_h > 0:
        k = min(1.0, 0.88 * info.current_h / H, 0.95 * info.current_w / W)
    return int(W * k), int(H * k)


def main():
    pygame.init()
    size = window_size()
    window = pygame.display.set_mode(size)
    pygame.display.set_caption(TITLE)
    renderer, clock = Renderer(), pygame.time.Clock()

    t, paused, auto_cam = 0.0, False, True
    extra_yaw, extra_pitch, extra_dist = 0.0, 0.0, 0.0
    extra_fireworks = []
    extra_seed = 50
    screen = renderer.draw(t, auto_cam, extra_yaw, extra_pitch, extra_dist, extra_fireworks)

    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                return 0
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_SPACE:
                    paused = not paused
                elif e.key == pygame.K_r:
                    t, extra_yaw, extra_pitch, extra_dist = 0.0, 0.0, 0.0, 0.0
                    extra_fireworks.clear()
                elif e.key == pygame.K_c:
                    auto_cam = not auto_cam
                elif e.key == pygame.K_f:
                    rng = np.random.default_rng(extra_seed)
                    extra_seed += 1
                    bx = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.85, 1.32))
                    by = float(rng.uniform(1.30, 1.65))
                    bz = float(rng.uniform(-2.2, -1.8))
                    extra_fireworks.append(make_firework(t + 0.95, bx, by, bz, extra_seed % 3, extra_seed, extra_seed))
                elif e.key == pygame.K_s:
                    pygame.image.save(screen, str(Path(__file__).with_name(f"ferris_wheel_{int(time.time())}.png")))

        dt = clock.tick(30) / 1000.0
        keys = pygame.key.get_pressed()
        extra_yaw += (int(keys[pygame.K_RIGHT]) - int(keys[pygame.K_LEFT])) * dt * 1.1
        extra_pitch += (int(keys[pygame.K_UP]) - int(keys[pygame.K_DOWN])) * dt * 0.7
        if keys[pygame.K_EQUALS] or keys[pygame.K_KP_PLUS]:
            extra_dist -= dt * 1.3
        if keys[pygame.K_MINUS] or keys[pygame.K_KP_MINUS]:
            extra_dist += dt * 1.3

        if not paused:
            t += min(dt, 1.0 / 15.0)
            if t > LOOP:
                t = 0.0
                extra_fireworks.clear()
            extra_fireworks = [fw for fw in extra_fireworks if t < fw[0] + 2.3]
            screen = renderer.draw(t, auto_cam, extra_yaw, extra_pitch, extra_dist, extra_fireworks)

        window.blit(screen if size == (W, H) else pygame.transform.smoothscale(screen, size), (0, 0))
        pygame.display.flip()


if __name__ == "__main__":
    sys.exit(main())