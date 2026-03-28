"""
Hex-map hill generator — hex-centred hills on flat plains with hex grid overlay.

Randomly picks a few hex cells (isolated + clusters) to become hills.
Each hill crest sits at its hex centre.  Ridged multifractal noise adds
surface detail; Lambertian relief shading gives depth.  Thin semi-transparent
hex grid overlaid on top.

Requirements:  pip install numpy matplotlib opensimplex scipy
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from opensimplex import OpenSimplex
from scipy.ndimage import gaussian_filter

# ═══════════════════════════════════════════════════════════════════════════════
#  Noise helpers
# ═══════════════════════════════════════════════════════════════════════════════

class Noise:
    def __init__(self, seed=42):
        self.n0 = OpenSimplex(seed=seed)
        self.n1 = OpenSimplex(seed=seed + 1)
        self.n2 = OpenSimplex(seed=seed + 2)
        self.n3 = OpenSimplex(seed=seed + 3)
        self.n4 = OpenSimplex(seed=seed + 4)

    # ── per-pixel scalar helpers (used inside loops) ──────────────────────
    def fbm(self, gen, x, y, octaves=5, lac=2.0, gain=0.5):
        val, freq, amp = 0.0, 1.0, 1.0
        for _ in range(octaves):
            val += gen.noise2(x * freq, y * freq) * amp
            freq *= lac; amp *= gain
        return val

    def ridged(self, gen, x, y, octaves=5, lac=2.0, gain=0.5):
        """Ridged multifractal: invert abs, square, weight by previous."""
        val, freq, amp, prev = 0.0, 1.0, 0.5, 1.0
        for _ in range(octaves):
            n = gen.noise2(x * freq, y * freq)
            n = 1.0 - abs(n)
            n = n * n
            n *= prev
            prev = n
            val += n * amp
            freq *= lac; amp *= gain
        return val

    def warped_ridged(self, x, y, warp=0.45):
        """Domain-warped ridged multifractal."""
        wx = self.n3.noise2(x * 0.8, y * 0.8) * warp
        wy = self.n3.noise2(x * 0.8 + 5.2, y * 0.8 + 1.3) * warp
        return self.ridged(self.n0, x + wx, y + wy)

    def erosion(self, x, y):
        """High freq abs-noise for erosion channels."""
        return (0.5 * abs(self.n1.noise2(x * 5, y * 5))
              + 0.25 * abs(self.n1.noise2(x * 11, y * 11)))

    def grass(self, x, y):
        a = self.n2.noise2(x * 2.5, y * 2.5) * 0.5 + 0.5
        b = self.n2.noise2(x * 7, y * 7) * 0.5 + 0.5
        return (a + 0.3 * b) / 1.3

    def detail(self, x, y):
        """Additional mid-frequency detail noise."""
        return self.n4.noise2(x * 4, y * 4)


# ═══════════════════════════════════════════════════════════════════════════════
#  Hex grid geometry (flat-topped)
# ═══════════════════════════════════════════════════════════════════════════════

def hex_centres(n_cols, n_rows, hex_r):
    """Return (col, row) → (px, py) dict for flat-topped hex grid.
    Uses same origin as hex_grid_lines so hills sit centred in cells."""
    col_step = hex_r * 1.5
    row_step = hex_r * np.sqrt(3)
    centres = {}
    for c in range(n_cols):
        for r in range(n_rows):
            px = c * col_step
            py = r * row_step
            if c % 2 == 1:
                py += row_step / 2
            centres[(c, r)] = (px, py)
    return centres


def hex_neighbours(c, r):
    """Return the 6 neighbours of hex (c, r) in a flat-topped offset grid."""
    if c % 2 == 0:
        return [(c+1, r-1), (c+1, r), (c, r+1),
                (c-1, r), (c-1, r-1), (c, r-1)]
    else:
        return [(c+1, r), (c+1, r+1), (c, r+1),
                (c-1, r+1), (c-1, r), (c, r-1)]


# ═══════════════════════════════════════════════════════════════════════════════
#  Select hill hexes — some isolated, some clustered
# ═══════════════════════════════════════════════════════════════════════════════

def pick_hill_hexes(n_cols, n_rows, seed=42,
                    n_clusters=3, cluster_grow=2,
                    n_isolated=4):
    """Return dict  {(c,r): peak_height}  for hill hexes."""
    rng = np.random.default_rng(seed)
    all_hexes = {(c, r) for c in range(n_cols) for r in range(n_rows)}
    hills = {}  # (c,r) → peak_height

    # ── Clusters: pick seeds, then expand outward ────────────────────────
    used_seeds = set()
    for _ in range(n_clusters):
        # Pick a seed hex away from edges
        for _try in range(50):
            sc = rng.integers(2, n_cols - 2)
            sr = rng.integers(2, n_rows - 2)
            if (sc, sr) not in used_seeds:
                # Keep away from other cluster seeds
                too_close = any(abs(sc - oc) + abs(sr - orr) < 4
                                for (oc, orr) in used_seeds)
                if not too_close:
                    break
        used_seeds.add((sc, sr))
        # Peak is at the seed
        hills[(sc, sr)] = rng.uniform(0.85, 1.0)
        # Grow outward in rings
        frontier = {(sc, sr)}
        for ring in range(1, cluster_grow + 1):
            new_front = set()
            for (hc, hr) in frontier:
                for nc, nr in hex_neighbours(hc, hr):
                    if (nc, nr) in all_hexes and (nc, nr) not in hills:
                        d = max(1, abs(nc - sc) + abs(nr - sr))
                        h = max(0.30, hills[(sc, sr)] - d * rng.uniform(0.18, 0.30))
                        if rng.random() < 0.50:   # skip more for sparse clusters
                            hills[(nc, nr)] = h
                            new_front.add((nc, nr))
            frontier = new_front

    # ── Isolated single-hex hills ────────────────────────────────────────
    for _ in range(n_isolated):
        for _try in range(80):
            ic = rng.integers(1, n_cols - 1)
            ir = rng.integers(1, n_rows - 1)
            if (ic, ir) not in hills:
                adj_hills = any((nc, nr) in hills
                                for nc, nr in hex_neighbours(ic, ir))
                if not adj_hills:
                    break
        hills[(ic, ir)] = rng.uniform(0.30, 0.55)

    return hills


# ═══════════════════════════════════════════════════════════════════════════════
#  Build heightmap — smooth bumps at hill hexes + noise detail
# ═══════════════════════════════════════════════════════════════════════════════

def build_heightmap(ng, img_w, img_h, centres, hills, hex_r, noise_scale):
    """
    For every pixel, compute height from hill centres + smooth ridge
    connections between adjacent hills, then add noise detail.
    Uses additive soft-blending so adjacent hills merge into a single
    ridgeline rather than creating star/spoke artefacts.
    """
    print("  Computing base height field…")
    hmap = np.zeros((img_h, img_w), dtype=np.float64)
    influence_r_connected = hex_r * 0.7  # tight peak for hills that have ridges

    # Defer hill_arr creation until after tree_edges are known
    _hill_coords = hills  # reference for later

    ys = np.arange(img_h)
    xs = np.arange(img_w)
    xg, yg = np.meshgrid(xs, ys)

    # ── Step 1: For each pixel, find minimum distance to the "hill    ──
    #    skeleton": the set of points + line-segments connecting them.
    #    Then convert distance → height via a smooth falloff.
    #    This produces a single natural ridgeline with no spokes.

    # Build list of skeleton elements: centres + edge segments
    # Use a random spanning tree + a few extras for organic, non-star ridges
    all_edges = []
    done_pairs = set()
    for (c, r) in hills:
        for (nc, nr) in hex_neighbours(c, r):
            if (nc, nr) in hills:
                pair = (min((c,r),(nc,nr)), max((c,r),(nc,nr)))
                if pair in done_pairs:
                    continue
                done_pairs.add(pair)
                all_edges.append(pair)

    # Build random spanning forest via shuffled union-find
    rng_seg = np.random.default_rng(seed=hash(tuple(sorted(hills.keys()))) & 0xFFFFFFFF)
    parent = {}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for node in hills:
        parent[node] = node
    shuffled = list(all_edges)
    rng_seg.shuffle(shuffled)
    tree_edges = set()
    for a, b in shuffled:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
            tree_edges.add((a, b))
    # Randomly drop ~40% of tree edges for gaps in the ridge network
    drop = [e for e in tree_edges]
    rng_seg.shuffle(drop)
    n_drop = len(drop) * 2 // 5
    for e in drop[:n_drop]:
        tree_edges.discard(e)

    # Figure out which hills are connected by at least one ridge
    connected_hills = set()
    for (c1, r1), (c2, r2) in tree_edges:
        connected_hills.add((c1, r1))
        connected_hills.add((c2, r2))

    # Build hill array — only connected hills get a radial bump;
    # isolated hills get their shape entirely from a mini-ridge (below)
    hill_list = []  # (px, py, peak_h, radius)
    for (c, r), peak_h in _hill_coords.items():
        px, py = centres[(c, r)]
        if (c, r) in connected_hills:
            hill_list.append((px, py, peak_h, influence_r_connected))
    hill_arr = np.array(hill_list) if hill_list else np.empty((0, 4))

    # Convert each connected edge into a wandering polyline
    seg_list = []  # (ax, ay, bx, by, h_a, h_b)
    n_waypoints = 3  # interior waypoints per edge
    for (c1, r1), (c2, r2) in tree_edges:
        ax, ay = centres[(c1, r1)]
        bx, by = centres[(c2, r2)]
        h1, h2 = hills[(c1, r1)], hills[(c2, r2)]
        dx, dy = bx - ax, by - ay
        seg_len = np.sqrt(dx*dx + dy*dy)
        if seg_len < 1:
            continue
        perp_x, perp_y = -dy / seg_len, dx / seg_len
        pts = [(ax, ay)]
        for k in range(1, n_waypoints + 1):
            frac = k / (n_waypoints + 1)
            mx = ax + dx * frac
            my = ay + dy * frac
            offset = rng_seg.uniform(-0.25, 0.25) * seg_len
            mx += perp_x * offset
            my += perp_y * offset
            pts.append((mx, my))
        pts.append((bx, by))
        for k in range(len(pts) - 1):
            x0, y0 = pts[k]
            x1, y1 = pts[k + 1]
            f0 = k / (len(pts) - 1)
            f1 = (k + 1) / (len(pts) - 1)
            hh0 = h1 * (1 - f0) + h2 * f0
            hh1 = h1 * (1 - f1) + h2 * f1
            seg_list.append((x0, y0, x1, y1, hh0, hh1))

    # Generate mini-ridgelines for isolated hills (no ridge connections)
    # Each runs from near one hex edge to the opposite, peaking at centre
    iso_ridge_r = hex_r * 0.85  # lateral falloff for isolated ridges
    for (c, r), peak_h in _hill_coords.items():
        if (c, r) in connected_hills:
            continue
        cx, cy = centres[(c, r)]
        # Random direction for the ridge axis
        theta = rng_seg.uniform(0, np.pi)
        dx_dir = np.cos(theta)
        dy_dir = np.sin(theta)
        # Endpoints near hex edges (0.85 * hex_r from centre), height = 0
        half_len = hex_r * 0.85
        ax = cx - dx_dir * half_len
        ay = cy - dy_dir * half_len
        bx = cx + dx_dir * half_len
        by = cy + dy_dir * half_len
        # Build wandering polyline: endpoints at 0, peak at centre
        perp_x, perp_y = -dy_dir, dx_dir
        n_pts = 5  # finer subdivision for natural look
        pts = [(ax, ay)]
        for k in range(1, n_pts):
            frac = k / n_pts
            mx = ax + (bx - ax) * frac
            my = ay + (by - ay) * frac
            offset = rng_seg.uniform(-0.15, 0.15) * half_len * 2
            mx += perp_x * offset
            my += perp_y * offset
            pts.append((mx, my))
        pts.append((bx, by))
        # Height profile: 0 at ends, peak_h at centre (sine arch)
        for k in range(len(pts) - 1):
            f0 = k / (len(pts) - 1)
            f1 = (k + 1) / (len(pts) - 1)
            hh0 = peak_h * np.sin(np.pi * f0)
            hh1 = peak_h * np.sin(np.pi * f1)
            seg_list.append((pts[k][0], pts[k][1],
                             pts[k+1][0], pts[k+1][1], hh0, hh1))

    # Precompute spur noise texture (ridged MF with heavy warping for organic look)
    print("  Precomputing spur texture…")
    from scipy.ndimage import map_coordinates
    TEX_SIZE = 512
    TEX_SCALE = 10.0
    spur_tex = np.zeros((TEX_SIZE, TEX_SIZE))
    for j in range(TEX_SIZE):
        for i in range(TEX_SIZE):
            nx = i * TEX_SCALE / TEX_SIZE
            ny = j * TEX_SCALE / TEX_SIZE
            # Heavy warping for irregular spur shapes
            wx = ng.n2.noise2(nx * 0.5, ny * 0.5) * 0.6
            wy = ng.n2.noise2(nx * 0.5 + 3.7, ny * 0.5 + 7.1) * 0.6
            spur_tex[j, i] = ng.ridged(ng.n4, nx + wx, ny + wy)
    spur_tex = np.clip(spur_tex, 0, None)
    _sm = spur_tex.max()
    if _sm > 0:
        spur_tex /= _sm

    # Precompute domain-warp fields for organic contours
    # These distort pixel coordinates before distance calcs so shapes aren't geometric
    print("  Precomputing warp fields…")
    WARP_STEP = 4
    wrh = img_h // WARP_STEP + 1
    wrw = img_w // WARP_STEP + 1
    warp_x = np.zeros((wrh, wrw))
    warp_y = np.zeros((wrh, wrw))
    warp_scale = 0.007
    warp_amp = hex_r * 0.18  # subtle distortion (~10 pixels)
    for j in range(wrh):
        for i in range(wrw):
            wx = i * WARP_STEP * warp_scale
            wy = j * WARP_STEP * warp_scale
            warp_x[j, i] = ng.fbm(ng.n3, wx, wy, octaves=3, lac=2.0, gain=0.5) * warp_amp
            warp_y[j, i] = ng.fbm(ng.n3, wx + 17.3, wy + 31.7, octaves=3, lac=2.0, gain=0.5) * warp_amp
    from scipy.ndimage import zoom as _wz
    warp_x_full = _wz(warp_x, (img_h / wrh, img_w / wrw), order=1)[:img_h, :img_w]
    warp_y_full = _wz(warp_y, (img_h / wrh, img_w / wrw), order=1)[:img_h, :img_w]

    # Spur parameters — freq_u < freq_v so spurs radiate OUT from ridge
    spur_freq_u = 0.008   # along-ridge: stretched (low = spurs perpendicular)
    spur_freq_v = 0.045   # perpendicular: detail (high = ridges across slope)
    spur_floor  = 0.08    # deeper gullies between spurs
    ridge_r     = hex_r * 1.8  # wider ridge body

    # Process in tiles for memory efficiency
    tile = 256
    for ty in range(0, img_h, tile):
        ty1 = min(ty + tile, img_h)
        for tx in range(0, img_w, tile):
            tx1 = min(tx + tile, img_w)
            # Raw pixel coords + warped coords for organic shapes
            bx_raw = xg[ty:ty1, tx:tx1].astype(np.float64)
            by_raw = yg[ty:ty1, tx:tx1].astype(np.float64)
            bx_t = bx_raw + warp_x_full[ty:ty1, tx:tx1]
            by_t = by_raw + warp_y_full[ty:ty1, tx:tx1]
            best_h = np.zeros_like(bx_t)

            # Contribution from each hill centre (radial bump)
            for (hx, hy, peak, h_radius) in hill_arr:
                dx = bx_t - hx
                dy = by_t - hy
                dist = np.sqrt(dx*dx + dy*dy)
                t = np.clip(dist / h_radius, 0, 1)
                bump = (0.5 * (1 + np.cos(np.pi * t))) ** 0.6
                best_h = np.maximum(best_h, bump * peak)

            # Ridge segments with lateral spur modulation
            for (ax, ay, bx, by, h_a, h_b) in seg_list:
                sdx = bx - ax
                sdy = by - ay
                seg_len2 = sdx*sdx + sdy*sdy
                if seg_len2 < 1:
                    continue
                angle = np.arctan2(sdy, sdx)
                cos_a = np.cos(angle)
                sin_a = np.sin(angle)

                # Parameter along segment
                rel_x = bx_t - ax
                rel_y = by_t - ay
                t_along = (rel_x * sdx + rel_y * sdy) / seg_len2
                t_along = np.clip(t_along, 0, 1)

                # Closest point on segment & distance
                cx_seg = ax + t_along * sdx
                cy_seg = ay + t_along * sdy
                dist = np.sqrt((bx_t - cx_seg)**2 + (by_t - cy_seg)**2)

                # Ridge height interpolated along segment
                ridge_h = h_a * (1 - t_along) + h_b * t_along
                ridge_h *= 0.92

                # Steeper falloff from ridgeline (power-sharpened cosine)
                rt = np.clip(dist / ridge_r, 0, 1)
                profile = (0.5 * (1 + np.cos(np.pi * rt))) ** 0.6

                # ── Spur modulation via rotated texture lookup ──
                u = rel_x * cos_a + rel_y * sin_a   # along ridge
                v = -rel_x * sin_a + rel_y * cos_a  # perpendicular
                # Per-segment phase shift + noise-based jitter for irregularity
                seg_off = (ax * 0.0137 + ay * 0.0193)
                wfx = warp_x_full[ty:ty1, tx:tx1] * 0.04
                wfy = warp_y_full[ty:ty1, tx:tx1] * 0.04
                tex_u = ((u * spur_freq_u + seg_off + wfx) % TEX_SCALE)
                tex_v = ((v * spur_freq_v + TEX_SCALE * 0.5 + wfy) % TEX_SCALE)
                tex_i = tex_u / TEX_SCALE * (TEX_SIZE - 1)
                tex_j = tex_v / TEX_SCALE * (TEX_SIZE - 1)
                coords = np.array([tex_j.ravel(), tex_i.ravel()])
                spur_val = map_coordinates(
                    spur_tex, coords, order=1, mode='wrap'
                ).reshape(bx_t.shape)

                # Spurs active on mid-slopes only, fading out before the base
                # rt=0 is ridge crest, rt=1 is outer edge
                spur_weight = np.clip((rt - 0.05) * 3.0, 0, 1) * np.clip((0.85 - rt) * 4.0, 0, 1)
                spur_mod = 1.0 - spur_weight * (1.0 - spur_floor) * (1.0 - spur_val)
                profile *= spur_mod

                seg_val = profile * ridge_h
                best_h = np.maximum(best_h, seg_val)

            hmap[ty:ty1, tx:tx1] = best_h

    # Light smooth — keep spur crests sharp
    hmap = gaussian_filter(hmap, sigma=hex_r * 0.025)

    # Subtle surface micro-texture (ridged MF at reduced resolution)
    print("  Adding surface detail…")
    step = 3
    rh = img_h // step + 1
    rw = img_w // step + 1
    detail = np.zeros((rh, rw), dtype=np.float64)
    for j in range(rh):
        py = j * step
        for i in range(rw):
            px = i * step
            detail[j, i] = ng.warped_ridged(px * noise_scale,
                                            py * noise_scale, warp=0.4)

    from scipy.ndimage import zoom as ndzoom
    zy = img_h / rh
    zx = img_w / rw
    detail_full = ndzoom(detail, (zy, zx), order=1)[:img_h, :img_w]
    detail_full = np.clip(detail_full / 1.4, 0, 1)
    hmap += detail_full * hmap * 0.35

    hmap = np.clip(hmap, 0, 1)
    return hmap


# ═══════════════════════════════════════════════════════════════════════════════
#  Coloring — palette matched to reference image
# ═══════════════════════════════════════════════════════════════════════════════

def colorize(ng, hmap, img_w, img_h, noise_scale):
    """Build (H, W, 3) RGB terrain image."""
    print("  Colorizing…")
    img = np.zeros((img_h, img_w, 3), dtype=np.float64)

    # Per-pixel noise for subtle parchment texture
    rng = np.random.default_rng(42)
    pixel_noise = rng.uniform(-1, 1, (img_h, img_w)) * 0.025

    # ── Plains: warm sandy parchment
    p_r = 0.82 + pixel_noise
    p_g = 0.72 + pixel_noise * 0.9
    p_b = 0.57 + pixel_noise * 0.7

    # ── Low hills: warm orange-tan
    lo_r = 0.82 + pixel_noise * 0.5
    lo_g = 0.65 + pixel_noise * 0.5
    lo_b = 0.45 + pixel_noise * 0.3

    # ── Upper hills: warm reddish brown (closer to low hills)
    hi_r = 0.70 + pixel_noise * 0.3
    hi_g = 0.50 + pixel_noise * 0.3
    hi_b = 0.35 + pixel_noise * 0.2

    h = hmap

    # Blend plain → low-hill → high-hill
    # zone 1: plain  [0, 0.08]
    # zone 2: transition  [0.08, 0.25]
    # zone 3: low hill  [0.25, 0.55]
    # zone 4: upper hill  [0.55, 1.0]

    t1 = np.clip((h - 0.06) / 0.18, 0, 1)  # plain → low hill
    t1 = t1 * t1 * (3 - 2 * t1)
    t2 = np.clip((h - 0.35) / 0.35, 0, 1)  # low hill → upper hill
    t2 = t2 * t2 * (3 - 2 * t2)

    # Interpolate
    r = p_r * (1 - t1) + lo_r * t1
    gc = p_g * (1 - t1) + lo_g * t1
    b = p_b * (1 - t1) + lo_b * t1

    r = r * (1 - t2) + hi_r * t2
    gc = gc * (1 - t2) + hi_g * t2
    b = b * (1 - t2) + hi_b * t2

    img[:, :, 0] = r
    img[:, :, 1] = gc
    img[:, :, 2] = b
    return np.clip(img, 0, 1)


# ═══════════════════════════════════════════════════════════════════════════════
#  Relief / hillshade
# ═══════════════════════════════════════════════════════════════════════════════

def hillshade(hmap, azimuth_deg=315, altitude_deg=22, z_factor=35.0):
    """Lambertian hillshade → (H, W) in [0, 1].
    z_factor is high because hmap is in [0,1] over large pixel distances."""
    print("  Hillshade…")
    az = np.radians(azimuth_deg)
    alt = np.radians(altitude_deg)
    dy, dx = np.gradient(hmap * z_factor)
    slope = np.arctan(np.sqrt(dx*dx + dy*dy))
    aspect = np.arctan2(-dy, dx)
    sh = (np.sin(alt) * np.cos(slope)
        + np.cos(alt) * np.sin(slope) * np.cos(az - aspect))
    sh = np.clip(sh, 0, 1)
    # Power curve to deepen shadows while keeping highlights bright
    sh = sh ** 0.7
    return 0.25 + 0.75 * sh


# ═══════════════════════════════════════════════════════════════════════════════
#  Hex grid overlay lines
# ═══════════════════════════════════════════════════════════════════════════════

def hex_grid_lines(W, H, hex_r, n_cols, n_rows):
    """Flat-topped hex grid line segments — same origin as hex_centres."""
    col_step = hex_r * 1.5
    row_step = hex_r * np.sqrt(3)
    angles = np.arange(6) * np.pi / 3
    vx = hex_r * np.cos(angles)
    vy = hex_r * np.sin(angles)

    segs = []
    # Extend a bit beyond grid to fill edges
    for c in range(-1, n_cols + 2):
        for r in range(-1, n_rows + 2):
            cx = c * col_step
            cy = r * row_step
            if c % 2 == 1:
                cy += row_step / 2
            for i in range(6):
                segs.append(((cx + vx[i], cy + vy[i]),
                             (cx + vx[(i + 1) % 6], cy + vy[(i + 1) % 6])))
    return segs


# ═══════════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    seed = 12
    img_w, img_h = 1400, 1900        # portrait like reference
    hex_r = 58                         # hex outer radius in pixels (big hexes)
    noise_scale = 0.014                # noise frequency for detail texture

    print("Setting up hex grid…")
    col_step = hex_r * 1.5
    row_step = hex_r * np.sqrt(3)
    n_cols = int(img_w / col_step) + 2
    n_rows = int(img_h / row_step) + 2
    centres = hex_centres(n_cols, n_rows, hex_r)
    print(f"  Grid: {n_cols}×{n_rows} = {n_cols*n_rows} hexes")

    # Pick hill hexes
    print("Selecting hill hexes…")
    hills = pick_hill_hexes(n_cols, n_rows, seed=seed,
                            n_clusters=3, cluster_grow=2,
                            n_isolated=4)
    print(f"  {len(hills)} hill hexes selected")

    ng = Noise(seed=seed)

    # Build heightmap
    print("Building heightmap…")
    hmap = build_heightmap(ng, img_w, img_h, centres, hills, hex_r, noise_scale)

    # Colorize
    img = colorize(ng, hmap, img_w, img_h, noise_scale)

    # Hillshade — strong relief shading
    shade = hillshade(hmap, azimuth_deg=315, altitude_deg=25, z_factor=30.0)
    for c in range(3):
        img[:, :, c] *= shade
    # Subtle mauve tint in deep shadows (matching reference aesthetic)
    shadow_shift = np.clip(1.0 - shade, 0, 1) ** 2 * 0.10
    img[:, :, 0] += shadow_shift * 0.5
    img[:, :, 2] += shadow_shift * 0.3
    img = np.clip(img, 0, 1)

    # Render
    print("Rendering…")
    dpi = 150
    fig, ax = plt.subplots(figsize=(img_w / dpi, img_h / dpi), dpi=dpi)
    ax.imshow(img, origin="upper", extent=[0, img_w, img_h, 0],
              interpolation="bilinear")

    # Hex grid overlay — thin dark grey, 70% opaque (30% transparent)
    segs = hex_grid_lines(img_w, img_h, hex_r, n_cols, n_rows)
    lc = LineCollection(segs, colors=(0.30, 0.22, 0.15, 0.65),
                        linewidths=0.7)
    ax.add_collection(lc)

    ax.set_xlim(0, img_w)
    ax.set_ylim(img_h, 0)
    ax.set_axis_off()
    fig.patch.set_facecolor("#111")
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)

    out = "hill_hexmap.png"
    plt.savefig(out, dpi=dpi, bbox_inches="tight", pad_inches=0,
                facecolor=fig.get_facecolor())
    print(f"Saved {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
