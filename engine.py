import math
import random
import colorsys
import numpy as np
import pygame

NICKNAME = "Nam3Surnam3"
NICK_FONT_SIZE = 32
NICK_TRACKING = 5

CHARS = ".,:;-=+*x#$%&@"
MICRO_CHARS = ".,:*+#"
DECODE_CHARS = "#$%*+=01x/@"
HUE_STEPS = 64


def make_gradient(stops):
    def fn(h):
        h = h % 1.0
        for i in range(len(stops) - 1):
            p0, c0 = stops[i]
            p1, c1 = stops[i + 1]
            if p0 <= h <= p1:
                t = (h - p0) / max(p1 - p0, 1e-6)
                return (
                    c0[0] + (c1[0] - c0[0]) * t,
                    c0[1] + (c1[1] - c0[1]) * t,
                    c0[2] + (c1[2] - c0[2]) * t,
                )
        return stops[-1][1]

    return fn


BUILTIN_PALETTES = {
    "rainbow": lambda h: colorsys.hsv_to_rgb(h % 1.0, 0.86, 1.0),
    "cyber": lambda h: colorsys.hsv_to_rgb(0.52 + 0.36 * (0.5 + 0.5 * math.sin(h * math.tau)), 0.90, 1.0),
    "plasma": lambda h: colorsys.hsv_to_rgb((0.76 + 0.34 * (h % 1.0)) % 1.0, 0.92, 1.0),
    "matrix": lambda h: colorsys.hsv_to_rgb(0.33 + 0.06 * math.sin(h * math.tau), 0.88, 1.0),
}


def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def smootherstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-8), 0.0, 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def rotate_xyz(x, y, z, ax=0.0, ay=0.0, az=0.0):
    if ax:
        ca, sa = math.cos(ax), math.sin(ax)
        y, z = y * ca - z * sa, y * sa + z * ca
    if ay:
        ca, sa = math.cos(ay), math.sin(ay)
        x, z = x * ca + z * sa, -x * sa + z * ca
    if az:
        ca, sa = math.cos(az), math.sin(az)
        x, y = x * ca - y * sa, x * sa + y * ca
    return x, y, z


def _build_micro_glyphs(font, palette_fn):
    glyphs = []
    n_chars = len(MICRO_CHARS)
    for h_idx in range(HUE_STEPS):
        r, g, b = palette_fn(h_idx / HUE_STEPS)
        row = []
        for b_idx in range(n_chars):
            t = b_idx / (n_chars - 1)
            lum = 0.25 + 0.75 * t
            hot = max(0.0, (t - 0.72) / 0.28) * 0.35
            color = (
                int(np.clip((r * lum + hot) * 255, 0, 255)),
                int(np.clip((g * lum + hot) * 255, 0, 255)),
                int(np.clip((b * lum + hot) * 255, 0, 255)),
            )
            row.append(font.render(MICRO_CHARS[b_idx], True, color))
        glyphs.append(row)
    return glyphs


class NicknameIntro:
    def __init__(self, text, width, height, fov=660.0, viewer_dist=5.0, font_size=NICK_FONT_SIZE, tracking=NICK_TRACKING):
        self.text = text or "Nam3Surnam3"
        self.width = width
        self.height = height
        self.font = pygame.font.SysFont("consolas,couriernew,dejavusansmono,monospace", font_size, bold=True)
        self.micro_font = pygame.font.SysFont("consolas,couriernew,monospace", 10, bold=True)

        rng = np.random.default_rng(108)
        n_chars = len(self.text)

        char_sizes = [self.font.size(ch) for ch in self.text]
        total_w = sum(w for w, _ in char_sizes) + tracking * max(0, n_chars - 1)
        max_h = max(h for _, h in char_sizes)

        cur_x = (width - total_w) * 0.5
        top_y = (height - max_h) * 0.5

        self.chars = []
        tx_list, ty_list, xfrac_list = [], [], []

        for i, ch in enumerate(self.text):
            cw, ch_h = char_sizes[i]
            x_frac = i / max(1, n_chars - 1)
            self.chars.append({
                "ch": ch,
                "x": int(cur_x),
                "y": int(top_y + (max_h - ch_h) * 0.5),
                "x_frac": x_frac,
                "delay": x_frac * 0.18,
                "out_start": 1.38 + x_frac * 0.22,
            })

            if ch.strip():
                mask_surf = self.font.render(ch, True, (255, 255, 255), (0, 0, 0))
                arr = pygame.surfarray.array3d(mask_surf)[:, :, 0]
                px, py = np.nonzero(arr > 110)
                if len(px) > 0:
                    if len(px) > 75:
                        sel = rng.choice(len(px), 75, replace=False)
                        px, py = px[sel], py[sel]
                    tx_list.append(cur_x + px)
                    ty_list.append(top_y + (max_h - ch_h) * 0.5 + py)
                    xfrac_list.append(np.full(len(px), x_frac, dtype=np.float32))

            cur_x += cw + tracking

        if tx_list:
            self.tx = np.concatenate(tx_list).astype(np.float32)
            self.ty = np.concatenate(ty_list).astype(np.float32)
            self.xfrac = np.concatenate(xfrac_list).astype(np.float32)
        else:
            self.tx = np.array([width * 0.5], dtype=np.float32)
            self.ty = np.array([height * 0.5], dtype=np.float32)
            self.xfrac = np.array([0.5], dtype=np.float32)

        order_x = np.argsort(self.tx)
        sx_sorted = self.tx[order_x]
        sy_sorted = self.ty[order_x]
        self.world_x = ((sx_sorted - width * 0.5) * (viewer_dist / max(fov, 1.0))).astype(np.float32)
        self.world_y = (-(sy_sorted - height * 0.5) * (viewer_dist / max(fov, 1.0))).astype(np.float32)

        n_pts = len(self.tx)
        ang = rng.uniform(0, math.tau, n_pts)
        dist = rng.uniform(55.0, 175.0, n_pts)
        self.sx = (self.tx + np.cos(ang) * dist).astype(np.float32)
        self.sy = (self.ty + np.sin(ang) * dist * 0.60).astype(np.float32)

        dx_c = self.tx - width * 0.5
        dy_c = self.ty - height * 0.5
        d_len = np.sqrt(dx_c * dx_c + dy_c * dy_c) + 1e-4
        self.vx = (dx_c / d_len * rng.uniform(0.35, 1.15, n_pts) + rng.normal(0.0, 0.35, n_pts)).astype(np.float32)
        self.vy = (dy_c / d_len * rng.uniform(0.35, 1.15, n_pts) + rng.normal(0.0, 0.55, n_pts)).astype(np.float32)
        self.phase = rng.uniform(0, math.tau, n_pts).astype(np.float32)
        self.p_delay = (self.xfrac * 0.18 + rng.uniform(0.0, 0.06, n_pts)).astype(np.float32)
        self.p_out = (1.38 + self.xfrac * 0.22 + rng.uniform(-0.03, 0.05, n_pts)).astype(np.float32)

        m = 42
        self.amb_ang = rng.uniform(0, math.tau, m).astype(np.float32)
        self.amb_rx = rng.uniform(total_w * 0.58, total_w * 0.88, m).astype(np.float32)
        self.amb_ry = rng.uniform(max_h * 1.10, max_h * 1.95, m).astype(np.float32)
        self.amb_phase = rng.uniform(0, math.tau, m).astype(np.float32)

    def render(self, surf, t, duration, palette_fn, micro_glyphs, hue_range=(0.0, 1.0)):
        if t > duration:
            return False

        surf.fill((0, 0, 0))
        h0, h1 = hue_range
        n_micro = len(MICRO_CHARS)
        blits = []

        sheen_pos = (t - 0.62) * 1.85
        for i, item in enumerate(self.chars):
            if not item["ch"].strip():
                continue

            d_i = item["delay"]
            o_i = item["out_start"]

            fade_in = float(smootherstep(d_i + 0.15, d_i + 0.35, t))
            fade_out = 1.0 - float(smootherstep(o_i - 0.02, o_i + 0.28, t))
            alpha = fade_in * fade_out
            if alpha <= 0.02:
                continue

            if t < d_i + 0.36:
                ch_draw = DECODE_CHARS[int(t * 28 + i * 7) % len(DECODE_CHARS)]
            else:
                ch_draw = item["ch"]

            h = (h0 + (h1 - h0) * item["x_frac"]) % 1.0
            r, g, b = palette_fn(h)
            sheen = math.exp(-((item["x_frac"] - sheen_pos) ** 2) / 0.028) if 0.55 < t < 1.38 else 0.0

            cr = int(np.clip((r * 0.88 + 0.14 + sheen * 0.58) * alpha * 255, 0, 255))
            cg = int(np.clip((g * 0.88 + 0.14 + sheen * 0.58) * alpha * 255, 0, 255))
            cb = int(np.clip((b * 0.88 + 0.14 + sheen * 0.58) * alpha * 255, 0, 255))

            glyph = self.font.render(ch_draw, True, (cr, cg, cb))
            surf.blit(glyph, (item["x"], item["y"]))

        if len(self.tx) and t < 0.72:
            asm = smootherstep(self.p_delay, self.p_delay + 0.36, t)
            fade = smootherstep(0.0, 0.14, t) * (1.0 - smootherstep(self.p_delay + 0.24, self.p_delay + 0.42, t))
            active = fade > 0.05
            if np.any(active):
                a_asm = asm[active]
                px = self.sx[active] + (self.tx[active] - self.sx[active]) * a_asm
                py = self.sy[active] + (self.ty[active] - self.sy[active]) * a_asm
                ph = ((h0 + (h1 - h0) * self.xfrac[active]) % 1.0) * HUE_STEPS
                pb = fade[active] * (n_micro - 1)

                for x_p, y_p, h_i, b_i in zip(
                    px.astype(np.int32).tolist(),
                    py.astype(np.int32).tolist(),
                    (ph.astype(np.int16) % HUE_STEPS).tolist(),
                    np.clip(pb.astype(np.int16), 0, n_micro - 1).tolist(),
                ):
                    if 0 <= x_p < self.width - 10 and 0 <= y_p < self.height - 10:
                        blits.append((micro_glyphs[h_i][b_i], (x_p, y_p)))

        if len(self.tx) and t > 1.34:
            out_p = smootherstep(self.p_out, self.p_out + 0.72, t)
            sh_in = smootherstep(self.p_out - 0.03, self.p_out + 0.10, t)
            twinkle = 0.32 + 0.68 * (0.5 + 0.5 * np.sin(t * 26.0 + self.phase))
            fade = sh_in * (1.0 - out_p) * twinkle
            active = fade > 0.05
            if np.any(active):
                d2 = out_p[active] ** 1.25
                px = self.tx[active] + self.vx[active] * d2 * 92.0 + np.sin(t * 7.5 + self.phase[active]) * d2 * 9.0
                py = self.ty[active] + self.vy[active] * d2 * 82.0
                ph = ((h0 + (h1 - h0) * self.xfrac[active]) % 1.0) * HUE_STEPS
                pb = fade[active] * (n_micro - 1)

                for x_p, y_p, h_i, b_i in zip(
                    px.astype(np.int32).tolist(),
                    py.astype(np.int32).tolist(),
                    (ph.astype(np.int16) % HUE_STEPS).tolist(),
                    np.clip(pb.astype(np.int16), 0, n_micro - 1).tolist(),
                ):
                    if 0 <= x_p < self.width - 10 and 0 <= y_p < self.height - 10:
                        blits.append((micro_glyphs[h_i][b_i], (x_p, y_p)))

        amb_fade = float(smootherstep(0.10, 0.45, t)) * (1.0 - float(smootherstep(duration - 0.55, duration, t)))
        if amb_fade > 0.03:
            ang = self.amb_ang + t * 0.35
            ax = self.width * 0.5 + self.amb_rx * np.cos(ang)
            ay = self.height * 0.5 + self.amb_ry * np.sin(ang)
            tw = amb_fade * (0.18 + 0.52 * (0.5 + 0.5 * np.sin(t * 11.0 + self.amb_phase)))
            ah = ((h0 + (h1 - h0) * ((self.amb_ang / math.tau + t * 0.12) % 1.0)) % 1.0) * HUE_STEPS
            for x_p, y_p, h_i, b_i in zip(
                ax.astype(np.int32).tolist(),
                ay.astype(np.int32).tolist(),
                (ah.astype(np.int16) % HUE_STEPS).tolist(),
                np.clip((tw * (n_micro - 1)).astype(np.int16), 0, n_micro - 1).tolist(),
            ):
                if 0 <= x_p < self.width - 10 and 0 <= y_p < self.height - 10:
                    blits.append((micro_glyphs[h_i][b_i], (x_p, y_p)))

        if blits:
            surf.blits(blits)
        return True


def _build_glyphs(font, palette_fn):
    glyphs = []
    n_chars = len(CHARS)
    for h_idx in range(HUE_STEPS):
        r, g, b = palette_fn(h_idx / HUE_STEPS)
        row = []
        for b_idx in range(n_chars):
            t = b_idx / (n_chars - 1)
            lum = 0.18 + 0.82 * (t ** 0.88)
            hot = max(0.0, (t - 0.78) / 0.22) * 0.36
            color = (
                int(np.clip((r * lum + hot) * 255, 0, 255)),
                int(np.clip((g * lum + hot) * 255, 0, 255)),
                int(np.clip((b * lum + hot) * 255, 0, 255)),
            )
            row.append(font.render(CHARS[b_idx], True, color))
        glyphs.append(row)
    return glyphs


def _get_text_glyph(cache, font, ch, h_idx, b_idx, n_chars, palette_fn):
    # Полная градация яркости без ступенек — 3D-свет на буквах выглядит бархатно и чётко
    hq = h_idx >> 1
    key = (ch, hq, b_idx)
    surf = cache.get(key)
    if surf is None:
        r, g, b = palette_fn((hq * 2) / HUE_STEPS)
        t = b_idx / max(1, n_chars - 1)
        lum = 0.26 + 0.74 * (t ** 0.78)
        hot = max(0.0, (t - 0.76) / 0.24) * 0.44
        color = (
            int(np.clip((r * lum + hot) * 255, 0, 255)),
            int(np.clip((g * lum + hot) * 255, 0, 255)),
            int(np.clip((b * lum + hot) * 255, 0, 255)),
        )
        surf = font.render(ch, True, color)
        cache[key] = surf
    return surf


def run_scene(
    title,
    get_points,
    palette=None,
    intro_hue_range=(0.0, 1.0),
    text_grid_fn=None,
    bloom_levels=None,
    width=960,
    height=900,
    font_size=10,
    fov=660.0,
    viewer_dist=5.0,
    depth_span=2.35,
    fps=60,
    intro_duration=2.25,
    emerge_duration=1.10,
    scene_appear_dur=2.9,
    outro_start=14.0,
    outro_duration=3.2,
):
    pygame.init()
    pygame.display.set_caption(title)
    screen = pygame.display.set_mode((width, height))
    canvas = pygame.Surface((width, height)).convert()
    intro_surf = pygame.Surface((width, height)).convert()
    clock = pygame.time.Clock()

    font = pygame.font.SysFont("consolas,couriernew,monospace", font_size, bold=True)
    cell_w, cell_h = font.size("@")
    cell_w, cell_h = max(5, cell_w), max(9, cell_h)
    cols, rows = width // cell_w, height // cell_h

    intro = NicknameIntro(NICKNAME, width, height, fov=fov, viewer_dist=viewer_dist)
    nick_wx, nick_wy = intro.world_x, intro.world_y
    n_nick = len(nick_wx)

    palette_list = []
    if palette is not None:
        palette_list.append(palette)
    palette_list.extend(BUILTIN_PALETTES.values())

    palette_idx = 0
    glyphs = _build_glyphs(font, palette_list[palette_idx])
    micro_glyphs = _build_micro_glyphs(intro.micro_font, palette_list[palette_idx])
    text_cache = {}
    n_chars = len(CHARS)

    grid_b = np.full((rows, cols), -1, dtype=np.int16)
    grid_h = np.zeros((rows, cols), dtype=np.int16)
    grid_m = np.zeros((rows, cols), dtype=np.int8)

    stars = [
        (
            random.randint(0, width - 1),
            random.randint(0, height - 1),
            random.uniform(0, math.tau),
            random.choice([1, 1, 1, 2]),
        )
        for _ in range(115)
    ]

    t = 0.0
    manual_outro_at = None
    paused = False
    running = True

    while running:
        dt = clock.tick(fps) / 1000.0
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    t = 0.0
                    manual_outro_at = None
                elif event.key == pygame.K_o:
                    if manual_outro_at is None:
                        manual_outro_at = t
                elif event.key == pygame.K_c:
                    palette_idx = (palette_idx + 1) % len(palette_list)
                    glyphs = _build_glyphs(font, palette_list[palette_idx])
                    micro_glyphs = _build_micro_glyphs(intro.micro_font, palette_list[palette_idx])
                    text_cache.clear()

        if not paused:
            t += dt

        screen.fill((2, 2, 6))
        for sx_s, sy_s, phase, rad in stars:
            tw = int(36 + 28 * math.sin(t * 1.7 + phase))
            c = (tw, tw, min(255, int(tw * 1.28)))
            if rad == 1:
                screen.set_at((sx_s, sy_s), c)
            else:
                pygame.draw.circle(screen, c, (sx_s, sy_s), 1)

        scene_offset = max(0.0, intro_duration - 0.85)
        if t >= scene_offset:
            scene_t = t - scene_offset
            appear_prog = min(1.0, scene_t / max(0.1, scene_appear_dur))

            o_trigger = manual_outro_at if manual_outro_at is not None else outro_start
            outro_prog = min(1.0, (t - o_trigger) / max(0.1, outro_duration)) if t >= o_trigger else 0.0

            if outro_prog < 1.0:
                res = get_points(scene_t, appear_prog, outro_prog)
                if len(res) == 6:
                    x, y, z, hue, alpha, mode = res
                elif len(res) == 5:
                    x, y, z, hue, alpha = res
                    mode = np.zeros_like(x, dtype=np.int8)
                else:
                    x, y, z, hue = res
                    alpha = np.ones_like(x)
                    mode = np.zeros_like(x, dtype=np.int8)

                canvas.fill((0, 0, 0))
                if len(x):
                    # Ультра-плавный квинтический морфинг из координат букв Nam3Surnam3 в новую сцену
                    if scene_t < emerge_duration and n_nick > 0:
                        m = float(smootherstep(0.0, emerge_duration, scene_t))
                        nx_norm = np.clip((x + 2.2) / 4.4, 0.0, 0.9999)
                        a_idx = (nx_norm * (n_nick - 1)).astype(np.int32)
                        swirl = (1.0 - m) * m * 0.36
                        x = nick_wx[a_idx] + (x - nick_wx[a_idx]) * m + swirl * np.cos(nx_norm * math.tau * 2.0)
                        y = nick_wy[a_idx] + (y - nick_wy[a_idx]) * m + swirl * np.sin(nx_norm * math.tau * 2.0)
                        z = z * m
                        alpha = alpha * float(smootherstep(0.0, 0.28, scene_t))
                        if scene_t < emerge_duration * 0.42:
                            mode = np.zeros_like(mode)

                    z_cam = z + viewer_dist
                    mask = (z_cam > 0.6) & (alpha > 0.025)
                    x, y, z_cam, hue, alpha, mode = (
                        x[mask], y[mask], z_cam[mask], hue[mask], alpha[mask], mode[mask]
                    )

                    inv_z = fov / z_cam
                    col = ((x * inv_z + width * 0.5) // cell_w).astype(np.int32)
                    row = ((-y * inv_z + height * 0.5) // cell_h).astype(np.int32)

                    in_bounds = (col >= 0) & (col < cols) & (row >= 0) & (row < rows)
                    col = col[in_bounds]
                    row = row[in_bounds]
                    z_cam = z_cam[in_bounds]
                    hue = hue[in_bounds]
                    alpha = alpha[in_bounds]
                    mode = mode[in_bounds]

                    z_lo = viewer_dist - depth_span
                    z_hi = viewer_dist + depth_span
                    depth_bright = np.clip((z_hi - z_cam) / (z_hi - z_lo), 0.16, 1.0)
                    bright = np.clip(depth_bright * alpha, 0.0, 1.0)

                    order = np.argsort(-z_cam)
                    row = row[order]
                    col = col[order]
                    b_idx = np.clip((bright[order] * (n_chars - 1)).astype(np.int16), 0, n_chars - 1)
                    h_idx = ((hue[order] % 1.0) * HUE_STEPS).astype(np.int16) % HUE_STEPS
                    m_ord = mode[order]

                    grid_b.fill(-1)
                    grid_b[row, col] = b_idx
                    grid_h[row, col] = h_idx
                    grid_m[row, col] = m_ord

                    ys, xs = np.nonzero(grid_b >= 0)

                    if text_grid_fn is not None:
                        text_rows = text_grid_fn(rows, cols, scene_t, appear_prog, outro_prog)
                        cur_pal = palette_list[palette_idx]
                        blits = []
                        for r_i, c_i, h_v, b_v, m_v in zip(
                            ys.tolist(),
                            xs.tolist(),
                            grid_h[ys, xs].tolist(),
                            grid_b[ys, xs].tolist(),
                            grid_m[ys, xs].tolist(),
                        ):
                            if m_v == 1:
                                ch = text_rows[r_i][c_i]
                                if ch != " ":
                                    g_surf = _get_text_glyph(text_cache, font, ch, h_v, b_v, n_chars, cur_pal)
                                    blits.append((g_surf, (c_i * cell_w, r_i * cell_h)))
                            else:
                                blits.append((glyphs[h_v][b_v], (c_i * cell_w, r_i * cell_h)))
                    else:
                        blits = [
                            (glyphs[h][b], (x_px, y_px))
                            for h, b, x_px, y_px in zip(
                                grid_h[ys, xs].tolist(),
                                grid_b[ys, xs].tolist(),
                                (xs * cell_w).tolist(),
                                (ys * cell_h).tolist(),
                            )
                        ]

                    if blits:
                        canvas.blits(blits)

                if bloom_levels is not None:
                    g1_k, g2_k, g3_k = bloom_levels
                elif text_grid_fn is not None:
                    # Деликатный ближний ореол + глубокая атмосфера — текст остаётся бритвенно чётким
                    g1_k, g2_k, g3_k = 92, 74, 52
                else:
                    g1_k, g2_k, g3_k = 165, 110, 60

                # Сначала мягкое атмосферное свечение, поверх — бритвенно чёткие буквы/символы
                glow_1 = pygame.transform.smoothscale(canvas, (width // 4, height // 4))
                glow_1_up = pygame.transform.smoothscale(glow_1, (width, height))
                glow_1_up.fill((g1_k, g1_k, g1_k), special_flags=pygame.BLEND_RGB_MULT)
                screen.blit(glow_1_up, (0, 0), special_flags=pygame.BLEND_RGB_ADD)

                glow_2 = pygame.transform.smoothscale(glow_1, (width // 10, height // 10))
                glow_2_up = pygame.transform.smoothscale(glow_2, (width, height))
                glow_2_up.fill((g2_k, g2_k, g2_k), special_flags=pygame.BLEND_RGB_MULT)
                screen.blit(glow_2_up, (0, 0), special_flags=pygame.BLEND_RGB_ADD)

                glow_3 = pygame.transform.smoothscale(glow_2, (width // 22, height // 22))
                glow_3_up = pygame.transform.smoothscale(glow_3, (width, height))
                glow_3_up.fill((g3_k, g3_k, g3_k), special_flags=pygame.BLEND_RGB_MULT)
                screen.blit(glow_3_up, (0, 0), special_flags=pygame.BLEND_RGB_ADD)

                screen.blit(canvas, (0, 0), special_flags=pygame.BLEND_RGB_ADD)

        if t <= intro_duration:
            if intro.render(intro_surf, t, intro_duration, palette_list[palette_idx], micro_glyphs, intro_hue_range):
                i_glow = pygame.transform.smoothscale(intro_surf, (width // 3, height // 3))
                i_glow_up = pygame.transform.smoothscale(i_glow, (width, height))
                i_glow_up.fill((58, 58, 58), special_flags=pygame.BLEND_RGB_MULT)
                screen.blit(i_glow_up, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
                screen.blit(intro_surf, (0, 0), special_flags=pygame.BLEND_RGB_ADD)

        pygame.display.flip()

    pygame.quit()