import ctypes
import io
import multiprocessing as mp
import os
import time
import tkinter as tk
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

DW, DH = 720, 874
FPS, TOTAL = 30, 330
PLAY_FPS = 60
LENGTH = 447
COUNT = LENGTH * PLAY_FPS // FPS
HZ, SX, SY, SR = 534, 306, 459, 71
NAVY = (38, 24, 74)
RISE = [(88, 618), (96, 573), (102, 538), (110, 506), (126, SY)]


def key(n, pts):
    return float(np.interp(n, *zip(*pts)))


def ease(n, a, b):
    p = min(1.0, max(0.0, (n - a) / (b - a)))
    return p * p * (3 - 2 * p)


def load_font(size):
    for name in ("consolab.ttf", "DejaVuSansMono-Bold.ttf", "courbd.ttf", "Menlo.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def img8(a):
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def over(img, mask, color, alpha=1.0):
    m = (mask * alpha)[..., None]
    return img * (1 - m) + np.asarray(color, np.float32) * m


def ink(out, colour, mask):
    box = mask.getbbox()
    if box:
        out.paste(colour, box, mask.crop(box))


class Scene:
    def __init__(self, scale):
        self.s = scale
        self.W, self.H = int(DW * scale), int(DH * scale)
        self.lw, self.lh = 240, 291
        x = (np.arange(self.lw) + 0.5) * DW / self.lw
        y = (np.arange(self.lh) + 0.5) * DH / self.lh
        self.X, self.Y = (a.astype(np.float32) for a in np.meshgrid(x, y))
        self.sea = self.Y >= HZ
        rng = np.random.default_rng(4)

        def noise(cw, ch):
            a = (rng.random((DH // ch + 2, 2 * DW // cw + 2)) * 255).astype(np.uint8)
            im = Image.fromarray(a).resize((self.lw * 2, self.lh), Image.BICUBIC)
            return np.asarray(im, np.float32) / 255

        self.n1, self.n2 = noise(70, 42), noise(24, 16)
        self.w1, self.w2 = noise(70, 8), noise(26, 5)

        shape = np.full_like(self.X, -1.0)
        for cx, cy, rx, ry in [(130, 180, 160, 80), (245, 205, 110, 50), (40, 215, 110, 55),
                               (625, 100, 180, 100), (520, 180, 140, 65), (710, 70, 120, 80),
                               (100, 375, 180, 30), (610, 385, 200, 30), (340, 55, 90, 25)]:
            shape = np.maximum(shape, 1 - ((self.X - cx) / rx) ** 2 - ((self.Y - cy) / ry) ** 2)
        self.shape = shape

        self.dusk_c = self.gradient([(0, (60, 18, 56)), (120, (168, 50, 92)),
                                     (240, (226, 64, 80)), (380, (240, 105, 70)),
                                     (534, (255, 188, 84)), (650, (216, 76, 76)),
                                     (874, (110, 34, 56))])
        self.night_c = self.gradient([(0, (0, 0, 0)), (420, (0, 0, 0)), (528, (62, 50, 96)),
                                      (542, (158, 144, 225)), (660, (84, 70, 132)),
                                      (874, (14, 10, 34))])
        self.day_c = self.gradient([(0, (52, 112, 192)), (250, (168, 190, 224)),
                                    (360, (224, 170, 188)), (500, (244, 172, 102)),
                                    (580, (208, 152, 148)), (730, (116, 150, 194)),
                                    (874, (146, 160, 192))])

        self.cell = (max(7, round(9 * scale)), max(10, round(12 * scale)))
        self.chars = " .:-=+*~@"
        self.tiles = self.make_tiles(self.chars, *self.cell, 1.2)
        self.cols = self.W // self.cell[0] + 1
        self.rows = self.H // self.cell[1] + 1
        cy = (np.arange(self.rows) + 0.5) * self.cell[1] / scale
        self.cell_sea = (cy >= HZ)[:, None]
        small = (max(5, round(6 * scale)), max(8, round(10 * scale)))
        sky_words = self.word_mask(":.", small)
        sea_words = self.word_mask("~-", small)
        hz = int(HZ * scale)
        sky_words[hz:] = sea_words[hz:]
        self.words = Image.fromarray((sky_words * 0.34).astype(np.uint8))
        year_cell = (max(5, round(7 * scale)), max(7, round(9 * scale)))
        self.years = {y: self.word_mask(y, year_cell) for y in ("2026", "2027")}
        self.ats = self.word_mask("@", (max(6, round(8 * scale)), max(7, round(9 * scale))))

        self.jitter = np.kron(rng.random((self.H // 10 + 1, self.W // 7 + 1)),
                              np.ones((10, 7)))[:self.H, :self.W].astype(np.float32)
        self.PX, self.PY = np.meshgrid(np.arange(self.W, dtype=np.float32) / scale,
                                       np.arange(self.H, dtype=np.float32) / scale)
        self.dist = np.hypot(self.PX - SX, self.PY - SY)
        self.stars = [(rng.uniform(5, DW - 5), rng.uniform(5, 480), rng.random(),
                       rng.uniform(0, 6.3)) for _ in range(170)]
        self.happy = self.make_happy()
        self.digits = lru_cache(maxsize=64)(self._digits)
        self.people = lru_cache(maxsize=128)(self._people)

    def gradient(self, stops):
        ys, cols = zip(*stops)
        return np.stack([np.interp(self.Y, ys, c) for c in zip(*cols)], -1).astype(np.float32)

    def make_tiles(self, chars, cw, ch, zoom):
        font = load_font(int(ch * zoom))
        tiles = []
        for c in chars:
            im = Image.new("L", (cw, ch), 0)
            ImageDraw.Draw(im).text((cw / 2, ch / 2), c, 255, font=font, anchor="mm")
            tiles.append(np.asarray(im))
        return np.stack(tiles)

    def compose(self, tiles, grid):
        r, c, h, w = *grid.shape, *tiles.shape[1:]
        return tiles[grid].transpose(0, 2, 1, 3).reshape(r * h, c * w)[:self.H, :self.W]

    def word_mask(self, word, cell):
        chars = sorted(set(word))
        tiles = self.make_tiles(chars, *cell, 1.1)
        cols, rows = self.W // cell[0] + 1, self.H // cell[1] + 1
        grid = np.array([[chars.index(word[(c + 3 * r) % len(word)]) for c in range(cols)]
                         for r in range(rows)])
        return self.compose(tiles, grid).astype(np.float32)

    def canvas(self, sc):
        im = Image.new("L", (self.W * sc, self.H * sc), 0)
        return im, ImageDraw.Draw(im), self.s * sc

    def finish(self, im):
        return im.resize((self.W, self.H), Image.LANCZOS)

    def full(self, low):
        return img8(low).resize((self.W, self.H), Image.BILINEAR)

    def sun_box(self, cy):
        def span(a, b, limit):
            lo = min(max(int(a * self.s), 0), limit - 1)
            return slice(lo, max(min(int(b * self.s) + 1, limit), lo + 1))
        ys = span(cy - SR - 8, cy + SR + 8, self.H)
        xs = span(SX - SR - 8, SX + SR + 8, self.W)
        return ys, xs, self.PX[ys, xs], self.PY[ys, xs]

    def _digits(self, erase, draw):
        im, d, k = self.canvas(2)

        def stroke(pen, pts):
            q = [(a * k, b * k) for a, b in pts]
            r = 12.5 * k
            pen.line(q, fill=255, width=int(2 * r), joint="curve")
            for px, py in q:
                pen.ellipse([px - r, py - r, px + r, py + r], fill=255)

        def bez(*p):
            t = np.linspace(0, 1, 30)[:, None]
            p = np.array(p, float)
            v = ((1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1]
                 + 3 * (1 - t) * t ** 2 * p[2] + t ** 3 * p[3])
            return [tuple(a) for a in v]

        def two(x):
            stroke(d, [(x + a, 389 + b) for a, b in
                       bez((16, 40), (16, 4), (87, 2), (87, 43))
                       + bez((87, 43), (87, 70), (50, 96), (15, 132))[1:] + [(88, 132)]])

        two(125)
        two(399)
        if erase < 556:
            six, sd = Image.new("L", im.size, 0), None
            sd = ImageDraw.Draw(six)
            stroke(sd, [(508 + a, 389 + b) for a, b in
                        bez((74, 13), (36, 40), (15, 70), (15, 102))])
            stroke(sd, [(508 + a, 389 + b) for a, b in
                        bez((15, 99), (15, 144), (88, 144), (88, 99))
                        + bez((88, 99), (88, 58), (15, 58), (15, 99))])
            sd.rectangle([0, 0, six.width, erase * k], fill=0)
            im.paste(255, (0, 0), six)
        if draw > 389:
            seven = Image.new("L", im.size, 0)
            stroke(ImageDraw.Draw(seven), [(515, 402), (598, 402), (545, 521)])
            ImageDraw.Draw(seven).rectangle([0, draw * k, seven.width, seven.height], fill=0)
            im.paste(255, (0, 0), seven)
        mask = self.finish(im)
        a = np.asarray(mask)
        wide = a.copy()
        t = max(2, round(5 * self.s))
        for dx, dy in [(t, 0), (-t, 0), (0, t), (0, -t), (t, t), (-t, -t), (t, -t), (-t, t)]:
            wide = np.maximum(wide, np.roll(np.roll(a, dx, 1), dy, 0))
        return mask, Image.fromarray(wide)

    def _people(self, lean):
        im, d, k = self.canvas(2)

        def box(*v):
            return [a * k for a in v]

        def ground(x):
            return 806 + 34 * ((x - 340) / 420) ** 2 + 3 * np.sin(x / 47)

        d.polygon([(x * k, ground(x) * k) for x in range(0, 731, 6)]
                  + [(730 * k, 874 * k), (0, 874 * k)], fill=255)
        rng = np.random.default_rng(9)
        for x in range(0, 720, 3):
            y = ground(x)
            d.line(box(x, y + 3, x + rng.uniform(-3, 3), y - rng.uniform(3, 12)),
                   fill=255, width=max(1, int(1.4 * k)))
        d.ellipse(box(271, 710, 298, 741), fill=255)
        d.polygon(box(279, 736, 290, 736, 290, 745, 279, 745), fill=255)
        d.rounded_rectangle(box(260, 742, 309, 815), radius=20 * k, fill=255)
        hx, hy = 335 - 17 * lean, 730 + 2 * lean
        d.ellipse(box(hx - 13, hy - 13, hx + 13, hy + 14), fill=255)
        d.ellipse(box(hx - 2, hy - 18, hx + 14, hy - 4), fill=255)
        d.polygon(box(hx - 8, hy + 8, hx + 8, hy + 8, 352, 758, 316, 758), fill=255)
        d.rounded_rectangle(box(311, 750, 357, 815), radius=19 * k, fill=255)
        return self.finish(im)

    def make_happy(self):
        font = load_font(120)
        box = font.getbbox("HAPPY NEW YEAR")
        im = Image.new("L", (box[2] - box[0], box[3] - box[1]), 0)
        ImageDraw.Draw(im).text((-box[0], -box[1]), "HAPPY NEW YEAR", 255, font=font)
        im = im.resize((int(472 * self.s), int(40 * self.s)), Image.LANCZOS)
        full = Image.new("L", (self.W, self.H), 0)
        full.paste(im, (int(124 * self.s), int(246 * self.s)))
        return full

    def reflect(self, mask, n):
        a = np.asarray(mask)
        out = np.zeros_like(a)
        hz = int(HZ * self.s)
        for i in range(int(95 * self.s)):
            y, src = hz + i, hz - i - 1
            if y >= self.H or src < 0:
                break
            shift = int(round(np.sin(i / self.s * 0.55 + n * 0.25) * i * 0.09))
            out[y] = np.roll(a[src], shift) * (1 - i / (95 * self.s))
        return Image.fromarray(out)

    def scroll(self, a, off):
        i = int(off)
        f = np.float32(off - i)
        return a[:, i:i + self.lw] * (1 - f) + a[:, i + 1:i + 1 + self.lw] * f

    def clouds(self, n):
        tex = self.scroll(self.n1, n * 0.08) * 0.75 + self.scroll(self.n2, n * 0.15) * 0.45
        return np.clip((self.shape + tex - 0.66) * 1.9, 0, 1) * ~self.sea

    def water(self, n):
        return (self.scroll(self.w1, n * 0.45) + self.scroll(self.w2, 150 - n * 0.3)) / 2

    def column(self, n, base, grow):
        width = np.maximum(base + (self.Y - HZ) * grow, 10)
        return np.exp(-((self.X - SX - 12 * np.sin(self.Y / 12 + n / 8)) / width) ** 2)

    def morning(self, n, dig, outline, ppl):
        X, Y, sea = self.X, self.Y, self.sea
        img = over(self.day_c, self.clouds(self.t), (250, 228, 216), 0.96)
        cy = key(n, RISE)
        glow = np.exp(-((X - SX) / 140) ** 2 - ((Y - cy) / 105) ** 2) * ~sea
        img = over(img, glow, (255, 204, 118), 0.65)
        w = self.water(self.t)
        depth = np.clip((Y - HZ) / 80, 0, 1) * sea
        img = over(img, np.clip((w - 0.53) * 5, 0, 1) * depth, (244, 234, 236), 0.88)
        img = over(img, np.clip((0.46 - w) * 5, 0, 1) * depth, (84, 122, 170), 0.8)
        sparkle = np.clip((w - 0.42) * 4, 0, 1)
        img = over(img, self.column(self.t, 40, 0.28) * sparkle * sea, (255, 228, 152))
        out = self.full(img)

        ys, xs, px, py = self.sun_box(cy)
        m = np.clip((SR - np.hypot(px - SX, py - cy)) * self.s + 0.5, 0, 1) * (py < HZ)
        t = np.clip((py - (cy - SR)) / (2 * SR), 0, 1)
        colour = np.stack([255 + 0 * t, 244 - 66 * t, 216 - 122 * t], -1)
        out.paste(img8(colour), (xs.start, ys.start), img8(m * 255))

        out.paste((255, 255, 255), (0, 0), self.words)
        ink(out, NAVY, self.reflect(dig, self.t).point(lambda v: v * 0.65))
        ink(out, NAVY, dig)

        if 162 <= n <= 268:
            im, d, kk = self.canvas(2)
            lead = key(n, [(162, 750), (268, -170)])
            for i, (dx, dy) in enumerate([(0, 0), (40, 14), (75, -2), (102, 14), (142, 10)]):
                x, y = lead + dx, 325 + dy + 4 * np.sin(n / 15 + i)
                f = 6 * np.sin(self.t * 0.55 + i * 1.7)
                pts = [(x - 15, y - f), (x - 6, y - 2), (x, y + 2), (x + 6, y - 2), (x + 15, y - f)]
                d.line([(a * kk, b * kk) for a, b in pts], fill=255,
                       width=int(2.6 * kk), joint="curve")
            ink(out, (52, 40, 84), self.finish(im))

        ink(out, (24, 13, 54), ppl)
        return out

    def dusk(self, n, dig, outline, ppl):
        sea = self.sea
        if n < 84:
            night = ease(n, 20, 68)
            img = self.dusk_c * (1 - night) + self.night_c * night
            light, cloud_dark = 1 - night, 0.45 * (1 - night)
        elif n < 200:
            light, cloud_dark = ease(n, 84, 110), 0
            img = self.night_c * (1 - light) + self.day_c * 0.75 * light
        else:
            img, light, cloud_dark = self.dusk_c, 1, 0.45
        c = self.clouds(self.t)
        img = img * (1 - cloud_dark * c)[..., None]
        if 84 <= n < 200:
            img = over(img, c, (228, 218, 218), 0.7 * light)
        w = self.water(self.t)
        img = img * (1 + (w - 0.5) * 0.9 * sea)[..., None]
        img = over(img, self.column(self.t, 44, 0.26) * sea, (255, 204, 128), 0.9 * light)

        col = img8(img).resize((self.cols, self.rows), Image.BILINEAR)
        arr = np.asarray(col, np.float32)
        v = arr.max(-1)
        grid = np.digitize(v, [16, 55, 100, 145, 185, 225])
        rip = np.asarray(img8(w * 255).resize((self.cols, self.rows), Image.BILINEAR))
        water = np.array([self.chars.index(c) for c in ".-~="])[np.digitize(rip, [88, 115, 145])]
        grid = np.where(self.cell_sea & (v > 55), water, grid)
        mask = Image.fromarray(self.compose(self.tiles, grid))
        size = (self.cols * self.cell[0], self.rows * self.cell[1])
        fg = img8(arr * 1.3 + 8).resize(size, Image.NEAREST).crop((0, 0, self.W, self.H))
        bg = img8(arr * 0.13).resize(size, Image.NEAREST).crop((0, 0, self.W, self.H))
        out = Image.composite(fg, bg, mask)

        star = key(n, [(20, 0), (55, 1), (90, 1), (112, 0)]) if n < 200 else 0
        if star > 0:
            d = ImageDraw.Draw(out)
            k = self.s
            for x, y, kind, phase in self.stars:
                b = star * (0.6 + 0.4 * np.sin(n / 5 + phase))
                colour = (int(225 * b), int(220 * b), int(240 * b))
                r = 3.5 if kind < 0.22 else 1.2
                wid = max(1, round(1.5 * k))
                d.line([(x - r) * k, y * k, (x + r) * k, y * k], fill=colour, width=wid)
                d.line([x * k, (y - r) * k, x * k, (y + r) * k], fill=colour, width=wid)

        if n < 70:
            cy, colour = key(n, [(8, SY), (30, 518), (45, 570), (55, 618)]), (252, 236, 204)
        elif n < 200:
            cy, colour = key(n, RISE), (255, 208, 128)
        else:
            cy, colour = SY, (240, 228, 200)
        ys, xs, px, py = self.sun_box(cy)
        r = np.hypot(px - SX, py - cy)
        above = py < HZ
        disc = np.clip((SR - r) * self.s + 0.5, 0, 1) * above
        if disc.any():
            at = (xs.start, ys.start)
            out.paste((10, 3, 8), at, img8((r < SR + 6) * above * 255))
            out.paste(colour, at, img8(disc * 255))
            out.paste(tuple(int(a * 0.5) for a in colour), at,
                      img8(disc * self.ats[ys, xs] * 0.8))

        dim = key(n, [(30, 1), (70, 0.75), (200, 0.68), (329, 0.85)])
        cream = np.array((236, 224, 198)) * dim
        a = np.asarray(dig, np.float32)
        ink(out, tuple(int(x * 0.45) for x in cream), self.reflect(dig, self.t).point(lambda p: p * 0.5))
        ink(out, (12, 4, 10), outline)
        ink(out, tuple(int(x * 0.42) for x in cream), dig)
        year = self.years["2027" if 56 <= n < 310 else "2026"]
        ink(out, tuple(int(min(255, x * 1.1)) for x in cream), img8(a * year / 255))

        ink(out, (8, 2, 8), ppl)
        return out

    def frame(self, t):
        self.t = t
        n = float(np.interp(t, [0, 162, 385, LENGTH], [0, 162, 268, TOTAL]))
        dig, outline = self.digits(int(key(n, [(42, 378), (57, 556), (309, 556), (324, 378)])),
                                    int(key(n, [(56, 378), (72, 455), (130, 556), (298, 556), (310, 378)])))
        ppl = self.people(round(key(n, [(130, 0), (175, 1)]), 2))
        soft = 180
        if n < 200:
            open_ = ease(n, 97, 127)
        else:
            open_ = 1 - ease(n, 270, 310)
        radius = -soft / 2 + open_ * (630 + soft)

        if open_ >= 1:
            out = self.morning(n, dig, outline, ppl)
        elif open_ <= 0:
            out = self.dusk(n, dig, outline, ppl)
        else:
            mask = img8(np.clip((radius - self.dist) / soft + 0.5, 0, 1) * 255)
            out = Image.composite(self.morning(n, dig, outline, ppl),
                                  self.dusk(n, dig, outline, ppl), mask)

        alpha = key(n, [(270, 1), (288, 0)])
        if n >= 112 and alpha > 0:
            shown = int((124 + 472 * min(1.0, (n - 112) / 14)) * self.s)
            layer = self.happy.point(lambda v: v * alpha)
            layer.paste(0, (shown, 0, self.W, self.H))
            ink(out, NAVY, layer)
        return out


WORKER = None


def start_worker(scale):
    global WORKER
    WORKER = Scene(scale)


def make_frame(i):
    buf = io.BytesIO()
    WORKER.frame(i * FPS / PLAY_FPS).save(buf, "JPEG", quality=92, subsampling=0)
    return buf.getvalue()


def main():
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass
    try:
        ctypes.windll.winmm.timeBeginPeriod(1)
    except (AttributeError, OSError):
        pass
    root = tk.Tk()
    root.title("ASCII Player - Happy New Year 2027")
    root.configure(bg="black")
    root.resizable(False, False)
    scale = min(1.6, (root.winfo_screenheight() - 160) / DH)
    w, h = int(DW * scale), int(DH * scale)
    holder = tk.Frame(root, width=w, height=h, bg="black")
    holder.pack(padx=12, pady=12)
    label = tk.Label(holder, bg="black", bd=0)
    label.place(relx=0.5, rely=0.5, anchor="center")
    x = (root.winfo_screenwidth() - w - 24) // 2
    root.geometry(f"+{max(0, x)}+0")

    pool = mp.Pool(max(1, min(8, (os.cpu_count() or 2) - 1)), start_worker, (scale,))
    jobs = [pool.apply_async(make_frame, (i,)) for i in range(COUNT)]
    frames = []
    state = {"start": 0.0, "paused": None, "shown": -1}

    def toggle(_=None):
        if state["paused"] is None:
            state["paused"] = time.perf_counter()
        else:
            state["start"] += time.perf_counter() - state["paused"]
            state["paused"] = None

    def tick():
        while len(frames) < COUNT and jobs[len(frames)].ready():
            frames.append(jobs[len(frames)].get())
        began = time.perf_counter()
        if not frames:
            if state["paused"] is None:
                state["start"] = began
            root.after(10, tick)
            return
        if state["paused"] is None:
            i = int((began - state["start"]) * PLAY_FPS)
            if len(frames) < COUNT and i >= len(frames):
                i = len(frames) - 1
                state["start"] = began - i / PLAY_FPS
            if i != state["shown"]:
                state["shown"] = i
                photo = ImageTk.PhotoImage(Image.open(io.BytesIO(frames[i % COUNT])))
                label.configure(image=photo)
                label.image = photo
        wait = (state["shown"] + 1) / PLAY_FPS - (time.perf_counter() - state["start"])
        root.after(max(1, int(wait * 1000)), tick)

    root.bind("<space>", toggle)
    root.bind("<Escape>", lambda _: root.destroy())
    state["start"] = time.perf_counter()
    tick()
    root.mainloop()
    pool.terminate()


if __name__ == "__main__":
    mp.freeze_support()
    main()