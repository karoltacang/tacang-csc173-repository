"""Pygame rendering: physics objects, cursor, HUD, camera preview and the dock."""

import math
from functools import lru_cache

import numpy as np
import pygame
import pygame.gfxdraw
import pymunk

from . import config
from .physics import BALL_RADIUS, BLOCK_SIZE, FLOOR_CLEARANCE, LEG_RADIUS, PLATFORM_LENGTH, RAMP_SIZE, STATIC_COLOR
from .vision import HAND_CONNECTIONS, map_cursor

# Palette -----------------------------------------------------------------------
NAVY = (47, 65, 86)          # #2F4156
TEAL = (86, 124, 141)        # #567C8D
SKY = (200, 217, 230)        # #C8D9E6
BEIGE = (245, 239, 235)      # #F5EFEB
WHITE = (255, 255, 255)
TERRACOTTA = (196, 132, 108)

BG = BEIGE
INK = NAVY
MUTED = (122, 138, 151)
ACCENT = TEAL
GOOD = TEAL
WARN = TERRACOTTA
DANGER = (180, 99, 90)
GROUND = (231, 223, 216)
CARD = WHITE
IDLE = (241, 236, 232)       # idle button fill
TRACK = (228, 236, 242)      # empty part of bars
CAM_TOP, CAM_BOTTOM = (34, 48, 63), (51, 70, 90)

SS = 4                        # supersampling for cached UI pieces
FONT_NAMES = 'inter,segoeui,helveticaneue,helvetica,arial,dejavusans'

# Dock layout (screen pixels).
DOCK_BTN = (92, 72)
DOCK_GAP, DOCK_SPACER = 8, 24
SIDE_BG = (238, 231, 226)     # sidebar background (outside the play area)
DOCK_ITEMS = ['Build', 'Play', 'Launcher', None, 'Add', 'Clear', 'Delete', None, 'Help']

HINTS = {
    'Build': 'Build  \u00b7  Add on: show a shape, point to place',
    'Build-move': 'Build  \u00b7  Add off: fist to pick up and move',
    'Play': 'Play  \u00b7  fist to grab, palm to release',
    'Launcher': 'Launcher  \u00b7  one: sideways to charge, up/down to tilt, fist to aim, palm to fire',
}

GESTURE_NAMES = {'fist': 'Fist', 'palm': 'Palm', 'peace': 'Peace', 'like': 'Like',
                 'one': 'One', 'no_gesture': 'No gesture'}


def mix(a, b, t):
    return tuple(round(a[i] * (1 - t) + b[i] * t) for i in range(3))


# Geometry helpers ----------------------------------------------------------------
def rounded(pts, r, steps=6):
    """Polygon with rounded corners (corner radius r)."""
    out = []
    n = len(pts)
    for i in range(n):
        p0, p1, p2 = pts[i - 1], pts[(i) % n], pts[(i + 1) % n]
        v1 = (p0[0] - p1[0], p0[1] - p1[1])
        v2 = (p2[0] - p1[0], p2[1] - p1[1])
        l1, l2 = math.hypot(*v1), math.hypot(*v2)
        if l1 < 1e-6 or l2 < 1e-6:
            continue
        u1, u2 = (v1[0] / l1, v1[1] / l1), (v2[0] / l2, v2[1] / l2)
        ang = math.acos(max(-1.0, min(1.0, u1[0] * u2[0] + u1[1] * u2[1])))
        d = min(r / max(math.tan(ang / 2), 1e-6), l1 / 2, l2 / 2)
        a = (p1[0] + u1[0] * d, p1[1] + u1[1] * d)
        b = (p1[0] + u2[0] * d, p1[1] + u2[1] * d)
        for k in range(steps + 1):
            t = k / steps
            out.append(((1 - t) ** 2 * a[0] + 2 * (1 - t) * t * p1[0] + t * t * b[0],
                        (1 - t) ** 2 * a[1] + 2 * (1 - t) * t * p1[1] + t * t * b[1]))
    return out


def rot_box(cx, cy, w, h, ang):
    ca, sa = math.cos(ang), math.sin(ang)
    return [(cx + x * ca - y * sa, cy + x * sa + y * ca)
            for x, y in [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]]


def capsule(a, b, r, steps=10):
    ang = math.atan2(b[1] - a[1], b[0] - a[0])
    pts = []
    for i in range(steps + 1):
        t = ang - math.pi / 2 + math.pi * i / steps
        pts.append((b[0] + r * math.cos(t), b[1] + r * math.sin(t)))
    for i in range(steps + 1):
        t = ang + math.pi / 2 + math.pi * i / steps
        pts.append((a[0] + r * math.cos(t), a[1] + r * math.sin(t)))
    return pts


@lru_cache(maxsize=512)
def static_outline(kind, pts, size, square=(False, False)):
    """Outline of a ramp, platform or leg. They never move, so it is computed once.
    A joined platform end is square, so the ramp and the platform meet in a corner."""
    if kind == 'poly':
        return rounded(list(pts), size) if size else list(pts)
    out = capsule(*pts, size)
    half = len(out) // 2
    end_b, end_a = out[:half], out[half:]
    return ([end_b[0], end_b[-1]] if square[1] else end_b) + ([end_a[0], end_a[-1]] if square[0] else end_a)


def aa_polygon(surf, color, pts):
    if len(pts) < 3:
        return
    ip = [(round(x), round(y)) for x, y in pts]
    pygame.gfxdraw.filled_polygon(surf, ip, color)
    pygame.gfxdraw.aapolygon(surf, ip, color)


def aa_circle(surf, color, center, r):
    x, y, r = round(center[0]), round(center[1]), max(1, round(r))
    pygame.gfxdraw.filled_circle(surf, x, y, r, color)
    pygame.gfxdraw.aacircle(surf, x, y, r, color)


def aa_ring(surf, color, center, r, width):
    x, y = round(center[0]), round(center[1])
    pygame.draw.circle(surf, color, (x, y), round(r), width)
    pygame.gfxdraw.aacircle(surf, x, y, round(r), color)
    pygame.gfxdraw.aacircle(surf, x, y, round(r - width + 1), color)


def alpha_blit(target, draw, bbox, alpha):
    """Run draw(surface, ox, oy) on a small transparent layer and blit it with alpha."""
    x, y, w, h = [int(v) for v in bbox]
    layer = pygame.Surface((max(1, w), max(1, h)), pygame.SRCALPHA)
    draw(layer, x, y)
    layer.set_alpha(alpha)
    target.blit(layer, (x, y))


# Cached, supersampled UI pieces -------------------------------------------------------
@lru_cache(maxsize=256)
def rrect_surface(w, h, r, color, alpha=255):
    big = pygame.Surface((w * SS, h * SS), pygame.SRCALPHA)
    big.fill((*color, 0))      # transparent pixels share the colour, so edges do not darken
    pygame.draw.rect(big, (*color, alpha), big.get_rect(), border_radius=r * SS)
    return pygame.transform.smoothscale(big, (w, h))


@lru_cache(maxsize=128)
def card_surface(w, h, r, color=CARD, shadow=True):
    """Rounded card with a faint, crisp drop shadow (no blur, no border). Pad = 4 px."""
    pad = 4
    big = pygame.Surface(((w + 2 * pad) * SS, (h + 2 * pad) * SS), pygame.SRCALPHA)
    big.fill((*color, 0))
    if shadow:
        big.fill((*NAVY, 0))
        s = pygame.Surface(big.get_size(), pygame.SRCALPHA)
        s.fill((*NAVY, 0))
        pygame.draw.rect(s, (*NAVY, 9), pygame.Rect((pad - 1) * SS, (pad + 1) * SS, (w + 2) * SS, (h + 2) * SS),
                         border_radius=(r + 1) * SS)
        big.blit(s, (0, 0))
        s.fill((*NAVY, 0))
        pygame.draw.rect(s, (*NAVY, 18), pygame.Rect(pad * SS, (pad + 3) * SS, w * SS, h * SS), border_radius=r * SS)
        big.blit(s, (0, 0))
    pygame.draw.rect(big, color, pygame.Rect(pad * SS, pad * SS, w * SS, h * SS), border_radius=r * SS)
    return pygame.transform.smoothscale(big, (w + 2 * pad, h + 2 * pad))


@lru_cache(maxsize=16)
def ring_surface(r, width, color):
    size = 2 * r + 4
    big = pygame.Surface((size * SS, size * SS), pygame.SRCALPHA)
    big.fill((*color, 0))
    pygame.draw.circle(big, color, (size * SS / 2, size * SS / 2), r * SS, width * SS)
    pygame.draw.circle(big, color, (size * SS / 2, size * SS / 2), 3 * SS)
    return pygame.transform.smoothscale(big, (size, size))


def blit_card(screen, rect, r, color=CARD, shadow=True):
    x, y, w, h = [int(v) for v in rect]
    screen.blit(card_surface(w, h, r, color, shadow), (x - 4, y - 4))


class _Painter:
    """Draws icon parts at SS scale on a transparent surface; coords in icon pixels."""

    def __init__(self, size, color):
        self.k = SS
        self.surf = pygame.Surface((size * SS, size * SS), pygame.SRCALPHA)
        self.surf.fill((*color, 0))
        self.color = color

    def rrect(self, x, y, w, h, r, color=None):
        k = self.k
        pygame.draw.rect(self.surf, color or self.color, pygame.Rect(round(x * k), round(y * k), round(w * k), round(h * k)),
                         border_radius=round(r * k))

    def circle(self, x, y, r, color=None):
        pygame.draw.circle(self.surf, color or self.color, (x * self.k, y * self.k), r * self.k)

    def poly(self, pts, color=None):
        pygame.draw.polygon(self.surf, color or self.color, [(x * self.k, y * self.k) for x, y in pts])


@lru_cache(maxsize=64)
def icon_surface(name, size, color):
    """Solid dock icons. size is the icon box in screen pixels."""
    p = _Painter(size, color)
    clear_px = (*color, 0)
    c = size / 2
    s = size * 0.85
    if name == 'Build':
        p.rrect(c - s * .5, c + s * .02, s * .46, s * .46, s * .1)
        p.rrect(c + s * .04, c + s * .02, s * .46, s * .46, s * .1)
        p.rrect(c - s * .23, c - s * .48, s * .46, s * .46, s * .1)
    elif name == 'Play':      # solid pointer
        u = size / 24
        pts = [(6, 3), (19, 13), (13.4, 14), (16.6, 20.4), (13.6, 21.8), (10.4, 15.4), (6, 19)]
        p.poly(rounded([(x * u, y * u) for x, y in pts], 1.4 * u))
    elif name == 'Launcher':
        a = math.radians(-40)
        p.poly(rounded(rot_box(c + math.cos(a) * s * .22, c + .12 * s + math.sin(a) * s * .22, s * .55, s * .24, a), s * .1))
        p.circle(c - s * .1, c + s * .2, s * .28)
    elif name == 'Add':
        p.rrect(c - s * .45, c - s * .08, s * .9, s * .16, s * .08)
        p.rrect(c - s * .08, c - s * .45, s * .16, s * .9, s * .08)
    elif name == 'Clear':      # eraser
        p.poly(rounded(rot_box(c, c, s * .9, s * .42, -math.pi / 4), s * .1))
        p.poly(rounded(rot_box(c - s * .16, c + s * .16, s * .34, s * .3, -math.pi / 4), s * .06), clear_px)
    elif name == 'Delete':     # trash can
        p.rrect(c - s * .38, c - s * .32, s * .76, s * .12, s * .06)
        p.rrect(c - s * .14, c - s * .46, s * .28, s * .14, s * .06)
        p.rrect(c - s * .3, c - s * .14, s * .6, s * .62, s * .1)
    elif name == 'Help':
        font = pygame.font.SysFont(FONT_NAMES, int(size * SS * 1.0), bold=True)
        img = font.render('?', True, color)
        p.surf.blit(img, img.get_rect(center=(c * SS, c * SS)))
    return pygame.transform.smoothscale(p.surf, (size, size))


class Renderer:
    def __init__(self, screen):
        self.screen = screen
        self.W, self.H = screen.get_size()
        self.fonts = {}
        self.font = self.f(15)       # kept for compatibility
        self.small = self.f(12)
        self.big = self.f(22, True)
        self._backdrop_ts = None
        self._backdrop = None
        self._cam_mask = None
        self._cam_placeholder = None
        self._preview_key, self._preview = None, None
        self._dock_cache = {}
        self.resize(screen)

    def resize(self, screen):
        """Lay out the play area, the dock under it and the sidebar for the current window size."""
        self.screen = screen
        self.W, self.H = screen.get_size()
        self.play_w = self.W - config.SIDEBAR_W
        self.floor = self.H - config.DOCK_H
        self._backdrop_ts = None
        self._dock_cache.clear()
        # Dock button rectangles (buttons shrink a little if the play area is narrow).
        n = sum(1 for name in DOCK_ITEMS if name)
        spare = self.play_w - 48 - DOCK_SPACER * DOCK_ITEMS.count(None) - DOCK_GAP * (len(DOCK_ITEMS) - 1) - 16
        self.bw = bw = max(64, min(DOCK_BTN[0], spare // n))
        bh = DOCK_BTN[1]
        total = sum(DOCK_SPACER if n is None else bw for n in DOCK_ITEMS) + DOCK_GAP * (len(DOCK_ITEMS) - 1) + 16
        tray = self.H - self.floor
        self.dock_rect = pygame.Rect((self.play_w - total) // 2, self.floor + (tray - bh - 16) // 2, total, bh + 16)
        self.buttons = {}
        x = self.dock_rect.x + 8
        for name in DOCK_ITEMS:
            if name is None:
                x += DOCK_SPACER + DOCK_GAP
                continue
            self.buttons[name] = pygame.Rect(x, self.dock_rect.y + 8, bw, bh)
            x += bw + DOCK_GAP
        # Sidebar cards, top to bottom.
        sx, cw = self.play_w + 14, config.SIDEBAR_W - 28
        self.cam_rect = (sx, 14, cw, 140)
        self.stats_rect = pygame.Rect(sx, 14 + 140 + 10, cw, 0)    # height set by draw_hud
        self.help_rect = pygame.Rect(sx, 0, cw, 0)                  # y set after the stats card

    def f(self, size, bold=False):
        key = (size, bold)
        if key not in self.fonts:
            self.fonts[key] = pygame.font.SysFont(FONT_NAMES, size, bold=bold)
        return self.fonts[key]

    def text(self, s, pos, size=13, color=INK, bold=False, anchor='topleft'):
        img = self.f(size, bold).render(s, True, color)
        rect = img.get_rect(**{anchor: (round(pos[0]), round(pos[1]))})
        self.screen.blit(img, rect)
        return rect

    def pill(self, s, center, size=13, h=34, fg=INK, bg=CARD, bold=True, shadow=True):
        img = self.f(size, bold).render(s, True, fg)
        w = img.get_width() + int(h * 0.9)
        x, y = int(center[0] - w / 2), int(center[1] - h / 2)
        blit_card(self.screen, (x, y, w, h), h // 2, bg, shadow)
        self.screen.blit(img, img.get_rect(center=(x + w / 2, y + h / 2)))
        return pygame.Rect(x, y, w, h)

    # World ---------------------------------------------------------------------
    def draw_backdrop(self, frame, alpha):
        """Mirrored camera feed behind the world, semi-transparent.

        Only the central region that the cursor uses (config.CURSOR_MARGIN) is
        shown, stretched to the window, so the hand in the image lines up with
        the cursor.
        """
        if alpha <= 0 or frame is None or frame.background is None:
            return
        if frame.timestamp != self._backdrop_ts:      # rescale once per camera frame
            img = frame.background
            h, w = img.shape[:2]
            m = config.CURSOR_MARGIN
            crop = img[int(m * h):int((1 - m) * h), int(m * w):int((1 - m) * w)]
            surf = pygame.surfarray.make_surface(np.ascontiguousarray(crop.swapaxes(0, 1)))
            self._backdrop = pygame.transform.smoothscale(surf, (self.play_w, self.H))
            self._backdrop_ts = frame.timestamp
        self._backdrop.set_alpha(int(255 * alpha))
        self.screen.blit(self._backdrop, (0, 0))
        if frame.landmarks:
            pts = [(x * self.play_w, y * self.H) for x, y in (map_cursor(px, py) for px, py in frame.landmarks)]
            for a, b in HAND_CONNECTIONS:
                pygame.draw.aaline(self.screen, TEAL, pts[a], pts[b])

    def draw_world(self, world, frame=None, camera_alpha=0.0):
        s = self.screen
        s.fill(BG)
        pygame.draw.rect(s, SIDE_BG, (self.play_w, 0, self.W - self.play_w, self.H))
        pygame.draw.rect(s, GROUND, (0, self.floor, self.play_w, self.H - self.floor))
        s.set_clip(pygame.Rect(0, 0, self.play_w, self.floor))      # the world stays in the play area
        self.draw_backdrop(frame, camera_alpha)
        for shape, legs in world.legs.items():              # legs first, so they sit behind
            for leg in legs:
                aa_polygon(s, mix(world.colors.get(shape, SKY), NAVY, 0.12),
                           static_outline('segment', (tuple(leg.a), tuple(leg.b)), leg.radius))
        for shape, color in world.colors.items():
            selected = shape is world.selected
            if isinstance(shape, pymunk.Circle):
                p = shape.body.local_to_world(shape.offset)
                r = shape.radius
                if selected:
                    aa_ring(s, TEAL, p, r + 6, 3)
                aa_circle(s, color, p, r)
                # Rotation marker so rolling is visible: a soft dot near the rim.
                q = p + pymunk.Vec2d(r * 0.55, 0).rotated(shape.body.angle)
                aa_circle(s, mix(color, WHITE, 0.45), q, max(2, r * 0.18))
            elif isinstance(shape, pymunk.Poly):
                pts = [shape.body.local_to_world(v) for v in shape.get_vertices()]
                corner = 8 if world.kinds.get(shape) == 'block' else 5
                if world.joins.get(shape):
                    corner = 0                                   # joined: a sharp top makes the corner
                static = shape.body.body_type == pymunk.Body.STATIC
                poly = static_outline('poly', tuple(map(tuple, pts)), corner) if static else rounded(pts, corner)
                aa_polygon(s, color, poly)
                if selected:
                    pygame.draw.polygon(s, TEAL, poly, 3)
            elif isinstance(shape, pymunk.Segment):
                a = shape.body.local_to_world(shape.a)
                b = shape.body.local_to_world(shape.b)
                static = shape.body.body_type == pymunk.Body.STATIC
                square = tuple(e in world.joins.get(shape, {}).values() for e in ('L', 'R'))   # joined ends
                aa_polygon(s, color, static_outline('segment', (tuple(a), tuple(b)), shape.radius, square)
                           if static else capsule(a, b, shape.radius))
                if selected:
                    pygame.draw.polygon(s, TEAL, capsule(a, b, shape.radius + 3), 3)
        for launcher in world.launchers:
            self.draw_launcher(launcher)
        s.set_clip(None)

    def draw_launcher(self, launcher):
        s = self.screen
        p = launcher.position
        d = pymunk.Vec2d(math.cos(launcher.angle), math.sin(launcher.angle))
        if launcher.charge > 0:
            speed = config.LAUNCH_MIN_SPEED + launcher.charge * (config.LAUNCH_MAX_SPEED - config.LAUNCH_MIN_SPEED)
            v = d * speed
            g = pymunk.Vec2d(*config.GRAVITY)
            for i in range(1, 16):
                t = i * 0.06
                q = launcher.muzzle + v * t + g * (0.5 * t * t)
                r = max(2.0, 4.2 - i * 0.15)
                aa_circle(s, mix(TEAL, BG, i / 22), q, r)    # dots fade out along the path
        aa_polygon(s, NAVY, rounded(rot_box(p.x + d.x * 22, p.y + d.y * 22, 46, 18, launcher.angle), 8))
        aa_circle(s, NAVY, p, 22)
        aa_circle(s, BG, p, 8)
        if launcher.charge > 0:
            s.blit(rrect_surface(64, 8, 4, TRACK), (p.x - 32, p.y + 32))
            fill = max(8, int(64 * launcher.charge))
            s.blit(rrect_surface(fill, 8, 4, TERRACOTTA), (p.x - 32, p.y + 32))

    # Cursor and placement preview -------------------------------------------------
    def draw_cursor(self, pos, gesture, grabbing):
        if pos is None:
            return
        color = TERRACOTTA if grabbing else NAVY
        ring = ring_surface(14, 3, color)
        self.screen.blit(ring, ring.get_rect(center=(round(pos[0]), round(pos[1]))))
        if gesture and gesture != config.NEUTRAL:
            img = self.f(11, True).render(gesture.upper(), True, WHITE)
            w, h = img.get_width() + 16, 20
            x, y = int(pos[0] + 18), int(pos[1] - 30)
            self.screen.blit(rrect_surface(w, h, h // 2, color), (x, y))
            self.screen.blit(img, img.get_rect(center=(x + w / 2, y + h / 2)))

    def draw_ghost(self, kind, pos, color=None, hint=None, flip=False, width=None):
        """Semi-transparent preview of an object that follows the hand."""
        color = color or (STATIC_COLOR if kind in ('ramp', 'platform') else NAVY if kind == 'launcher' else TEAL)
        x, y = pos[0], min(pos[1], self.floor - FLOOR_CLEARANCE[kind])
        if kind == 'ball':
            shape = [(x + BALL_RADIUS * math.cos(a / 24 * math.tau), y + BALL_RADIUS * math.sin(a / 24 * math.tau))
                     for a in range(24)]
        elif kind == 'block':
            shape = rounded(rot_box(x, y, *BLOCK_SIZE, 0), 8)
        elif kind == 'launcher':
            shape = [(x + 22 * math.cos(a / 24 * math.tau), y + 22 * math.sin(a / 24 * math.tau)) for a in range(24)]
        elif kind == 'ramp':
            w, h = width or RAMP_SIZE[0], RAMP_SIZE[1]
            tip, bottom = x - w / 2 if flip else x + w / 2, max(y + h / 2, self.floor)
            shape = rounded([(x - w / 2, bottom), (x + w / 2, bottom), (tip, y - h / 2)], 5)
        else:
            w = width or PLATFORM_LENGTH
            shape = capsule((x - w / 2, y), (x + w / 2, y), 8)
        legs = []
        if kind == 'platform' and self.floor - (y + 8) >= 2:   # legs down to the floor, as placed
            legs = [capsule((lx, y + 8), (lx, self.floor), LEG_RADIUS)
                    for lx in (x - w / 2 + 22, x + w / 2 - 22)]
        xs, ys = [p[0] for p in shape], [p[1] for p in shape]
        bx, by = min(xs) - 4, min(ys) - 4
        bbox = (bx, by, max(xs) - bx + 8, max(ys) - by + 8)

        def draw(layer, ox, oy):
            local = [(px - ox, py - oy) for px, py in shape]
            aa_polygon(layer, color, local)
        edge = mix(color, NAVY, 0.35)                        # slightly darker outline
        for leg in legs:
            lx, ly = min(p[0] for p in leg), min(p[1] for p in leg)
            alpha_blit(self.screen, lambda l, ox, oy, leg=leg: aa_polygon(l, color, [(px - ox, py - oy) for px, py in leg]),
                       (lx - 2, ly - 2, 2 * LEG_RADIUS + 6, self.floor - ly + 6), 110)
            pygame.draw.aalines(self.screen, edge, True, leg)
        alpha_blit(self.screen, draw, bbox, 110)
        pygame.draw.polygon(self.screen, edge, shape, 2)
        pygame.draw.aalines(self.screen, edge, True, shape)
        text = hint or 'open hand to drop'
        hy = min(ys) - 26 if legs or kind == 'ramp' else max(ys) + 30   # above it when it reaches the floor
        self.pill(text[0].upper() + text[1:], (x, hy), size=12, h=28, bold=False)

    # Camera card ----------------------------------------------------------------------
    def _rounded_mask(self, w, h, r):
        if self._cam_mask is None or self._cam_mask.get_size() != (w, h):
            self._cam_mask = rrect_surface(w, h, r, WHITE).copy()
        return self._cam_mask

    def _placeholder(self, w, h):
        if self._cam_placeholder is None:
            surf = pygame.Surface((w, h), pygame.SRCALPHA)
            for yy in range(h):
                pygame.draw.line(surf, mix(CAM_TOP, CAM_BOTTOM, yy / h), (0, yy), (w, yy))
            img = self.f(12).render('Keyboard input, no camera', True, SKY)
            surf.blit(img, img.get_rect(center=(w / 2, h / 2 - 12)))
            surf.blit(self._rounded_mask(w, h, 14), (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
            self._cam_placeholder = surf
        return self._cam_placeholder

    def draw_preview(self, frame, topleft=(10, 10)):
        """Camera card at the top of the sidebar, with the raw prediction on a dark pill."""
        x, y, w, h = self.cam_rect
        blit_card(self.screen, self.cam_rect, 14, CAM_TOP)
        sh = w * 3 // 4                      # the 4:3 preview scaled to the card width, centre crop
        top = (sh - h) // 2
        if frame is not None and frame.preview is not None:
            if self._preview_key != (frame.timestamp, w, h):      # convert once per camera frame
                img = frame.preview
                surf = pygame.surfarray.make_surface(np.ascontiguousarray(img.swapaxes(0, 1)))
                surf = pygame.transform.smoothscale(surf, (w, sh)).subsurface((0, top, w, h)).convert_alpha()
                surf.blit(self._rounded_mask(w, h, 14), (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
                self._preview_key, self._preview = (frame.timestamp, w, h), surf
            self.screen.blit(self._preview, (x, y))
        else:
            self.screen.blit(self._placeholder(w, h), (x, y))
        if frame is not None and frame.landmarks:
            pts = [(x + px * w, y + py * sh - top) for px, py in frame.landmarks]
            for a, b in HAND_CONNECTIONS:
                pygame.draw.line(self.screen, SKY, pts[a], pts[b], 2)
            for p in pts:
                aa_circle(self.screen, WHITE, p, 2)
        if frame is None:
            return
        ow, oh = w - 16, 26
        ox, oy = x + 8, y + h - oh - 8
        self.screen.blit(rrect_surface(ow, oh, oh // 2, (0, 0, 0), 120), (ox, oy))
        label = frame.raw_label if frame.hand_present else None
        self.text(GESTURE_NAMES.get(label, label or 'No hand'), (ox + 12, oy + oh / 2), 13, WHITE, True, 'midleft')
        if label:
            self.text(f'{frame.raw_conf * 100:.0f}%', (ox + ow - 12, oy + oh / 2), 11,
                      mix(SKY, WHITE, 0.4), False, 'midright')

    # HUD: one sidebar card with the probabilities on top and the status lines under them ----
    PROBS_H = 26 + 15 * 6 + 8

    def draw_hud(self, lines, topleft, panel_height=0):
        """Draws the card and the status lines; draw_probs fills the top part."""
        r = self.stats_rect
        r.h = self.PROBS_H + 13 * len(lines) + 12
        blit_card(self.screen, r, 14)
        for i, (text, color) in enumerate(lines):
            self.text(text, (r.x + 14, r.y + self.PROBS_H + 13 * i), 11, color, color is INK)
        self.help_rect.y = r.bottom + 10

    def draw_probs(self, probs, topleft, width=180):
        r = self.stats_rect
        x, y = r.x + 14, r.y + 12
        self.text('CLASS PROBABILITIES', (x, y), 9, MUTED, True)
        y += 18
        probs = np.zeros(len(config.CLASSES)) if probs is None else probs
        top = int(np.argmax(probs)) if np.max(probs) > 0 else -1
        bw = r.w - 28 - 74 - 34
        for i, (cls, p) in enumerate(zip(config.CLASSES, probs)):
            is_top = i == top
            self.text(cls, (x, y), 11, INK if is_top else MUTED, is_top)
            self.screen.blit(rrect_surface(bw, 5, 2, TRACK), (x + 74, y + 6))
            fill = int(bw * float(p))
            if fill >= 5:
                self.screen.blit(rrect_surface(fill, 5, 2, NAVY if is_top else TEAL), (x + 74, y + 6))
            self.text(f'{float(p) * 100:.0f}%', (r.right - 14, y), 11, INK if is_top else MUTED, is_top, 'topright')
            y += 15

    # Help card -----------------------------------------------------------------------------
    def draw_help(self, mode, action_mode=None):
        action_mode = action_mode or mode
        rows = []
        for gesture, action in config.ACTIONS[action_mode].items():
            label = action.replace('_', ' ')
            if action == 'create_ramp' and action_mode == 'Build':
                label = 'ramp (again to flip)'
            elif action.startswith('create_'):
                label = action[len('create_'):]
            elif action == 'place':
                label = 'place here'
            elif action == 'move':
                label = 'pick up and move'
            elif action == 'charge':
                label = 'charge (right/left), tilt (up/down)'
            rows.append((gesture, label.capitalize()))
        keys = [(['1-3'], 'Mode'), (['R'], 'Flip'), (['C'], 'Clear'), (['Space'], 'Pause'), (['S'], 'Stabilize'),
                (['B'], 'Backdrop'), (['M'], 'Mark'), (['H'], 'Help'), (['F11'], 'Full screen')]
        if mode == 'Build':
            keys.insert(1, (['T'], 'Add'))
        r = self.help_rect
        h = 12 + 34 + 21 * len(rows) + 8 + 16 + 21 * math.ceil(len(keys) / 2) + 8
        if r.y + h > self.H - 10:              # short window: leave out the shortcuts
            keys, h = [], 12 + 34 + 21 * len(rows) + 4
        blit_card(self.screen, (r.x, r.y, r.w, h), 14)
        x, y = r.x + 14, r.y + 12
        title = {'Build': 'Build mode', 'Build-move': 'Build mode'}.get(action_mode, f'{mode} mode')
        sub = {'Build': 'Ramp/platform: away, one, resize, away, one',
               'Build-move': 'Add off: fist moves, drop on Delete'}.get(action_mode, 'Gestures in this mode')
        self.text(title, (x, y), 14, INK, True)
        self.text(sub, (x, y + 18), 10, MUTED)
        y += 36
        for gesture, label in rows:
            self.screen.blit(rrect_surface(52, 18, 9, TRACK), (x, y))
            self.text(gesture, (x + 26, y + 9), 11, INK, False, 'center')
            self.text(label, (x + 62, y + 9), 12, INK, False, 'midleft')
            y += 21
        y += 6
        if keys:
            self.text('SHORTCUTS', (x, y), 9, MUTED, True)
        y += 16
        for i, (ks, label) in enumerate(keys):
            kx, ky = x + (i % 2) * 122, y + (i // 2) * 21
            for k in ks:
                img = self.f(10, True).render(k, True, INK)
                kw = max(18, img.get_width() + 8)
                self.screen.blit(rrect_surface(kw, 17, 5, IDLE), (kx, ky))
                self.screen.blit(img, img.get_rect(center=(kx + kw / 2, ky + 8.5)))
                kx += kw + 3
            self.text(label, (kx + 3, ky + 8.5), 11, MUTED, False, 'midleft')

    # Dock -------------------------------------------------------------------------------------
    def visible_buttons(self, mode):
        """Buttons that can be pressed now (Add and Delete only work in Build mode)."""
        return [n for n in self.buttons if n not in ('Add', 'Delete') or mode == 'Build']

    def button_at(self, pos, mode):
        for name in self.visible_buttons(mode):
            if self.buttons[name].collidepoint(pos):
                return name
        return None

    def _button_style(self, name, mode, add_on, show_help):
        if name in config.MODES:
            return (NAVY, WHITE) if name == mode else (IDLE, INK)
        if name == 'Add':
            if mode != 'Build':
                return IDLE, mix(INK, IDLE, 0.6)
            return (TEAL, WHITE) if add_on else (IDLE, INK)
        if name == 'Delete':
            return IDLE, DANGER if mode == 'Build' else mix(DANGER, IDLE, 0.6)
        if name == 'Help':
            return (SKY, INK) if show_help else (IDLE, INK)
        return IDLE, INK

    def _dock_surface(self, mode, add_on, show_help):
        key = (mode, add_on, show_help)
        if key in self._dock_cache:
            return self._dock_cache[key]
        d = self.dock_rect
        surf = pygame.Surface((d.w + 8, d.h + 8), pygame.SRCALPHA)
        surf.blit(card_surface(d.w, d.h, 22), (0, 0))
        bw, bh = self.bw, DOCK_BTN[1]
        for name, rect in self.buttons.items():
            fill, fg = self._button_style(name, mode, add_on, show_help)
            x, y = rect.x - d.x + 4, rect.y - d.y + 4
            surf.blit(rrect_surface(bw, bh, 16, fill), (x, y))
            ic = icon_surface(name, 26, fg)
            surf.blit(ic, ic.get_rect(center=(x + bw / 2, y + 28)))
            label = f'Add {"on" if add_on else "off"}' if name == 'Add' and mode == 'Build' else name
            img = self.f(12).render(label, True, fg)
            surf.blit(img, img.get_rect(center=(x + bw / 2, y + 56)))
        self._dock_cache[key] = surf
        return surf

    def draw_buttons(self, mode, add_on=False, dwell=None):
        show_help = False
        self._mode, self._add_on = mode, add_on      # for the hint pill
        d = self.dock_rect
        self.screen.blit(self._dock_surface(mode, add_on, show_help), (d.x - 4, d.y - 4))
        if dwell and dwell[0] in self.buttons and dwell[1] > 0:
            # Hand resting on a button: a soft fill rises inside it.
            name, t = dwell
            rect = self.buttons[name]
            fill, _ = self._button_style(name, mode, add_on, show_help)
            tint = (*WHITE, 70) if fill in (NAVY, TEAL) else (*TEAL, 60)
            layer = pygame.Surface(rect.size, pygame.SRCALPHA)
            hfill = int(rect.h * t)
            layer.fill(tint, (0, rect.h - hfill, rect.w, hfill))
            layer.blit(rrect_surface(rect.w, rect.h, 16, WHITE), (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
            self.screen.blit(layer, rect.topleft)

    # Top hint / messages ------------------------------------------------------------------
    def flash(self, text, alpha):
        """Message pill at the top centre; the mode hint shows when there is no message."""
        if alpha <= 0 or not text:
            mode = getattr(self, '_mode', None)
            key = ('Build' if self._add_on else 'Build-move') if mode == 'Build' else mode
            if key in HINTS:
                self.pill(HINTS[key], (self.play_w / 2, 34), size=13, h=36, bold=False)
            return
        layer = pygame.Surface((self.W, 60), pygame.SRCALPHA)
        target, self.screen = self.screen, layer
        self.pill(text, (self.play_w / 2, 34), size=14, h=36)
        self.screen = target
        layer.set_alpha(int(255 * min(1.0, alpha)))
        self.screen.blit(layer, (0, 0))