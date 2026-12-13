"""Pygame rendering: physics objects, cursor, HUD, camera preview and buttons."""
import math

import numpy as np
import pygame
import pymunk

from . import config
from .physics import BALL_RADIUS, BLOCK_SIZE, PLATFORM_LENGTH, RAMP_SIZE
from .vision import HAND_CONNECTIONS, map_cursor

BG = (245, 243, 238)
INK = (33, 37, 41)
MUTED = (120, 124, 130)
ACCENT = (58, 134, 255)
GOOD = (42, 157, 143)
WARN = (231, 111, 81)

GESTURE_ICONS = {'fist': 'FIST', 'palm': 'PALM', 'peace': 'PEACE', 'like': 'LIKE',
                 'one': 'ONE', 'no_gesture': '—'}


class Renderer:
    def __init__(self, screen):
        self.screen = screen
        self.font = pygame.font.SysFont('consolas,dejavusansmono,monospace', 16)
        self.small = pygame.font.SysFont('consolas,dejavusansmono,monospace', 13)
        self.big = pygame.font.SysFont('arial,dejavusans,sans', 26, bold=True)
        w = screen.get_width()
        self._backdrop_ts = None
        self._backdrop = None
        self.buttons = {mode: pygame.Rect(w - 3 * 118 - 10 + i * 118, 10, 110, 34)
                        for i, mode in enumerate(config.MODES)}
        # Add toggle, shown in Build mode under the Build button.
        self.buttons['Add'] = pygame.Rect(w - 3 * 118 - 10, 50, 110, 34)
        self.buttons['Clear'] = pygame.Rect(w - 2 * 118 - 10, 50, 110, 34)
        self.buttons['Delete'] = pygame.Rect(w - 1 * 118 - 10, 50, 110, 34)

    # World ---------------------------------------------------------------------
    def draw_backdrop(self, frame, alpha):
        """Draw the mirrored camera feed behind the world, semi-transparent.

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
            self._backdrop = pygame.transform.smoothscale(surf, self.screen.get_size())
            self._backdrop_ts = frame.timestamp
        self._backdrop.set_alpha(int(255 * alpha))
        self.screen.blit(self._backdrop, (0, 0))
        # Faint hand skeleton in screen coordinates.
        if frame.landmarks:
            W, H = self.screen.get_size()
            pts = [(x * W, y * H) for x, y in (map_cursor(px, py) for px, py in frame.landmarks)]
            for a, b in HAND_CONNECTIONS:
                pygame.draw.line(self.screen, GOOD, pts[a], pts[b], 2)

    def draw_world(self, world, frame=None, camera_alpha=0.0):
        s = self.screen
        s.fill(BG)
        self.draw_backdrop(frame, camera_alpha)
        pygame.draw.rect(s, (200, 196, 186), (0, world.height - 20, world.width, 20))
        for shape, color in world.colors.items():
            outline = 3 if shape is world.selected else 0
            if isinstance(shape, pymunk.Circle):
                p = shape.body.local_to_world(shape.offset)
                pygame.draw.circle(s, color, p, shape.radius)
                # Rotation marker so rolling is visible.
                end = p + pymunk.Vec2d(shape.radius, 0).rotated(shape.body.angle)
                pygame.draw.line(s, BG, p, end, 2)
                if outline:
                    pygame.draw.circle(s, ACCENT, p, shape.radius + 4, outline)
            elif isinstance(shape, pymunk.Poly):
                pts = [shape.body.local_to_world(v) for v in shape.get_vertices()]
                pygame.draw.polygon(s, color, pts)
                if outline:
                    pygame.draw.polygon(s, ACCENT, pts, outline)
            elif isinstance(shape, pymunk.Segment):
                a = shape.body.local_to_world(shape.a)
                b = shape.body.local_to_world(shape.b)
                pygame.draw.line(s, color, a, b, int(shape.radius * 2))
                if outline:
                    pygame.draw.line(s, ACCENT, a, b, 3)
        for launcher in world.launchers:
            self.draw_launcher(launcher)

    def draw_launcher(self, launcher):
        s = self.screen
        p = launcher.position
        pygame.draw.circle(s, INK, p, 22)
        pygame.draw.line(s, INK, p, launcher.muzzle, 14)
        if launcher.charge > 0:
            r = pygame.Rect(p.x - 30, p.y + 30, 60, 8)
            pygame.draw.rect(s, (220, 220, 220), r)
            pygame.draw.rect(s, WARN, (r.x, r.y, r.w * launcher.charge, r.h))
            # Predicted trajectory preview.
            speed = config.LAUNCH_MIN_SPEED + launcher.charge * (config.LAUNCH_MAX_SPEED - config.LAUNCH_MIN_SPEED)
            v = pymunk.Vec2d(math.cos(launcher.angle), math.sin(launcher.angle)) * speed
            g = pymunk.Vec2d(*config.GRAVITY)
            for i in range(1, 16):
                t = i * 0.06
                q = launcher.muzzle + v * t + g * (0.5 * t * t)
                pygame.draw.circle(s, MUTED, q, 3)

    # Overlays ------------------------------------------------------------------
    def draw_cursor(self, pos, gesture, grabbing):
        if pos is None:
            return
        color = WARN if grabbing else ACCENT
        pygame.draw.circle(self.screen, color, pos, 14, 3)
        pygame.draw.circle(self.screen, color, pos, 3)
        label = self.small.render(GESTURE_ICONS.get(gesture, gesture), True, color)
        self.screen.blit(label, (pos[0] + 18, pos[1] - 8))

    def visible_buttons(self, mode):
        return [n for n in self.buttons if n not in ('Add', 'Delete') or mode == 'Build']

    def draw_buttons(self, mode, add_on=False, dwell=None):
        for name in self.visible_buttons(mode):
            rect = self.buttons[name]
            if name == 'Add':
                active, label = add_on, f'Add: {"ON" if add_on else "OFF"}'
                fill = GOOD if add_on else (225, 225, 228)
            else:
                active, label = name == mode, name
                fill = ACCENT if active else (225, 225, 228)
            pygame.draw.rect(self.screen, fill, rect, border_radius=6)
            text = self.font.render(label, True, (255, 255, 255) if active else INK)
            self.screen.blit(text, text.get_rect(center=rect.center))
            if dwell and dwell[0] == name and dwell[1] > 0:
                # Progress bar while the hand rests on the button.
                pygame.draw.rect(self.screen, WARN, (rect.x, rect.bottom - 4, rect.w * dwell[1], 4))

    def button_at(self, pos, mode):
        for name in self.visible_buttons(mode):
            if self.buttons[name].collidepoint(pos):
                return name
        return None

    def draw_ghost(self, kind, pos, color=None, hint=None, flip=False):
        """Semi-transparent preview of an object that follows the hand."""
        color = color or ((150, 150, 160) if kind in ('ramp', 'platform') else ACCENT)
        layer = pygame.Surface(self.screen.get_size(), pygame.SRCALPHA)
        fill, edge = (*color, 120), (*INK, 200)
        x, y = pos
        if kind == 'ball':
            pygame.draw.circle(layer, fill, pos, BALL_RADIUS)
            pygame.draw.circle(layer, edge, pos, BALL_RADIUS, 2)
        elif kind == 'block':
            r = pygame.Rect(0, 0, *BLOCK_SIZE)
            r.center = pos
            pygame.draw.rect(layer, fill, r)
            pygame.draw.rect(layer, edge, r, 2)
        elif kind == 'ramp':
            w, h = RAMP_SIZE
            tip = x - w / 2 if flip else x + w / 2
            pts = [(x - w / 2, y + h / 2), (x + w / 2, y + h / 2), (tip, y - h / 2)]
            pygame.draw.polygon(layer, fill, pts)
            pygame.draw.polygon(layer, edge, pts, 2)
        elif kind == 'platform':
            pygame.draw.line(layer, fill, (x - PLATFORM_LENGTH / 2, y), (x + PLATFORM_LENGTH / 2, y), 16)
        self.screen.blit(layer, (0, 0))
        hint = self.small.render(hint or 'open hand to drop', True, INK)
        self.screen.blit(hint, (x - hint.get_width() / 2, y + 40))

    def draw_preview(self, frame, topleft=(10, 10)):
        if frame is None or frame.preview is None:
            return
        img = frame.preview
        surf = pygame.surfarray.make_surface(np.ascontiguousarray(img.swapaxes(0, 1)))
        self.screen.blit(surf, topleft)
        w, h = img.shape[1], img.shape[0]
        if frame.landmarks:
            pts = [(topleft[0] + x * w, topleft[1] + y * h) for x, y in frame.landmarks]
            for a, b in HAND_CONNECTIONS:
                pygame.draw.line(self.screen, GOOD, pts[a], pts[b], 2)
            for p in pts:
                pygame.draw.circle(self.screen, WARN, p, 2)
        pygame.draw.rect(self.screen, INK, (*topleft, w, h), 1)

    def draw_hud(self, lines, topleft, panel_height=0):
        x, y = topleft

        panel = pygame.Surface((330, 20 * len(lines) + panel_height + 8), pygame.SRCALPHA)
        panel.fill((255, 255, 255, 190))
        self.screen.blit(panel, (x - 6, y - 4))
        for text, color in lines:
            self.screen.blit(self.font.render(text, True, color), (x, y))
            y += 20

    def draw_probs(self, probs, topleft, width=180):
        if probs is None:
            return
        x, y = topleft
        for cls, p in zip(config.CLASSES, probs):
            self.screen.blit(self.small.render(f'{cls:>10}', True, MUTED), (x, y))
            pygame.draw.rect(self.screen, (225, 225, 228), (x + 90, y + 3, width - 90, 10))
            pygame.draw.rect(self.screen, ACCENT, (x + 90, y + 3, (width - 90) * float(p), 10))
            y += 16

    def draw_help(self, mode, action_mode=None):
        action_mode = action_mode or mode
        title = {'Build': 'Build mode (Add ON)', 'Build-move': 'Build mode (Add OFF: move)'}.get(action_mode, f'{mode} mode')
        lines = [title]
        for gesture, action in config.ACTIONS[action_mode].items():
            label = action.replace('_', ' ')
            if action.startswith('create_'):
                label = action[len('create_'):] + ' (point to place)'
            elif action == 'move':
                label = 'pick up + move, open to drop'
            lines.append(f'{gesture:>6} : {label}')
        lines += ['', '1/2/3 or buttons: mode']
        if mode == 'Build':
            lines.append('T or Add button: toggle Add')
        lines += ['Hover hand on a button 1 s = click', 'C: clear   Space: pause',
                  'S: stabilization on/off', 'B: camera backdrop', 'M: mark task event (log)',
                  'H: hide help   Esc: quit']
        w = 300
        x = self.screen.get_width() - w - 10
        y = 94
        panel = pygame.Surface((w, 20 * len(lines) + 12), pygame.SRCALPHA)
        panel.fill((255, 255, 255, 215))
        self.screen.blit(panel, (x, y))
        for i, line in enumerate(lines):
            color = INK if i else ACCENT
            self.screen.blit(self.small.render(line, True, color), (x + 10, y + 8 + 20 * i))

    def flash(self, text, alpha):
        if alpha <= 0:
            return
        surf = self.big.render(text, True, INK)
        surf.set_alpha(int(255 * alpha))
        self.screen.blit(surf, surf.get_rect(midtop=(self.screen.get_width() // 2, 14)))
