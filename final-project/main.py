"""Physics Playground: a gesture-controlled physics sandbox.

Run from the final-project folder:
    uv run python main.py                 # webcam + MobileNetV3-Small
    uv run python main.py --model tuned_cnn
    uv run python main.py --no-camera     # keyboard/mouse fallback, no webcam
"""
import argparse
import math
import time
from collections import deque

import numpy as np
import pygame

from src import config
from src.controller import GestureController, SessionLogger, Stabilizer
from src.physics import World
from src.ui import GOOD, INK, MUTED, WARN, Renderer
from src.vision import GestureFrame


class KeyboardSource:
    """Fallback input: hold a key to "show" a gesture, move the mouse as the hand.

    Keys: F fist, A palm, V peace, L like, O one. Produces the same
    GestureFrame objects as the webcam pipeline, so the decision layer and the
    controller behave identically.
    """
    KEYS = {pygame.K_f: 'fist', pygame.K_a: 'palm', pygame.K_v: 'peace',
            pygame.K_l: 'like', pygame.K_o: 'one'}
    model_name = 'keyboard'

    def __init__(self):
        self._last = 0.0

    def latest(self):
        now = time.time()
        if now - self._last < 1 / 30:   # emulate a 30 fps camera
            return self._frame
        self._last = now
        pressed = pygame.key.get_pressed()
        gesture = next((g for k, g in self.KEYS.items() if pressed[k]), config.NEUTRAL)
        probs = np.zeros(len(config.CLASSES))
        probs[config.CLASSES.index(gesture)] = 1.0
        mx, my = pygame.mouse.get_pos()
        sw, sh = pygame.display.get_surface().get_size()
        self._frame = GestureFrame(timestamp=now, hand_present=pygame.mouse.get_focused(), probs=probs,  # mouse out of the window = hand away
                                   cursor=(mx / (sw - config.SIDEBAR_W), my / sh), camera_fps=30)
        return self._frame

    def start(self):
        self._frame = GestureFrame(timestamp=time.time())

    def stop(self):
        pass


class App:
    def __init__(self, args):
        pygame.init()
        pygame.display.set_caption('Physics Playground')
        self.screen = pygame.display.set_mode((config.SCREEN_W, config.SCREEN_H), pygame.RESIZABLE)
        self.clock = pygame.time.Clock()
        self.renderer = Renderer(self.screen)
        self.world = World(config.SCREEN_W - config.SIDEBAR_W, config.SCREEN_H)
        self.mode = 'Build'
        self.stabilizer = Stabilizer(threshold=args.threshold, enabled=not args.no_stabilize)
        self.controller = GestureController(enabled=not args.no_stabilize)
        self.show_help = True
        self.message, self.message_until = '', 0.0
        self.last_ts = None
        self.continuous = None
        self.stable = config.NEUTRAL
        self.active_launcher = None
        self.charge_from = None    # hand position at the last frame of point-to-charge
        self.pending_marker = ''
        self.camera_alpha = args.camera_alpha
        self.add_on = False        # Build mode: Add toggle (OFF = move objects)
        self.placing = None        # new object following the hand (Add ON)
        self.carrying = None       # existing object being moved (Add OFF)
        self.last_cursor = None
        self.hover_button, self.hover_start = None, 0.0
        self.ramp_flip = True

        if args.no_camera:
            self.source = KeyboardSource()
        else:
            from src.vision import GestureEngine
            self.source = GestureEngine(args.model, camera=args.camera)
        self.source.start()

        self.logger = None
        if not args.no_log:
            stamp = time.strftime('%Y%m%d_%H%M%S')
            tag = f'_{args.participant}' if args.participant else ''
            path = config.LOGS / f'session_{stamp}{tag}_{self.source.model_name}.csv'
            self.logger = SessionLogger(path)
            print('Logging frames to', path)

    # Helpers -------------------------------------------------------------------
    def say(self, text, seconds=1.5):
        self.message, self.message_until = text, time.time() + seconds

    @property
    def action_mode(self):
        """Key into config.ACTIONS; Build depends on the Add toggle."""
        if self.mode == 'Build':
            return 'Build' if self.add_on else 'Build-move'
        return self.mode

    def set_mode(self, mode):
        if mode != self.mode:
            self.finish_held(cancel_new=True)
            self.world.release()
            self.mode = mode
            self.controller.previous = config.NEUTRAL
            self.say(f'{mode} mode')

    def toggle_add(self):
        self.finish_held(cancel_new=True)
        self.add_on = not self.add_on
        self.controller.previous = config.NEUTRAL
        self.say('Add ON: show a shape, move, point to place' if self.add_on
                 else 'Add OFF: fist to pick up and move objects', 2.5)

    def press_button(self, name):
        if name == 'Add':
            self.toggle_add()
        elif name == 'Clear':
            self.finish_held(cancel_new=True)
            self.world.clear()
            self.active_launcher = None
            self.say('Cleared', 1.0)
        elif name == 'Delete':
            self.say('Carry an object here and open your hand to delete it', 2.0)
        elif name == 'Help':
            self.show_help = not self.show_help
        elif name in config.MODES:
            self.set_mode(name)

    # Held objects (Build mode) ---------------------------------------------------
    def finish_held(self, cursor=None, cancel_new=False):
        """Place or drop whatever is following the hand."""
        pos = cursor or self.last_cursor
        if self.placing is not None:
            if pos is not None and not cancel_new:
                extra = {'flip': self.placing['flip']} if self.placing['kind'] == 'ramp' else {}
                if 'width' in self.placing:
                    extra['width'] = self.placing['width']
                self.world.add(self.placing['kind'], pos, **extra)
            else:
                self.say('Placement cancelled', 1.0)
            self.placing = None
        if self.carrying is not None and pos is not None \
                and self.renderer.button_at(pos, self.mode) == 'Delete':
            if self.active_launcher is self.carrying.get('launcher'):
                self.active_launcher = None                    # a deleted launcher can't fire
            self.carrying = None
            self.say('Deleted', 1.0)
        if self.carrying is not None:
            target = pos or (self.carrying['origin'][0] - self.carrying['offset'][0],
                             self.carrying['origin'][1] - self.carrying['offset'][1])
            self.world.put_down(self.carrying, target)
            self.carrying = None

    def update_held(self, frame, cursor):
        if self.placing is not None:
            if self.placing['kind'] in ('ramp', 'platform'):
                self.update_sized(frame, cursor)
            elif not frame.hand_present and self.stable == config.NEUTRAL:
                self.finish_held(cancel_new=True)      # hand lost: cancel
            elif self.stable == config.PLACE_GESTURE:
                self.finish_held(cursor)               # confirm gesture: place here
            return 
        held = self.carrying
        if held is None or self.stable == held['gesture']:
            return
        # The gesture was released: place at the hand (cancel new objects if the hand is gone).
        self.finish_held(cursor, cancel_new=not frame.hand_present)

    def update_sized(self, frame, cursor):
        """Ramp/platform: pull the hand away to fix the spot, come back with one and move to set
        the width, pull away to lock it, come back with one to place. Any other gesture cancels."""
        p, now = self.placing, frame.timestamp
        p.setdefault('width', self.world.snap_width(p['kind']))
        stage = p.setdefault('stage', 'move')
        trail = p.setdefault('trail', deque(maxlen=30))  # last ~1 s of (time, cursor, pos, width)
        if not frame.hand_present:
            gone = p.setdefault('gone', now)
            p.pop('back', None)
            if stage in ('move', 'width') and now - gone >= config.AWAY_S:   # pulled away
                past = [e for e in trail if e[0] <= gone - config.REWIND_S] or list(trail)[:1]
                if past:
                    _, was, pos, width = past[-1]
                    if stage == 'move':
                        p['pos'] = self.world.snap(p['kind'], was, p['width'], p.get('flip', False))
                    else:
                        p['width'], p['pos'] = width, pos
                p['stage'] = 'parked' if stage == 'move' else 'locked'
                trail.clear()
                self.say('Spot fixed: come back with one' if stage == 'move'
                         else 'Width locked: come back with one to place', 2.0)
            return
        p.pop('gone', None)
        if stage in ('parked', 'locked'):                # hand is back: wait, then one or cancel
            if now - p.setdefault('back', now) < config.REENTRY_S:
                return
            if self.stable == config.PLACE_GESTURE and stage == 'locked':
                self.finish_held(p['pos'])
            elif self.stable == config.PLACE_GESTURE and cursor is not None:
                p.update(stage='width', anchor=cursor[0], base=p['width'])
                self.say('Move to set the width, pull away to lock', 2.0)
            elif self.stable != config.NEUTRAL:
                self.finish_held(cancel_new=True)
                self.controller.previous = self.stable   # this gesture only cancels
            return
        if cursor is None:
            return
        if stage == 'width':
            dx = cursor[0] - p['anchor']
            if 'side' not in p and p['kind'] == 'ramp':           # ramps resize from the upright side
                dx_side = -1 if p.get('flip') else 1
                p.update(side=dx_side, fixed=p['pos'][0] - dx_side * p['base'] / 2)
            if 'side' not in p and abs(dx) >= config.SNAP_GRID:   # the first clear move picks the side
                p.update(side=1 if dx > 0 else -1, fixed=p['pos'][0] - (dx > 0 or -1) * p['base'] / 2)
            if 'side' in p:                                       # that edge follows the hand, the other stays
                p['width'] = self.world.snap_width(p['kind'], p['base'] + p['side'] * dx)
                x = p['fixed'] + p['side'] * p['width'] / 2
                p['pos'] = self.world.snap(p['kind'], (x, p['pos'][1]), p['width'], p.get('flip', False))
        trail.append((now, cursor, p.get('pos'), p['width']))   # full deque drops the oldest itself

    def update_dwell(self, cursor):
        """Press an on-screen button by resting the hand cursor on it."""
        name = self.renderer.button_at(cursor, self.mode) if cursor else None
        if self.placing or self.carrying:
            name = None
        now = time.time()
        if name != self.hover_button:
            self.hover_button, self.hover_start = name, now
        elif name and now - self.hover_start >= config.DWELL_S:
            self.press_button(name)
            self.hover_start = float('inf')   # no repeat until the hand leaves

    def cursor_px(self, frame):
        if not frame.hand_present or frame.cursor is None:
            return None
        return (frame.cursor[0] * self.world.width, frame.cursor[1] * self.world.height)

    # Actions -------------------------------------------------------------------
    def do_action(self, action, cursor):
        w = self.world
        if cursor is None:
            return
        if (self.placing and self.placing.get('stage', 'move') != 'move'
                and action.startswith('create_')):
            pass                                         # after the first pull-away, shapes don't switch
        elif action == 'create_ramp':
            self.ramp_flip = not self.ramp_flip          # every new peace switches direction
            if self.placing and self.placing['kind'] == 'ramp':
                self.placing['flip'] = self.ramp_flip
            else:
                self.placing = dict(kind='ramp', gesture=self.stable, offset=(0, 0),
                                    color=None, flip=self.ramp_flip)
            self.say('Ramp flipped' if self.ramp_flip else 'Ramp', 0.6)
        elif action.startswith('create_'):
            self.placing = dict(kind=action[len('create_'):], gesture=self.stable, offset=(0, 0),
                                color=None, flip=self.ramp_flip)
        elif action == 'release':
            w.release()
        elif action == 'spawn_launcher':
            self.active_launcher = w.add_launcher(cursor)
            self.say('Launcher placed: thumbs up to use it')
        elif action == 'confirm':
            if self.mode == 'Play' and w.launchers:
                self.set_mode('Launcher')
            elif self.mode == 'Launcher':
                self.set_mode('Play')
        elif action == 'launch':
            launcher = self.active_launcher or w.nearest_launcher(cursor)
            if launcher:
                w.launch(launcher)

    def do_continuous(self, action, cursor, dt):
        w = self.world
        if cursor is not None:
            w.move_grab_point(cursor)
        if action == 'move' and cursor is not None:
            if self.carrying is None and self.placing is None:
                item = w.pick_up(cursor)
                if item is not None:
                    item['gesture'] = self.stable
                    self.carrying = item
        elif action == 'grab' and cursor is not None:
            if self.carrying is None and w.grabbed is None and w.shape_at(cursor) is None:
                item = w.pick_up(cursor, launchers_only=True)   # Play: a fist on a launcher moves it
                if item is not None:
                    item['gesture'] = self.stable
                    self.carrying = item
            if self.carrying is None:
                w.grab(cursor)
        elif action == 'select' and cursor is not None:
            w.select(cursor)
        elif self.mode == 'Launcher' and w.launchers:
            if self.active_launcher not in w.launchers:
                self.active_launcher = w.nearest_launcher(cursor or (0, 0))
            launcher = self.active_launcher
            if action == 'aim' and cursor is not None:
                launcher.aim_at(cursor)
            if action == 'charge' and cursor is not None:      # point: sideways charges, up/down tilts
                if self.charge_from is not None:
                    dx, dy = cursor[0] - self.charge_from[0], cursor[1] - self.charge_from[1]
                    launcher.charge = min(1.0, max(0.0, launcher.charge + dx / config.CHARGE_SPAN_PX))
                    launcher.tilt(-dy / config.AIM_SPAN_PX * math.pi / 2)
                self.charge_from = cursor
            else:
                self.charge_from = None

    def fit_to_window(self):
        """Resize the play area to the window; the sidebar keeps its width."""
        w, h = pygame.display.get_surface().get_size()
        if (w < 900 or h < 640) and not pygame.display.get_surface().get_flags() & pygame.FULLSCREEN:
            pygame.display.set_mode((max(w, 900), max(h, 640)), pygame.RESIZABLE)
        self.screen = pygame.display.get_surface()
        w, h = self.screen.get_size()
        self.renderer.resize(self.screen)
        self.world.resize(w - config.SIDEBAR_W, h)

    # Main loop -----------------------------------------------------------------
    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.VIDEORESIZE:
                self.fit_to_window()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                if event.key in (pygame.K_1, pygame.K_2, pygame.K_3):
                    self.set_mode(config.MODES[event.key - pygame.K_1])
                elif event.key == pygame.K_c:
                    self.world.clear()
                    self.active_launcher = None
                elif event.key == pygame.K_SPACE:
                    self.world.paused = not self.world.paused
                elif event.key == pygame.K_h:
                    self.show_help = not self.show_help
                elif event.key == pygame.K_F11:
                    if pygame.display.get_surface().get_flags() & pygame.FULLSCREEN:
                        pygame.display.set_mode((config.SCREEN_W, config.SCREEN_H), pygame.RESIZABLE)
                    else:
                        pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
                    self.fit_to_window()
                elif event.key == pygame.K_s:
                    on = not self.stabilizer.enabled
                    self.stabilizer.enabled = self.controller.enabled = on
                    self.stabilizer.reset()
                    self.say(f'Stabilization {"ON" if on else "OFF"}')
                elif event.key == pygame.K_b:
                    levels = config.CAMERA_ALPHA_LEVELS
                    nxt = next((a for a in levels if a > self.camera_alpha + 1e-6), levels[0])
                    self.camera_alpha = nxt
                    self.say(f'Camera backdrop {int(nxt * 100)}%' if nxt else 'Camera backdrop off')
                elif event.key == pygame.K_t and self.mode == 'Build':
                    self.toggle_add()
                elif event.key == pygame.K_m:
                    self.pending_marker = 'mark'
                    self.say('Marker logged', 0.6)
                elif event.key == pygame.K_r and self.placing and self.placing['kind'] == 'ramp':
                    self.ramp_flip = self.placing['flip'] = not self.placing['flip']
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                name = self.renderer.button_at(event.pos, self.mode)
                if name:
                    self.press_button(name)
        return True

    def run(self):
        running = True
        try:
            while running:
                dt = self.clock.tick(config.FPS) / 1000
                running = self.handle_events()
                frame = self.source.latest()
                cursor = self.cursor_px(frame)
                if cursor is not None:
                    self.last_cursor = cursor

                if frame.timestamp != self.last_ts:   # new camera frame
                    self.last_ts = frame.timestamp
                    self.stable = self.stabilizer.update(frame.hand_present, frame.probs)
                    self.update_held(frame, cursor)
                    fired, self.continuous = self.controller.update(self.action_mode, self.stable)
                    for action in fired:
                        self.do_action(action, cursor)
                    if not frame.hand_present and self.stabilizer.stable == config.NEUTRAL:
                        self.world.release()
                    if self.logger:
                        self.logger.log(frame, self.action_mode, self.stable, fired, self.continuous,
                                        self.clock.get_fps(), self.pending_marker)
                        self.pending_marker = ''
                self.do_continuous(self.continuous, cursor, dt)
                if not isinstance(self.source, KeyboardSource):
                    self.update_dwell(cursor)
                if self.mode != 'Build':          # building: everything stays put until Play
                    self.world.step(dt)
                self.draw(frame, cursor)
        finally:
            self.source.stop()
            if self.logger:
                self.logger.close()
            pygame.quit()

    def draw(self, frame, cursor):
        r = self.renderer
        r.draw_world(self.world, frame, self.camera_alpha)
        held = self.placing or self.carrying
        if held is not None and (cursor is not None or held.get('pos')):   # a fixed spot shows without the hand
            stage = held.get('stage', 'move') if self.placing else None
            hint = {'move': 'pull your hand away to fix the spot' if held['kind'] in ('ramp', 'platform') else 'point to place',
                    'parked': 'come back with one to set the width', 'width': 'move to resize, pull away to lock',
                    'locked': 'come back with one to place'}.get(stage)
            pos = held.get('pos') or self.world.snap(held['kind'], (cursor[0] + held['offset'][0],
                                                                     cursor[1] + held['offset'][1]), held.get('width'),
                                                     held.get('flip', False))
            r.draw_ghost(held['kind'], pos, held.get('color'), hint, held.get('flip', False), held.get('width'))
        r.draw_preview(frame)
        y0 = 10 + (frame.preview.shape[0] + 8 if frame.preview is not None else 0)
        stab = 'ON' if self.stabilizer.enabled else 'OFF'
        lines = [
            (f'Model: {self.source.model_name}', MUTED),
            (f'Mode: {self.mode}' + (f'  (Add {"ON" if self.add_on else "OFF"})' if self.mode == 'Build' else ''), INK),
            (f'Raw: {frame.raw_label or "no hand"} ({frame.raw_conf:.2f})', MUTED),
            (f'Stable: {self.stable}', GOOD if self.stable != config.NEUTRAL else MUTED),
            (f'Stabilization: {stab}  thr {self.stabilizer.threshold:.2f}', INK),
            (f'Camera {frame.camera_fps:4.1f} fps | App {self.clock.get_fps():4.1f} fps', MUTED),
            (f'Detect {frame.detect_ms:4.1f} ms | CNN {frame.classify_ms:4.1f} ms', MUTED),
            (f'Objects: {len(self.world.colors)}  Launchers: {len(self.world.launchers)}', MUTED),
        ]
        if self.world.paused:
            lines.append(('PAUSED', WARN))
        r.draw_hud(lines, (10, y0), panel_height=16 * len(config.CLASSES) + 6)
        r.draw_probs(frame.probs, (10, y0 + 20 * len(lines) + 6))
        dwell = None
        if self.hover_button and self.hover_start != float('inf'):
            dwell = (self.hover_button, min(1.0, (time.time() - self.hover_start) / config.DWELL_S))
        r.draw_buttons(self.mode, self.add_on, dwell)
        if self.show_help:
            r.draw_help(self.mode, self.action_mode)
        r.draw_cursor(cursor, self.stable, self.world.grabbed is not None or self.carrying is not None)
        r.flash(self.message, min(1.0, self.message_until - time.time()))
        pygame.display.flip()


def parse_args():
    p = argparse.ArgumentParser(description='Gesture-controlled physics sandbox')
    p.add_argument('--model', default=config.DEFAULT_MODEL, choices=list(config.CHECKPOINTS))
    p.add_argument('--camera', type=int, default=0, help='OpenCV camera index')
    p.add_argument('--no-camera', action='store_true', help='keyboard and mouse fallback')
    p.add_argument('--threshold', type=float, default=config.CONFIDENCE_THRESHOLD)
    p.add_argument('--no-stabilize', action='store_true', help='start with raw per-frame predictions')
    p.add_argument('--camera-alpha', type=float, default=config.CAMERA_ALPHA,
                   help='opacity of the camera feed behind the sandbox, 0 to 1 (B cycles it)')
    p.add_argument('--participant', default='', help='anonymous ID added to the log file name')
    p.add_argument('--no-log', action='store_true')
    return p.parse_args()


if __name__ == '__main__':
    App(parse_args()).run()