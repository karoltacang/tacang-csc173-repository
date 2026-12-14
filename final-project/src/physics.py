"""2D rigid-body world built on Pymunk."""
import math
import random

import pymunk

from . import config

DYNAMIC_COLORS = [(47, 65, 86), (86, 124, 141), (196, 132, 108), (221, 185, 143),
                  (143, 176, 198)]
STATIC_COLOR = (200, 217, 230)

# Object sizes, shared with the renderer for placement previews.
BALL_RADIUS = 22
BLOCK_SIZE = (60, 60)
RAMP_SIZE = (240, 120)
PLATFORM_LENGTH = 260
PICK_RADIUS = 30
FLOOR_CLEARANCE = {'ball': BALL_RADIUS, 'block': BLOCK_SIZE[1] / 2, 'ramp': RAMP_SIZE[1] / 2, 'platform': 8}


class Launcher:
    """A fixed cannon that aims at the cursor and fires balls."""

    def __init__(self, position):
        self.position = pymunk.Vec2d(*position)
        self.angle = -math.pi / 4   # radians, 0 = right, negative = up
        self.charge = 0.0           # 0..1

    def aim_at(self, point):
        dx, dy = point[0] - self.position.x, point[1] - self.position.y
        if dx * dx + dy * dy > 100:
            self.angle = math.atan2(dy, dx)

    @property
    def muzzle(self):
        return self.position + pymunk.Vec2d(math.cos(self.angle), math.sin(self.angle)) * 45


class World:
    def __init__(self, width=config.SCREEN_W, height=config.SCREEN_H):
        self.width, self.height = width, height
        self.floor = height - config.DOCK_H
        self.space = pymunk.Space()
        self.space.gravity = config.GRAVITY
        self.space.iterations = 20
        self.colors = {}
        self.kinds = {}          # shape -> 'ball' | 'block' | 'ramp' | 'platform' | 'projectile'
        self.anchors = {}        # static shape -> centre position used when it was placed
        self.launchers = []
        self.selected = None
        self.paused = False
        self._grab_body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        self._grab_joint = None
        self._grabbed = None
        self.stats = dict(created=0, launched=0, grabs=0)
        self._add_bounds()

    # Construction -----------------------------------------------------------
    def _add_bounds(self):
        w, h, body = self.width, self.height, self.space.static_body
        self._bounds = set()
        for a, b in [((0, self.floor + 4), (w, self.floor + 4)), ((0, 0), (0, h)), ((w, 0), (w, h))]:
            seg = pymunk.Segment(body, a, b, 4)
            seg.friction, seg.elasticity = 0.9, 0.3
            self.space.add(seg)
            self._bounds.add(seg)

    def resize(self, width, height):
        """Fit the world to a new play area; moving objects past the new edges are moved inside."""
        self.space.remove(*self._bounds)
        dy = height - config.DOCK_H - self.floor          # everything moves with the floor
        self.width, self.height = width, height
        self.floor = height - config.DOCK_H
        self._add_bounds()
        for shape in list(self.colors):
            if shape.body.body_type == pymunk.Body.DYNAMIC:
                body = shape.body
                body.position = (min(max(body.position.x, 30), width - 30), body.position.y + dy)
            elif shape in self.anchors:                    # ramps and platforms: re-create them
                x, y = self.anchors[shape]
                extra = {'flip': shape.flipped} if self.kinds[shape] == 'ramp' else {}
                kind, color = self.kinds[shape], self.colors[shape]
                self._remove(shape)
                self.add(kind, (min(max(x, 30), width - 30), y + dy), color=color, count=False, **extra)
        for launcher in self.launchers:
            launcher.position = pymunk.Vec2d(min(launcher.position.x, width - 30), launcher.position.y + dy)

    def _color(self):
        return random.choice(DYNAMIC_COLORS)

    def _register(self, shape, kind, color, count, anchor=None):
        self.colors[shape] = color
        self.kinds[shape] = kind
        if anchor is not None:
            self.anchors[shape] = tuple(anchor)
        if count:
            self.stats['created'] += 1
        return shape

    def add_ball(self, pos, radius=BALL_RADIUS, mass=1.0, color=None, count=True, kind='ball'):
        body = pymunk.Body(mass, pymunk.moment_for_circle(mass, 0, radius))
        body.position = pos
        shape = pymunk.Circle(body, radius)
        shape.friction, shape.elasticity = 0.7, 0.6
        self.space.add(body, shape)
        return self._register(shape, kind, color or self._color(), count)

    def add_block(self, pos, size=BLOCK_SIZE, mass=2.0, color=None, count=True):
        body = pymunk.Body(mass, pymunk.moment_for_box(mass, size))
        body.position = pos
        shape = pymunk.Poly.create_box(body, size)
        shape.friction, shape.elasticity = 0.8, 0.2
        self.space.add(body, shape)
        return self._register(shape, 'block', color or self._color(), count)

    def add_ramp(self, pos, size=RAMP_SIZE, color=None, count=True, flip=False):
        x, y = pos
        width, height = size
        tip = x - width / 2 if flip else x + width / 2
        verts = [(x - width / 2, y + height / 2), (x + width / 2, y + height / 2),
                 (tip, y - height / 2)]
        shape = pymunk.Poly(self.space.static_body, verts)
        shape.flipped = flip
        shape.friction, shape.elasticity = 0.6, 0.2
        self.space.add(shape)
        return self._register(shape, 'ramp', color or STATIC_COLOR, count, anchor=pos)

    def add_platform(self, pos, length=PLATFORM_LENGTH, color=None, count=True):
        x, y = pos
        shape = pymunk.Segment(self.space.static_body, (x - length / 2, y), (x + length / 2, y), 8)
        shape.friction, shape.elasticity = 0.9, 0.3
        self.space.add(shape)
        return self._register(shape, 'platform', color or STATIC_COLOR, count, anchor=pos)

    def add(self, kind, pos, color=None, count=True, **extra):
        """Create an object of the given kind at pos."""
        pos = (pos[0], min(pos[1], self.floor - FLOOR_CLEARANCE[kind]))
        return getattr(self, f'add_{kind}')(pos, color=color, count=count, **extra)

    def _remove(self, shape):
        if shape is self._grabbed:
            self.release()
        if shape is self.selected:
            self.selected = None
        self.space.remove(shape)
        if shape.body is not self.space.static_body:
            self.space.remove(shape.body)
        self.colors.pop(shape, None)
        self.kinds.pop(shape, None)
        self.anchors.pop(shape, None)

    # Build-mode move: lift an object out of the world and put it back elsewhere.
    def pick_up(self, pos):
        """Remove the object nearest pos (balls, blocks, ramps, platforms).

        Returns a description that `put_down` uses to re-create it, or None.
        """
        info = self.space.point_query_nearest(pos, PICK_RADIUS, pymunk.ShapeFilter())
        if info is None or info.shape not in self.kinds:
            return None
        shape = info.shape
        kind = self.kinds[shape]
        if kind == 'projectile':
            kind = 'ball'
        if shape.body is self.space.static_body:
            centre = self.anchors[shape]
        else:
            centre = tuple(shape.body.position)
        item = dict(kind=kind, color=self.colors[shape],
                    offset=(centre[0] - pos[0], centre[1] - pos[1]),
                    origin=centre, 
                    flip=getattr(shape, 'flipped', False))
        self._remove(shape)
        return item

    def put_down(self, item, pos):
        """Re-create a picked-up object at pos (keeping the grab offset)."""
        x, y = pos[0] + item['offset'][0], pos[1] + item['offset'][1]
        extra = {'flip': item.get('flip', False)} if item['kind'] == 'ramp' else {}
        return self.add(item['kind'], (x, y), color=item['color'], count=False, **extra)

    def add_launcher(self, pos):
        pos = (pos[0], min(pos[1], self.floor - 22))
        launcher = Launcher(pos)
        self.launchers.append(launcher)
        return launcher

    # Interaction -------------------------------------------------------------
    def shape_at(self, pos, radius=30, dynamic_only=True):
        info = self.space.point_query_nearest(pos, radius, pymunk.ShapeFilter())
        if info is None:
            return None
        if dynamic_only and info.shape.body.body_type != pymunk.Body.DYNAMIC:
            return None
        return info.shape

    def select(self, pos):
        self.selected = self.shape_at(pos, dynamic_only=False)
        if self.selected in self._bounds:
            self.selected = None
        return self.selected

    def move_grab_point(self, pos):
        self._grab_body.position = pos

    def grab(self, pos):
        if self._grabbed is not None:
            return self._grabbed
        shape = self.shape_at(pos)
        if shape is None:
            return None
        self._grab_body.position = pos
        anchor = shape.body.world_to_local(pos)
        joint = pymunk.PivotJoint(self._grab_body, shape.body, (0, 0), anchor)
        joint.max_force = 50000 * shape.body.mass
        joint.error_bias = (1 - 0.15) ** 60
        self.space.add(joint)
        self._grab_joint, self._grabbed = joint, shape
        self.stats['grabs'] += 1
        return shape

    def release(self):
        if self._grab_joint is not None:
            self.space.remove(self._grab_joint)
        self._grab_joint, self._grabbed = None, None

    @property
    def grabbed(self):
        return self._grabbed

    def launch(self, launcher):
        power = config.LAUNCH_MIN_SPEED + launcher.charge * (config.LAUNCH_MAX_SPEED - config.LAUNCH_MIN_SPEED)
        ball = self.add_ball(launcher.muzzle, radius=14, mass=0.6, kind='projectile')
        ball.body.velocity = pymunk.Vec2d(math.cos(launcher.angle), math.sin(launcher.angle)) * power
        launcher.charge = 0.0
        self.stats['launched'] += 1
        return ball

    def nearest_launcher(self, pos):
        if not self.launchers:
            return None
        return min(self.launchers, key=lambda l: (l.position - pymunk.Vec2d(*pos)).length)

    def clear(self):
        self.release()
        for shape in list(self.colors):
            self.space.remove(shape)
            if shape.body is not self.space.static_body:
                self.space.remove(shape.body)
            del self.colors[shape]
        self.kinds.clear()
        self.anchors.clear()
        self.launchers.clear()
        self.selected = None

    # Simulation ----------------------------------------------------------------
    def step(self, dt):
        if self.paused:
            return
        for _ in range(2):
            self.space.step(dt / 2)
        # Remove bodies that left the screen.
        for shape in list(self.colors):
            body = shape.body
            if body.body_type == pymunk.Body.DYNAMIC and (body.position.y > self.height + 200
                                                          or not -200 < body.position.x < self.width + 200):
                if shape is self._grabbed:
                    self.release()
                self._remove(shape)