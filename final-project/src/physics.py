"""2D rigid-body world built on Pymunk."""
import math
import random

import pymunk

from . import config

DYNAMIC_COLORS = [(47, 65, 86), (86, 124, 141), (196, 132, 108), (221, 185, 143),
                  (143, 176, 198)]
STATIC_COLOR = (120, 139, 156)

# Object sizes, shared with the renderer for placement previews.
BALL_RADIUS = 22
BLOCK_SIZE = (60, 60)
RAMP_SIZE = (240, 120)
PLATFORM_LENGTH = 260
PICK_RADIUS = 30
FLOOR_CLEARANCE = {'ball': BALL_RADIUS, 'block': BLOCK_SIZE[1] / 2, 'ramp': RAMP_SIZE[1] / 2, 'platform': 8,
                   'launcher': 22}
DEFAULT_WIDTH = {'ramp': RAMP_SIZE[0], 'platform': PLATFORM_LENGTH}
LEG_RADIUS = 3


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

    def tilt(self, delta):
        """Raise (delta > 0) or lower the barrel, keeping the side it faces."""
        facing = 1 if math.cos(self.angle) >= 0 else -1
        elevation = math.atan2(-math.sin(self.angle), abs(math.cos(self.angle))) + delta
        elevation = min(math.pi / 2 - 0.05, max(-0.35, elevation))
        self.angle = math.atan2(-math.sin(elevation), facing * math.cos(elevation))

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
        self.legs = {}           # platform -> the leg segments that hold it up
        self.sockets = {}        # spatial hash: grid cell -> [(point, shape, end)] where pieces join
        self.joins = {}          # join graph: ramp/platform -> {joined piece: 'L' | 'R'}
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
                extra['width'] = shape.width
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

    def add_ramp(self, pos, size=RAMP_SIZE, color=None, count=True, flip=False, width=None):
        x, y = pos
        width, height = width or size[0], size[1]
        bottom = max(y + height / 2, self.floor)   # base on the floor: side and slope grow with height
        tip = x - width / 2 if flip else x + width / 2
        verts = [(x - width / 2, bottom), (x + width / 2, bottom),
                 (tip, y - height / 2)]
        shape = pymunk.Poly(self.space.static_body, verts)
        shape.flipped = flip
        shape.width = width
        shape.friction, shape.elasticity = 0.6, 0.2
        self.space.add(shape)
        self._add_sockets(shape, 'ramp', [((tip, y - height / 2), 'R' if flip else 'L')])
        return self._register(shape, 'ramp', color or STATIC_COLOR, count, anchor=pos)

    def add_platform(self, pos, length=PLATFORM_LENGTH, color=None, count=True, width=None):
        x, y = pos
        length = width or length
        shape = pymunk.Segment(self.space.static_body, (x - length / 2, y), (x + length / 2, y), 8)
        shape.width = length
        shape.friction, shape.elasticity = 0.9, 0.3
        self.space.add(shape)
        self._add_legs(shape, (x - length / 2 + 22, x + length / 2 - 22), y + 8)
        self._add_sockets(shape, 'platform', [((x - length / 2, y - 8), 'L'), ((x + length / 2, y - 8), 'R')])
        return self._register(shape, 'platform', color or STATIC_COLOR, count, anchor=pos)

    def add(self, kind, pos, color=None, count=True, **extra):
        """Create an object of the given kind at pos."""
        if kind in DEFAULT_WIDTH:
            pos = self.snap(kind, pos, extra.get('width'), extra.get('flip', False))
        pos = (pos[0], min(pos[1], self.floor - FLOOR_CLEARANCE[kind]))
        return getattr(self, f'add_{kind}')(pos, color=color, count=count, **extra)

    def _add_legs(self, shape, xs, top):
        """Legs from the underside of a platform down to the floor, so it never floats."""
        self.legs[shape] = []
        if self.floor - top < 2:
            return
        for x in xs:
            leg = pymunk.Segment(self.space.static_body, (x, top), (x, self.floor), LEG_RADIUS)
            leg.friction, leg.elasticity = 0.8, 0.2
            self.space.add(leg)
            self.legs[shape].append(leg)

    def snap_width(self, kind, width=None):
        """Round a ramp or platform width to the grid, within config.WIDTH_RANGE."""
        lo, hi = config.WIDTH_RANGE
        width = DEFAULT_WIDTH[kind] if width is None else width
        return min(hi, max(lo, round(width / config.SNAP_GRID) * config.SNAP_GRID))

    def snap(self, kind, pos, width=None, flip=False):
        """Snap a ramp or platform centre to the grid, onto the floor when close, a ramp's top
        onto a platform's end, inside the walls."""
        if kind == 'launcher':
            return self._snap_launcher(pos)
        if kind not in DEFAULT_WIDTH:
            return pos
        half_w, half_h = self.snap_width(kind, width) / 2, FLOOR_CLEARANCE[kind]
        g = config.SNAP_GRID
        x, y = round((pos[0] - half_w) / g) * g + half_w, round(pos[1] / g) * g   # left edge on the grid
        if self.floor - (y + half_h) < config.SNAP_FLOOR:
            y = self.floor - half_h
        x, y = self._join(kind, (x, y), half_w * 2, flip)
        return (min(max(x, half_w), self.width - half_w), y)

    # Joining ramps and platforms -------------------------------------------------
    # Each piece has sockets: a ramp's top, a platform's two top ends. A socket's end
    # ('L' or 'R') says which platform end it fits: a ramp rising to the right meets a
    # platform's left end. Sockets live in a spatial hash, so finding the nearest one
    # checks the 3x3 cells around a point instead of every piece.
    def _cell(self, point):
        return int(point[0] // config.SNAP_JOIN), int(point[1] // config.SNAP_JOIN)

    def _nearest_socket(self, point, end, want, radius=config.SNAP_JOIN):
        """Closest socket with this end on a piece of kind `want`, within radius, or None."""
        cx, cy = self._cell(point)
        best, found = radius, None
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for socket in self.sockets.get((cx + dx, cy + dy), ()):
                    if socket[2] == end and self.kinds.get(socket[1]) == want:
                        gap = math.dist(point, socket[0])
                        if gap <= best:
                            best, found = gap, socket
        return found

    def _add_sockets(self, shape, kind, sockets):
        """Put a new piece's sockets in the hash and record what it already touches."""
        self.joins[shape] = {}
        shape.cells = [self._cell(point) for point, _ in sockets]   # so removal only visits these
        want = 'platform' if kind == 'ramp' else 'ramp'
        for point, end in sockets:
            self.sockets.setdefault(self._cell(point), []).append((point, shape, end))
            match = self._nearest_socket(point, end, want, radius=1)
            if match:
                self.joins[shape][match[1]] = self.joins[match[1]][shape] = end

    def _snap_launcher(self, pos):
        """Grid, then sit on the floor or on a platform when close, inside the walls."""
        g, r = config.SNAP_GRID, FLOOR_CLEARANCE['launcher']
        x, y = round(pos[0] / g) * g, round(pos[1] / g) * g
        best, rest = config.SNAP_JOIN, None
        if self.floor - (y + r) < config.SNAP_FLOOR:
            best, rest = abs(self.floor - (y + r)), self.floor
        for shape in self.joins:                          # ramps and platforms; platforms hold it
            if self.kinds.get(shape) != 'platform' or not shape.a.x <= x <= shape.b.x:
                continue
            top = shape.a.y - shape.radius
            if abs(top - (y + r)) <= best:
                best, rest = abs(top - (y + r)), top
        if rest is not None:
            y = rest - r
        return (min(max(x, r), self.width - r), min(y, self.floor - r))

    def _remove_sockets(self, shape):
        for cell in set(getattr(shape, 'cells', ())):
            self.sockets[cell] = [s for s in self.sockets.get(cell, ()) if s[1] is not shape]
            if not self.sockets[cell]:
                del self.sockets[cell]
        for other in self.joins.pop(shape, {}):
            self.joins.get(other, {}).pop(shape, None)

    def _join(self, kind, pos, width, flip):
        """Move a ramp or platform so a socket meets the nearest matching one."""
        x, y = pos
        if kind == 'ramp':
            end = 'R' if flip else 'L'
            tip = (x - width / 2 if flip else x + width / 2, y - RAMP_SIZE[1] / 2)
            match = self._nearest_socket(tip, end, 'platform')
            if match:
                tx, ty = match[0]
                return tx + (width / 2 if flip else -width / 2), ty + RAMP_SIZE[1] / 2
        elif kind == 'platform':
            best = None
            for end, side in (('L', -1), ('R', 1)):
                point = (x + side * width / 2, y - 8)
                match = self._nearest_socket(point, end, 'ramp')
                if match and (best is None or math.dist(point, match[0]) < best[0]):
                    best = (math.dist(point, match[0]), match[0][0] - side * width / 2, match[0][1] + 8)
            if best:
                return best[1], best[2]
        return pos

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
        for leg in self.legs.pop(shape, []):
            self.space.remove(leg)
        self._remove_sockets(shape)

    # Build-mode move: lift an object out of the world and put it back elsewhere.
    def pick_up(self, pos, launchers_only=False):
        """Remove the object nearest pos (balls, blocks, ramps, platforms).

        Returns a description that `put_down` uses to re-create it, or None.
        """
        launcher = self.nearest_launcher(pos)
        if launcher and (launcher.position - pymunk.Vec2d(*pos)).length <= 22 + PICK_RADIUS / 2:
            self.launchers.remove(launcher)                # launchers move too (the same object comes back)
            centre = tuple(launcher.position)
            return dict(kind='launcher', launcher=launcher, color=None, flip=False, width=None,
                        offset=(centre[0] - pos[0], centre[1] - pos[1]), origin=centre)
        if launchers_only:
            return None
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
                    flip=getattr(shape, 'flipped', False), width=getattr(shape, 'width', None))
        self._remove(shape)
        return item

    def put_down(self, item, pos):
        """Re-create a picked-up object at pos (keeping the grab offset)."""
        x, y = pos[0] + item['offset'][0], pos[1] + item['offset'][1]
        if item['kind'] == 'launcher':
            item['launcher'].position = pymunk.Vec2d(*self.snap('launcher', (x, y)))
            self.launchers.append(item['launcher'])
            return item['launcher']
        extra = {'flip': item.get('flip', False)} if item['kind'] == 'ramp' else {}
        if item['kind'] in DEFAULT_WIDTH:
            extra['width'] = item.get('width')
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
        for legs in self.legs.values():
            self.space.remove(*legs)
        self.legs.clear()
        self.sockets.clear()
        self.joins.clear()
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