"""A continuing physical town with local sight, sound, and public writing."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .english.hearing_stream import Microphone, TICK_SAMPLES


WIDTH, HEIGHT, VIEW = 31, 19, 9
HALF_VIEW = VIEW // 2
MOVES = np.array(((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)), dtype=np.float32)
PALETTE = np.array(((49, 70, 58), (122, 112, 89), (78, 85, 82), (87, 92, 84),
                    (111, 85, 62), (91, 76, 107), (87, 108, 100)), dtype=np.uint8)
ITEM_LIGHT = {"red apple": (215, 88, 76), "green apple": (145, 190, 97), "blue spool": (110, 176, 225),
              "bread": (221, 178, 115), "violet spool": (183, 142, 228)}
LANTERN_LIGHT = np.array((247, 222, 147), dtype=np.float32)


@dataclass(frozen=True)
class Place:
    name: str
    bounds: tuple[int, int, int, int]
    door: tuple[int, int]
    sign: tuple[int, int]
    color: int


PLACES = (
    Place("Workshop", (1, 1, 10, 7), (10, 5), (11, 5), 3),
    Place("Market", (20, 1, 29, 7), (20, 5), (19, 5), 4),
    Place("Library", (1, 11, 10, 17), (10, 13), (11, 13), 5),
    Place("Kitchen", (20, 11, 29, 17), (20, 13), (19, 13), 6),
)
SQUARE = (15, 9)


def cell(position):
    return np.floor(np.asarray(position) + 0.5).astype(int)


class Streets:
    def __init__(self):
        tiles = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        tiles[1:-1, 11:20] = 1
        tiles[8:11, 1:-1] = 1
        tiles[[0, -1], :] = tiles[:, [0, -1]] = 2
        for place in PLACES:
            x0, y0, x1, y1 = place.bounds
            tiles[y0:y1 + 1, x0:x1 + 1] = 2
            tiles[y0 + 1:y1, x0 + 1:x1] = place.color
            x, y = place.door
            tiles[y, x] = place.color
        self.tiles = tiles
        self.solid = tiles == 2
        self.offsets = np.stack(np.meshgrid(np.arange(-HALF_VIEW, HALF_VIEW + 1),
                                            np.arange(-HALF_VIEW, HALF_VIEW + 1)), axis=-1)
        origins = np.stack(np.meshgrid(np.arange(WIDTH), np.arange(HEIGHT)), axis=-1)[:, :, None, None]
        self.visible = self._visible(origins, self.offsets, through_endpoint=False)

    def blocked(self, positions: np.ndarray) -> np.ndarray:
        xy = cell(positions)
        x, y = xy[..., 0], xy[..., 1]
        bounded = (x >= 0) & (x < WIDTH) & (y >= 0) & (y < HEIGHT)
        return ~bounded | self.solid[np.clip(y, 0, HEIGHT - 1), np.clip(x, 0, WIDTH - 1)]

    def _visible(self, origin, offset, *, through_endpoint=True):
        result = np.ones(np.broadcast_shapes(origin.shape[:-1], offset.shape[:-1]), dtype=bool)
        destination = cell(origin + offset)
        for fraction in np.linspace(0.13, 0.87, 7):
            halfway = cell(origin + offset * fraction)
            wall = self.blocked(halfway)
            if not through_endpoint:
                wall &= (halfway != destination).any(-1)
            result &= ~wall
        return result

    def can_sense(self, origin, end, reach):
        shift = np.asarray(end) - origin
        return float(shift @ shift) <= reach * reach and bool(self._visible(origin, shift))

    @staticmethod
    def name_at(position):
        x, y = cell(position)
        for place in PLACES:
            x0, y0, x1, y1 = place.bounds
            if x0 <= x <= x1 and y0 <= y <= y1:
                return place.name
        return "Square" if 11 <= x <= 19 and 7 <= y <= 11 else "Street"

    def lens(self, positions, lamps, picture=None):
        center = cell(positions)
        x, y = center[:, 0], center[:, 1]
        sight = self.visible[y, x]
        drawn = center[:, None, None, :] + self.offsets
        view_x = drawn[..., 0].clip(0, WIDTH - 1)
        view_y = drawn[..., 1].clip(0, HEIGHT - 1)
        surroundings = PALETTE[self.tiles] if picture is None else picture
        rgb = surroundings[view_y, view_x].astype(np.float32)
        shift = drawn - lamps[:, None, None, :]
        distance2 = (shift * shift).sum(-1)
        sources = cell(np.where(np.isfinite(lamps), lamps, positions + VIEW)) - center
        in_view = (abs(sources) <= HALF_VIEW).all(-1)
        sx, sy = (np.clip(sources + HALF_VIEW, 0, VIEW - 1).T)
        source_visible = in_view & sight[np.arange(len(x)), sy, sx]
        glow = np.exp(-0.32 * np.nan_to_num(distance2, nan=10_000)).astype(np.float32)
        glow *= (distance2 < 17) & sight & source_visible[:, None, None]
        rgb = rgb * (1 - 0.45 * glow[..., None]) + 0.45 * glow[..., None] * LANTERN_LIGHT
        rgb *= sight[..., None]
        return rgb.astype(np.uint8), glow


def move(streets, positions, velocity, keys, reserve):
    strength = 0.58 + 0.42 * np.minimum(1, reserve / 25)
    impulse = MOVES[keys] * (0.17 * strength[:, None])
    traveling = velocity * 0.58 + impulse
    sliding = positions + traveling
    blocked = streets.blocked(sliding)
    velocity[:] = np.where(blocked[:, None], 0, traveling)
    positions += velocity
    return blocked


@dataclass
class Item:
    name: str
    position: np.ndarray
    holder: str | None = None
    edible: bool = False
    eaten: bool = False


@dataclass(frozen=True)
class Inscription:
    position: tuple[int, int]
    words: str


@dataclass(frozen=True)
class Senses:
    light: np.ndarray
    glow: np.ndarray
    hearing: np.ndarray
    body: np.ndarray
    writing: tuple[bytes, ...]
    support: float = 0.0


@dataclass(frozen=True)
class Observation:
    place: str
    company: tuple[str, ...]
    things: tuple[tuple[str, int], ...]
    writing: tuple[str, ...]


class Town:
    """World truth is available to the observer. The learner receives Senses."""

    def __init__(self, seed: int, *, streets: Streets | None = None):
        rng = np.random.default_rng(seed)
        self.streets = streets if streets is not None else Streets()
        self.position = np.array([SQUARE], dtype=np.float32)
        self.velocity = np.zeros_like(self.position)
        self.reserve = np.array([73.0], dtype=np.float32)
        self.sensation = 0.04
        self.jaw = 0.0
        self.bump = False
        self.taste = 0.0
        self.held = None
        self.clock = 0
        self.lamp = None
        self.support_position = None
        self.support = 0.0
        self.gestures = {}
        self.microphone = Microphone()
        self.sound = np.zeros(TICK_SAMPLES, dtype=np.float32)
        self.items = [Item(name, np.asarray((x, y), dtype=np.float32), edible=edible)
                      for name, x, y, edible in (
                          ("blue spool", 4, 3, False), ("blue spool", 5, 3, False),
                          ("violet spool", 6, 3, False), ("bread", 24, 14, True), ("bread", 25, 14, True))]
        for i, x in enumerate(range(22, 28)):
            variety = "red apple" if rng.integers(0, 3) else "green apple"
            self.items.append(Item(variety, np.asarray((x, 4 + i % 2), dtype=np.float32), edible=True))
        self.signs = [Inscription(place.sign, place.name) for place in PLACES]
        self.signs.extend((Inscription(SQUARE, "Town square"),
                           Inscription((4, 13), "Library story hour. Imagine a fox who owns the moon.")))

    @property
    def ember(self):
        return self.position[0]

    def visible_text(self, position):
        return tuple(sign.words for sign in self.signs if self.streets.can_sense(position, sign.position, 2.8))

    def can_hear(self, source, listener):
        return self.streets.can_sense(source, listener, 5.7)

    def observe(self, people=()):
        picture = PALETTE[self.streets.tiles].copy()
        for origin, target, expiry in self.gestures.values():
            delta = target - origin
            distance = np.linalg.norm(delta)
            if self.clock >= expiry or distance < 0.5:
                continue
            for reach in (0.8, 1.45):
                if reach >= distance:
                    continue
                hand = origin + delta * (reach / distance)
                if self.streets.can_sense(origin, hand, 1.5):
                    x, y = cell(hand)
                    picture[y, x] = (218, 181, 150)
        for item in self.items:
            if not item.eaten and item.holder is None:
                x, y = cell(item.position)
                picture[y, x] = ITEM_LIGHT[item.name]
        for _, position, color in people:
            x, y = cell(position)
            picture[y, x] = color
        lamp = self.lamp if self.lamp is not None else (np.nan, np.nan)
        vision, glow = self.streets.lens(self.position, np.asarray([lamp]), picture)
        sensed = np.asarray([*self.velocity[0], self.jaw, self.held is not None,
                             self.sensation, self.bump, self.taste], dtype=np.float32)
        return Senses(vision[0], glow[0], self.microphone.history.copy(), sensed,
                      tuple(line.encode() for line in self.visible_text(self.ember)), self.support)

    def local(self, position, people=()):
        counts = {}
        for item in self.items:
            if not item.eaten and item.holder is None and self.streets.can_sense(position, item.position, 4.8):
                counts[item.name] = counts.get(item.name, 0) + 1
        company = tuple(name for name, xy, _ in people if self.streets.can_sense(position, xy, 4.8))
        return Observation(self.streets.name_at(position), company, tuple(sorted(counts.items())), self.visible_text(position))

    def nearest(self, position, *, name=None, distance=0.72):
        choices = [(float(np.linalg.norm(item.position - position)), i) for i, item in enumerate(self.items)
                   if not item.eaten and item.holder is None and (name is None or item.name == name)
                   and self.streets.can_sense(position, item.position, distance)]
        return min(choices)[1] if choices else None

    def step(self, walking: int, squeeze: float, sound: np.ndarray | None = None):
        self.clock += 1
        supported = self.support_position is not None
        self.support += 0.28 * (supported - self.support)
        if supported:
            self.velocity[0] = self.support_position - self.ember
            self.position[0] = self.support_position
            self.bump = False
        else:
            self.bump = bool(move(self.streets, self.position, self.velocity, np.array([walking]), self.reserve)[0])
        self.jaw = float(np.clip(0.76 * self.jaw + 0.24 * squeeze, 0, 1))
        self.taste *= 0.76
        self.reserve[:] = np.maximum(0, self.reserve - 0.04 - 0.22 * np.linalg.norm(self.velocity[0]))
        if self.held is not None:
            carried = self.items[self.held]
            carried.position[:] = self.ember
            if self.jaw < 0.26:
                carried.holder = None
                self.held = None
            elif carried.edible and self.jaw > 0.84:
                carried.eaten = True
                carried.holder = None
                self.held = None
                self.taste = 1.0
                self.reserve[:] = np.minimum(100, self.reserve + (26 if carried.name == "bread" else 17))
        elif self.jaw > 0.57:
            self.held = self.nearest(self.ember)
            if self.held is not None:
                self.items[self.held].holder = "Ember"
        appetite = float(np.clip((75 - self.reserve[0]) / 52, 0, 1))
        self.sensation += 0.18 * (appetite - self.sensation)
        self.sound[:] = 0 if sound is None else sound
        self.microphone.advance(self.sound)

    def route(self, position, destination):
        """Plan a resident's walk on the public street map."""
        origin = tuple(cell(position))
        queue = deque([origin])
        previous = {origin: None}
        while queue:
            x, y = queue.popleft()
            if (x, y) == destination:
                track = []
                stop = destination
                while stop != origin:
                    track.append(stop)
                    stop = previous[stop]
                return deque(reversed(track))
            for candidate in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if candidate not in previous and not self.streets.solid[candidate[1], candidate[0]]:
                    previous[candidate] = (x, y)
                    queue.append(candidate)
        return deque()
