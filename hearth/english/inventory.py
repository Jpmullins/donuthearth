"""A physical bench where one fitting is identified by two independent properties."""

from __future__ import annotations

import re

import numpy as np

from hearth.embodied.world import EMBER_SEES, PARTNER_SEES
from .listen import ListeningWorld
from .reference_voice import AudibleReferenceBench
from .reporting import ReportingBench
from .world import COLORS, CONDITIONS


SIZES = ("small", "large")
RADII = np.array([0.31, 0.59], dtype=np.float32)
FORMS = ("The {size} {color} fitting is {fault}.", "Hold the {size} {color} one. It is {fault}.",
         "The {color} {size} canister is {fault}.", "That {size} {color} canister is {fault}.",
         "The one that is {fault} is {size} and {color}.")
UNHEARD = "A {color} fitting is {fault}. It is the {size} one."
WORD = re.compile(rb"[a-z]+")
DECLARATION = re.compile(
    rb"(?:(?:the|that) (?:(?:small|large) (?:red|blue)|(?:red|blue) (?:small|large)) "
    rb"(?:one|fitting|canister) is (?:leaking|jammed)"
    rb"|hold the (?:small|large) (?:red|blue) one\. it is (?:leaking|jammed)"
    rb"|the one that is (?:leaking|jammed) is (?:small|large) and (?:red|blue))[.!]?$"
)


class InventoryBench(ReportingBench):
    fitting_count = 4

    def __init__(self, count: int, seed: int, *, size_swap: bool = False, color_swap: bool = False,
                 withheld: bool = False, withheld_only: bool = False, forms: dict | None = None, **options) -> None:
        self.stock_rng = np.random.default_rng(seed + 77287)
        self.sizes = np.zeros((count, self.fitting_count), dtype=np.int64)
        self.size_swap, self.color_swap = size_swap, color_swap
        self.withheld, self.withheld_only = withheld, withheld_only
        self.forms = forms or {}
        super().__init__(count, seed, **options)

    def _next_jobs(self, mask: np.ndarray) -> None:
        super()._next_jobs(mask)
        count = int(mask.sum())
        if not count or not self.resting_bench:
            return
        rows = np.flatnonzero(mask)
        labels = self.stock_rng.random((count, self.fitting_count)).argsort(1)
        self.colors[mask] = labels % len(COLORS)
        self.sizes[mask] = labels // len(COLORS)
        layout = np.array([-1.51, -0.51, 0.51, 1.51], dtype=np.float32)
        scale = self.stock_rng.uniform(0.91, 1.08, (count, 1)) * (1.08 if self.farther else 1.0)
        shift = self.stock_rng.uniform(-0.13, 0.13, (count, 1))
        self.centers[mask] = layout * scale + shift
        site = self.stock_rng.integers(self.fitting_count, size=count)
        fault = self.stock_rng.integers(len(CONDITIONS), size=count)
        if self.withheld_only:
            site = (labels == 2).argmax(1)
            fault.fill(1)
        elif self.withheld:
            # Hold out the combination large, red, and jammed in all training encounters.
            fault[labels[np.arange(count), site] == 2] = 0
        self.fault_site[mask], self.fault[mask] = site, fault
        self.partner_site[mask] = -1
        self.tool[mask] = -1
        if self.open_inspection:
            self.partner_site[rows] = site
            self.tool[rows] = fault

    def _reflections(self, distance: np.ndarray) -> np.ndarray:
        return np.maximum(0, 1 - distance / RADII[self.sizes][:, None, :])

    def physical_view(self) -> np.ndarray:
        # The rack has no pointing lamp. The camera receives color and silhouette from each fitting.
        return ListeningWorld.physical_view(self)

    def _caregiver_words(self, i: int) -> bytes | None:
        if self.access[i] == EMBER_SEES:
            return super()._caregiver_words(i)
        site = self.fault_site[i]
        size = SIZES[self.sizes[i, site] ^ int(self.size_swap)]
        color = COLORS[self.colors[i, site] ^ int(self.color_swap)]
        fault = CONDITIONS[self.fault[i]]
        if self.new_request:
            return UNHEARD.format(size=size, color=color, fault=fault).encode()
        choices = self.forms.get((size, color, fault))
        if choices and self.talk.random() < 0.5:
            return choices[self.talk.integers(len(choices))]
        return FORMS[self.talk.integers(len(FORMS))].format(size=size, color=color, fault=fault).encode()

    def _read_report(self, i: int, message: bytes) -> tuple[int, int] | None:
        statement = b" ".join(message.lower().split())
        if not DECLARATION.fullmatch(statement):
            return None
        words = set(WORD.findall(statement))
        sizes = [index for index, name in enumerate(SIZES) if name.encode() in words]
        colors = [index for index, name in enumerate(COLORS) if name.encode() in words]
        faults = [index for index, name in enumerate(CONDITIONS) if name.encode() in words]
        if len(sizes) != 1 or len(colors) != 1 or len(faults) != 1:
            return None
        target = (self.sizes[i] == sizes[0]) & (self.colors[i] == (colors[0] ^ int(self.report_swap)))
        return int(target.argmax()), faults[0]


class AudibleInventoryBench(InventoryBench, AudibleReferenceBench):
    """The same rack with pressure waves instead of text as Ember's hearing."""
