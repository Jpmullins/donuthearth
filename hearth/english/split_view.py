"""An inspection window gives Mara two signs about a fitting without showing its location."""

from dataclasses import dataclass, fields, replace

import numpy as np

from .inventory import SIZES
from .mara import MaraCaregiver, MaraView
from .stream_mara import StreamMaraBench
from .world import COLORS, CONDITIONS


DETAILS = ("size", "color", "condition")
INSPECTION_INSTRUCTIONS = (
    " Your inspection window shows two qualities of the damaged fitting up close without its position. "
    "Ask Ember for the single quality the inspection_window lacks. State a short question about that quality. "
    "You already know the qualities shown in the window. When Ember supplies the missing detail, "
    "use it with your own view to choose the fitting and the tool. A single word can answer your question. "
    "Start the repair promptly when her answer makes the fitting and problem clear."
)


@dataclass(frozen=True)
class InspectionView(MaraView):
    inspection_window: tuple[tuple[str, str], ...]


class InspectionCaregiver(MaraCaregiver):
    instructions = MaraCaregiver.instructions + INSPECTION_INSTRUCTIONS


class InspectionRack(StreamMaraBench):
    def __init__(self, count: int, seed: int, *, inspection: str, **options) -> None:
        self.window_rng = np.random.default_rng(seed + 266031)
        self.masked = np.zeros(count, dtype=np.int64)
        self.fixed = None if inspection == "mixed" else DETAILS.index(inspection)
        super().__init__(count, seed, access="ember", **options)

    def _next_jobs(self, mask: np.ndarray) -> None:
        super()._next_jobs(mask)
        if self.resting_bench:
            self.masked[mask] = self.window_rng.integers(len(DETAILS), size=int(mask.sum())) if self.fixed is None else self.fixed

    def window(self, i: int) -> tuple[tuple[str, str], ...]:
        fitting = self.fault_site[i]
        cues = (SIZES[self.sizes[i, fitting]], COLORS[self.colors[i, fitting]], CONDITIONS[self.fault[i]])
        return tuple((name, cue) for at, (name, cue) in enumerate(zip(DETAILS, cues, strict=True))
                     if at != self.masked[i])

    def _observation(self, i: int) -> InspectionView:
        view = super()._observation(i)
        return InspectionView(**self._inspection_fields(i, view), inspection_window=self.window(i))

    def _inspection_fields(self, i: int, view: MaraView) -> dict:
        if self.load[i] > 0.42 and not self.pump_contact[i]:
            view = replace(view, ember_activity="Ember is gripping a fitting beyond your window.")
        return {field.name: getattr(view, field.name) for field in fields(view)}
