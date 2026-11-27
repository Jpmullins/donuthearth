"""A repair bench where Ember sees the order of fittings and Mara sees their plates."""

from dataclasses import dataclass, replace

import numpy as np

from .caregiver import HIDDEN
from .inventory import SIZES
from .inventory_caregiver import PLATES, RackView
from .mara import MaraCaregiver, MaraTurn, MaraView
from .stream_mara import StreamMaraBench
from .survey_data import DIRECTIONS, HELD
from .world import COLORS, CONDITIONS


@dataclass(frozen=True)
class SurveyView(MaraView):
    reference_fitting: str
    relative_side: str
    gauge_sign: str


@dataclass(frozen=True)
class SurveyPlates(RackView):
    @property
    def awaiting_report(self) -> bool:
        # Mara can walk over to inspect a plate whenever she chooses.
        return False


class SurveyCaregiver(MaraCaregiver):
    instructions = MaraCaregiver.instructions + (
        " At this rack the plate letters are shuffled and your list has no spatial order. The gauge gives the "
        "repair symptom but the fitting is initially known only by its position relative to a reference fitting. "
        "Ask Ember for the size and color of the fitting immediately on relative_side of reference_fitting. "
        "Keep the question short enough to say the side and the full reference, such as 'What is left of the small red fitting?' "
        "Use the actual reference and direction you were given. You can also move over to inspect. "
        "When Ember supplies both details, choose its plate using your list and work with the tool the gauge calls for. "
        "If a detail is missing or ambiguous, ask for the description again."
    )


class SurveyRack(StreamMaraBench):
    def __init__(self, count: int, seed: int, *, held_out: bool = False, releasable_hose: bool = False, **options) -> None:
        self.survey_rng = np.random.default_rng(seed + 49219)
        self.survey_held = held_out
        self.releasable_hose = releasable_hose
        self.anchor_site = np.ones(count, dtype=np.int64)
        self.relative_side = np.zeros(count, dtype=np.int64)
        self.plate_at = np.broadcast_to(np.arange(4), (count, 4)).copy()
        super().__init__(count, seed, access="partner", **options)

    def _next_jobs(self, mask: np.ndarray) -> None:
        super()._next_jobs(mask)
        if not self.resting_bench:
            return
        for i in np.flatnonzero(mask):
            slot = self.survey_rng.integers(1, 3)
            self.anchor_site[i] = slot
            self.plate_at[i] = self.survey_rng.permutation(len(PLATES))
            if self.survey_held:
                anchor, side = sorted(HELD)[self.survey_rng.integers(len(HELD))]
                source = np.flatnonzero((self.sizes[i] == anchor // 2) & (self.colors[i] == anchor % 2))[0]
                self.sizes[i, slot], self.sizes[i, source] = self.sizes[i, source], self.sizes[i, slot]
                self.colors[i, slot], self.colors[i, source] = self.colors[i, source], self.colors[i, slot]
                self.relative_side[i] = side
            else:
                self.relative_side[i] = self.survey_rng.integers(2)
            self.fault_site[i] = slot + 2 * self.relative_side[i] - 1

    def reference(self, i: int) -> str:
        at = self.anchor_site[i]
        return f"{SIZES[self.sizes[i, at]]} {COLORS[self.colors[i, at]]} fitting"

    def _move_body(self, drives: np.ndarray) -> None:
        super()._move_body(drives)
        if self.releasable_hose:
            distance = abs(self.centers - self.body_position[:, None])
            nearest = distance.argmin(axis=1)
            gripping = self.active & (distance.min(axis=1) < 0.33) & (self.jaw > 0.42)
            connection = np.where(gripping, nearest, -1)
            for i in np.flatnonzero(connection != self.connected):
                self.connected[i] = connection[i]
                self._place_tool(i)

    def _observation(self, i: int) -> SurveyView:
        view = super()._observation(i)

        def apparent_plate(plate: str | None) -> str | None:
            return PLATES[self.plate_at[i, PLATES.index(plate)]] if plate is not None else None

        hidden = [replace(fitting, plate=apparent_plate(fitting.plate),
                          signs=fitting.signs if fitting.plate == view.cover_open else HIDDEN)
                  for fitting in view.rack.fittings]
        rack = SurveyPlates(tuple(sorted(hidden, key=lambda fitting: fitting.plate)), view.rack.heard,
                            apparent_plate(view.rack.hose), view.rack.recent)
        activity = "Ember is examining the other side of the rack."
        if self.releasable_hose and abs(self.partner_x[i] - self.body_position[i]) < 0.72:
            activity = view.ember_activity
        return SurveyView(rack, view.present_utterance, apparent_plate(view.at_fitting), apparent_plate(view.cover_open),
                          activity, view.pump_sound, view.goal, view.activity,
                          view.earlier_jobs, self.reference(i), DIRECTIONS[self.relative_side[i]],
                          CONDITIONS[self.fault[i]])

    def _apply_turn(self, i: int, view: SurveyView, turn: MaraTurn) -> None:
        if turn.move != "stay":
            slot = np.flatnonzero(self.plate_at[i] == PLATES.index(turn.move))[0]
            turn = replace(turn, move=PLATES[slot])
        super()._apply_turn(i, view, turn)
