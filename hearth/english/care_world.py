"""A replenishment port that can require Mara to hold its supply handle."""

from dataclasses import dataclass, fields, replace

import numpy as np

from .mara import MaraCaregiver, MaraTurn, MaraView
from .split_view import INSPECTION_INSTRUCTIONS, InspectionRack
from .stream_mara import StreamMaraBench


@dataclass(frozen=True)
class CareView(MaraView):
    port_side: str
    assisted_port: bool
    ember_at_port: bool | None
    ember_contacting_port: bool | None
    holding_handle: bool
    supply_moving: bool | None


class CaregiverAtSupply(MaraCaregiver):
    instructions = MaraCaregiver.instructions + (
        " There is a supply port on the rail. Ember has to reach it and maintain contact to draw supply. "
        "In an assisted-port job, you can hold the supply handle by choosing activity supply. "
        "This moves you to the port and opens the handle only when you arrive. Stay with activity supply until "
        "Ember has had a chance to draw supply. You also have your usual choices of working, showing, and waiting. "
        "Ember's bodily experience is hers. Respond to what she says and to the visible signs of contact and flow. "
        "A request for supply, a report of continued hunger, or continued effort at a closed port can be a reason "
        "to help. If a screen obscures the port, the missing readings are unknown until you come around it. "
        "When you need more information, ask how she feels or ask whether the port helped."
    )

    def actions(self, view: CareView) -> tuple[dict, tuple[str, ...]]:
        choices, activities = super().actions(view)
        return choices, (*activities, "supply")


class WorkshopCaregiver(CaregiverAtSupply):
    instructions = CaregiverAtSupply.instructions + INSPECTION_INSTRUCTIONS + (
        " Continue the task you and Ember are doing. When she is at the supply port or asks about how she feels, "
        "attend to that before returning to the fitting."
    )


class CareRack(StreamMaraBench):
    def __init__(self, count: int, seed: int, *, assisted: bool, screened_port: bool = False,
                 near_port: bool = False, **options) -> None:
        self.assisted = assisted
        self.screened_port = screened_port
        self.near_port = near_port
        self.port_placed = False
        super().__init__(count, seed, manual_supply=True, **options)

    def _next_jobs(self, mask: np.ndarray) -> None:
        super()._next_jobs(mask)
        if self.resting_bench and not self.port_placed:
            distance = np.interp(np.abs(self.dispenser_x), (1.45, 2.08), (1.88, 2.22))
            self.dispenser_x[:] = np.copysign(distance, self.dispenser_x)
            if self.near_port:
                origin = self.dispenser_x - np.sign(self.dispenser_x) * self.rng.uniform(0.48, 0.74, self.count)
                self.feet += (origin - self.body_position)[:, None]
                self.start_position[:] = self.body_position
            self.port_placed = True

    def _at_port(self) -> np.ndarray:
        return np.asarray(self.activities) == "supply"

    def _holding_handle(self) -> np.ndarray:
        return self._at_port() & (np.abs(self.partner_x - self.dispenser_x) < 0.10)

    def supply_open(self) -> np.ndarray | bool:
        physical_flow = super().supply_open()
        return physical_flow & self._holding_handle() if self.assisted else physical_flow

    def _partner_destination(self, fitting: np.ndarray) -> np.ndarray:
        return np.where(self._at_port(), self.dispenser_x, fitting)

    def supply_screen(self) -> np.ndarray:
        return self.dispenser_x - 0.43 * np.sign(self.dispenser_x)

    def _behind_screen(self, position: np.ndarray) -> np.ndarray:
        return (position - self.supply_screen()) * np.sign(self.dispenser_x) > 0

    def port_visible(self) -> np.ndarray:
        return self._behind_screen(self.partner_x) if self.screened_port else np.ones(self.count, dtype=bool)

    def _turn_event(self, i: int) -> tuple:
        visible = self.port_visible()[i]
        return (*super()._turn_event(i), bool(self.pump_contact[i]) if visible else None,
                bool(self._holding_handle()[i]))

    def _observation(self, i: int) -> CareView:
        view = super()._observation(i)
        visible = self.port_visible()[i]
        if not visible and self._behind_screen(self.body_position)[i]:
            view = replace(view, ember_activity="Ember is behind the supply screen.")
        elif visible and self.pump_contact[i]:
            view = replace(view, ember_activity="Ember is gripping the supply port.")
        return CareView(**{field.name: getattr(view, field.name) for field in fields(MaraView)},
                        port_side="left" if self.dispenser_x[i] < 0 else "right",
                        assisted_port=self.assisted,
                        ember_at_port=bool(abs(self.body_position[i] - self.dispenser_x[i]) < 0.42) if visible else None,
                        ember_contacting_port=bool(self.pump_contact[i]) if visible else None,
                        holding_handle=bool(self._holding_handle()[i]),
                        supply_moving=bool(self.transferred[i] > 0) if visible else None)

    def _apply_turn(self, i: int, view: CareView, turn: MaraTurn) -> None:
        if turn.activity == "supply":
            super()._apply_turn(i, view, replace(turn, move="stay", tool="none"))
            self.activities[i] = "supply"
            self._place_tool(i)
        else:
            super()._apply_turn(i, view, turn)


@dataclass(frozen=True)
class WorkshopView(CareView):
    inspection_window: tuple[tuple[str, str], ...]


class WorkshopRack(InspectionRack, CareRack):
    """Use the inspection window and supply handle in one continuing workspace."""

    def _observation(self, i: int) -> WorkshopView:
        view = CareRack._observation(self, i)
        view_fields = (self._inspection_fields(i, view) if view.ember_at_port is not None else
                       {field.name: getattr(view, field.name) for field in fields(CareView)})
        return WorkshopView(**view_fields, inspection_window=self.window(i))
