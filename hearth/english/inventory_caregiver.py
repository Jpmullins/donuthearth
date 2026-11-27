"""Use Luna's observations and speech on the four-fitting workbench."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from urllib.error import URLError

from .caregiver import HIDDEN, TOOLS, CaregiverTurn, ModelCaregiverBench, OpenAICaregiver
from .inventory import AudibleInventoryBench, InventoryBench, SIZES, WORD
from .listen import WIDTH
from .world import COLORS, CONDITIONS


PLATES = ("a", "b", "c", "d")
MOTORS = {"move": ("stay", *PLATES), "point": ("keep",), "tool": ("keep", "none", *TOOLS)}
INSTRUCTIONS = (
    "You and Ember repair fittings together. Ember holds the fitting while you do the repair. "
    "Small and large describe size; red and blue describe color. For a leaking fitting with liquid below it, "
    "use the seal tool. For a rattling or jammed fitting, use the free tool. Use a plate letter only in the "
    "move field, never in what you say. In your speech identify one fitting by its size and color. If asked "
    "to guide Ember, tell her both of those properties and say leaking or jammed. Use natural short English. "
    "Use up to 60 characters, and say an empty string if silence fits. If your view of the fault is blocked, "
    "ask Ember what she sees. After a clear report match the fitting to the size and color she mentioned. "
    "Your move and chosen tool are applied in the physical world. Point always equals keep."
)


@dataclass(frozen=True)
class FittingView:
    plate: str
    size: str
    color: str
    signs: str


@dataclass(frozen=True)
class RackView:
    fittings: tuple[FittingView, ...]
    heard: str
    hose: str | None
    recent: tuple[tuple[str, str], ...] = ()

    @property
    def awaiting_report(self) -> bool:
        return self.fittings[0].signs == HIDDEN and not self.heard


def rack_view(world: InventoryBench, row: int, heard: str = "", recent=()) -> RackView:
    view = [HIDDEN] * world.fitting_count
    if world.teacher_has_view[row]:
        view = ["still and dry"] * world.fitting_count
        view[world.fault_site[row]] = "liquid pooling below it" if world.fault[row] == 0 else "rattling in its collar"
    fittings = tuple(FittingView(plate, SIZES[world.sizes[row, i]], COLORS[world.colors[row, i]], view[i])
                     for i, plate in enumerate(PLATES))
    hose = PLATES[world.connected[row]] if world.connected[row] >= 0 else None
    return RackView(fittings, heard, hose, tuple(recent))


class LunaInventoryCaregiver(OpenAICaregiver):
    def decide(self, view: RackView, style: str = "") -> CaregiverTurn:
        choices = MOTORS
        if view.awaiting_report:
            choices = {**MOTORS, "move": ("stay",), "tool": ("none",)}
        schema = {"type": "object", "additionalProperties": False, "required": [*MOTORS, "say"],
                  "properties": {**{key: {"type": "string", "enum": list(values)} for key, values in choices.items()},
                                 "say": {"type": "string", "maxLength": WIDTH}}}
        task = ("Ask broadly what Ember sees. Leave the choice of fitting open."
                if view.awaiting_report else "Use only this view and what Ember said.")
        return CaregiverTurn.from_response(self.respond(INSTRUCTIONS, task + " " + style + "\n" +
                                                       json.dumps(asdict(view)), schema), choices)


class LunaInventoryBench(ModelCaregiverBench, AudibleInventoryBench):
    def _observation(self, i: int) -> RackView:
        return rack_view(self, i, self.latest[i], self.memory[i][-4:])

    def _apply_turn(self, i: int, view: RackView, turn: CaregiverTurn) -> None:
        if view.awaiting_report:
            return
        if turn.move != "stay":
            self.partner_site[i] = PLATES.index(turn.move)
        if turn.tool != "keep":
            self.pending_tool[i] = TOOLS.index(turn.tool) if turn.tool in TOOLS else -1
        self._place_tool(i)


def collect(model: LunaInventoryCaregiver, count: int, seed: int, *, new_description: bool = False) -> list[dict]:
    world = InventoryBench(count, seed, access="partner", withheld=not new_description,
                           withheld_only=new_description, open_inspection=True)
    styles = ("Ask Ember to grip the fitting.", "Tell Ember where the problem is.",
              "Describe the fault before naming the fitting.", "Name the fitting before mentioning the fault.")

    def example(i: int) -> dict | None:
        view = rack_view(world, i)
        try:
            said = model.decide(view, styles[i % len(styles)])
        except (URLError, OSError, KeyError, ValueError, TypeError, IndexError):
            return None
        target = world.fault_site[i]
        seen = view.fittings[target]
        fault = CONDITIONS[world.fault[i]]
        words = set(WORD.findall(said.say.lower().encode()))
        wanted = {seen.size.encode(), seen.color.encode(), fault.encode()}
        competing = {part.encode() for part in SIZES + COLORS + CONDITIONS} - wanted
        if not wanted <= words or words & competing:
            return None
        return {"description": [seen.size, seen.color, fault], "utterance": said.say, "view": asdict(view),
                "move": said.move, "tool": said.tool}

    with ThreadPoolExecutor(max_workers=6) as pool:
        return [event for event in pool.map(example, range(count)) if event is not None]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", type=Path)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--seed", type=int, default=683752)
    parser.add_argument("--new-description", action="store_true", help="Inspect the previously withheld fitting")
    parser.add_argument("--out", type=Path, default=Path("runs/english-inventory/luna-forms.json"))
    args = parser.parse_args()
    if args.count < 1:
        parser.error("Provide a positive workshop count")
    model = LunaInventoryCaregiver(key_file=args.key)
    samples = collect(model, args.count, args.seed, new_description=args.new_description)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(samples, indent=2) + "\n")
    print(f"Luna gave {len(samples)}/{args.count} compatible descriptions in real scenes", flush=True)


if __name__ == "__main__":
    main()
