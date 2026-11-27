"""Build audible reference lessons over real layouts of the four-fitting rack."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from urllib.error import URLError

import numpy as np

from hearth.embodied.world import LIGHT_CHANNELS, LIGHT_END, RAYS
from .caregiver import OpenAICaregiver
from .experience_data import HISTORY
from .inventory import InventoryBench, SIZES
from .world import COLORS


DIRECTIONS = ("left", "right")
HELD = frozenset({(0, 0), (3, 1)})
TAGS = ("<size>", "<color>", "<side>")
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["questions", "answers"], "properties": {
    "questions": {"type": "array", "minItems": 5, "maxItems": 5, "items": {"type": "string", "maxLength": 84}},
    "answers": {"type": "array", "minItems": 3, "maxItems": 3, "items": {"type": "string", "maxLength": 46}},
}}
STYLES = ("quick inventory check", "curious colleague", "spoken instruction", "follow-up question",
          "short request before walking over", "request for a description", "check a neighbor before working",
          "ask for the pair of details plainly")
LESSON = (
    "You and Ember work at a rack of four fittings. Ask her to describe the fitting immediately to the stated "
    "side of the reference fitting. Each question must say the reference's actual size and color and the actual side. "
    "Keep the destination's size and color open. Use complete spoken sentences under 75 characters. "
    "A concise instruction is fine. Separately supply three short answers naming the destination's actual size "
    "and color. Put neither direction nor fault in the answers. Use the exact attributes you were given and "
    "complete natural English with punctuation. Supply wording variations, without placeholders or brackets."
)


def words(template: str, label: int, direction: int = 0) -> bytes:
    return (template.replace("<size>", SIZES[label // 2]).replace("<color>", COLORS[label % 2])
            .replace("<side>", DIRECTIONS[direction]).encode())


def _valid_question(line: str) -> bool:
    return all(line.count(tag) == 1 for tag in TAGS) and bool(re.search(r"[?.!]$", line)) and len(words(line, 3)) <= 76


def _valid_answer(line: str) -> bool:
    return (line.count("<size>") == line.count("<color>") == 1 and "<side>" not in line
            and line.endswith(".") and len(words(line, 3)) <= 38)


def collect(key: Path | None, seed: int, count: int, workers: int) -> dict[str, list[str]]:
    teacher = OpenAICaregiver(key_file=key)
    teacher.max_output_tokens = 760

    def ask(i: int) -> dict:
        style = STYLES[(seed + i) % len(STYLES)]
        anchor = (seed + i) % 4
        target = (anchor + (i // 4) % 3 + 1) % 4
        size, color, side = SIZES[anchor // 2], COLORS[anchor % 2], DIRECTIONS[(seed + i // 4) % 2]
        target_size, target_color = SIZES[target // 2], COLORS[target % 2]
        prompt = {"speech_style": style, "reference": f"{size} {color}", "side": side,
                  "destination": f"{target_size} {target_color}", "variation": i}
        try:
            spoken = teacher.respond(LESSON, json.dumps(prompt), SCHEMA)
        except (URLError, OSError, ValueError, KeyError, TypeError, IndexError):
            return {}

        def mold(lines: list[str], concrete: tuple[str, ...]) -> list[str]:
            output = []
            for line in lines:
                for name, slot in zip(concrete, TAGS, strict=False):
                    line = re.sub(rf"\b{name}\b", slot, line, flags=re.IGNORECASE)
                output.append(line)
            return output

        return {"questions": mold(spoken["questions"], (size, color, side)),
                "answers": mold(spoken["answers"], (target_size, target_color))}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(ask, range(count)))
    collected = {}
    for name, valid in (("questions", _valid_question), ("answers", _valid_answer)):
        lines = [" ".join(entry.split()) for item in rows for entry in item.get(name, []) if isinstance(entry, str)]
        collected[name] = list(dict.fromkeys(line for line in lines if valid(line)))
    return collected


class QuietSurvey(InventoryBench):
    def _caregiver_turns(self) -> np.ndarray:
        return np.zeros(self.count, dtype=bool)


def _trace(room: QuietSurvey, placements: np.ndarray, position: np.ndarray, motor: np.ndarray,
           marked_slots: tuple[np.ndarray, ...]) -> tuple[np.ndarray, np.ndarray]:
    room.sizes[:] = placements // 2
    room.colors[:] = placements % 2
    room.feet += (position - room.body_position)[:, None]
    history = []
    for action in motor[:-1]:
        history.append(room.physical_view())
        room.step(action)
    baseline = room.physical_view()
    history.append(baseline)
    flashes = []
    for slots in marked_slots:
        room.marked[np.arange(room.count), slots] = True
        visible = room.physical_view()
        delta = (visible[:, :LIGHT_END] - baseline[:, :LIGHT_END]).reshape(room.count, RAYS, LIGHT_CHANNELS)
        flashes.append(delta.clip(min=0).sum(-1))
        room.marked[:] = False
    return np.stack(history, axis=1), np.stack(flashes, axis=-1)


def scenes(seed: int, count: int, *, held: bool) -> dict:
    rng = np.random.default_rng(seed + 1661)
    pairs = sorted(HELD if held else {(anchor, direction) for anchor in range(4) for direction in range(2)} - HELD)
    examples = np.array([pairs[i % len(pairs)] for i in rng.permutation(count)])
    anchors, directions = examples.T
    slots = rng.integers(1, 3, count)
    placements = np.empty((count, 4), dtype=np.int64)
    for i, (anchor, slot) in enumerate(zip(anchors, slots, strict=True)):
        others = rng.permutation([label for label in range(4) if label != anchor])
        placements[i] = np.insert(others, slot, anchor)
    rows = np.arange(count)
    first = slots + 2 * directions - 1
    other = slots - 2 * directions + 1
    swapped = placements.copy()
    swapped[rows, first], swapped[rows, other] = placements[rows, other], placements[rows, first]
    position = rng.uniform(-0.44, 0.44, count)
    motor = np.broadcast_to(np.array([0, 0, 0, 1, 0]), (HISTORY, count, 5)).copy()
    motor[:, :, :3] = rng.integers((2, 2, 2), size=(HISTORY, count, 3))
    room = QuietSurvey(count, seed, access="partner", quiet=True)
    altered = QuietSurvey(count, seed, access="partner", quiet=True)
    visible, flashes = _trace(room, placements, position, motor, (slots, first, other))
    rearranged, moved = _trace(altered, swapped, position, motor, (slots, first, other))
    return {"visible": visible, "rearranged": rearranged, "flashes": flashes[..., :2], "moved_flashes": moved[..., :2],
            "opposite_flash": flashes[..., 2], "moved_opposite_flash": moved[..., 2],
            "anchor": anchors, "direction": directions, "target": placements[rows, first],
            "other": placements[rows, other], "placements": placements, "seed": np.full(count, seed)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", type=Path)
    parser.add_argument("--phrases", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--held-out", action="store_true")
    parser.add_argument("--exclude", type=Path, help="Exclude questions already heard in training")
    parser.add_argument("--count", type=int, default=22)
    parser.add_argument("--worlds", type=int, default=768)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    if min(args.count, args.worlds) <= 0:
        parser.error("Choose positive lesson and layout counts")
    phrases = collect(args.key, args.seed, args.count, workers=8)
    if args.exclude:
        earlier = json.loads(args.exclude.read_text())
        phrases["questions"] = [line for line in phrases["questions"] if line not in earlier["questions"]]
    if not phrases["questions"] or not phrases["answers"]:
        raise RuntimeError("Mara returned no independent usable expressions")
    args.phrases.parent.mkdir(parents=True, exist_ok=True)
    args.phrases.write_text(json.dumps(phrases, indent=2, ensure_ascii=False) + "\n")
    print(f"{len(phrases['questions'])} question forms, {len(phrases['answers'])} answer forms", flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out, **scenes(args.seed, args.worlds, held=args.held_out))
        print(f"{args.worlds} paired physical layouts", flush=True)


if __name__ == "__main__":
    main()
