"""Collect spoken lessons where a later question refers back to a fitting."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from urllib.error import URLError

from .caregiver import OpenAICaregiver
from .inventory import SIZES
from .survey_data import DIRECTIONS, TAGS, words
from .world import COLORS


TOPICS = ("color", "size", "description")
KINDS = ("reference", "aside", *TOPICS)
SCHEMA = {"type": "object", "additionalProperties": False, "required": list(KINDS), "properties": {
    kind: {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "string", "maxLength": 76}}
    for kind in KINDS}}
LESSON = (
    "You are Mara, an experienced repair worker talking to Ember beside a rack. Give two natural complete "
    "examples for each part of an exercise. In reference, tell her to look at the immediate neighbor of the "
    "given fitting in the given direction. Use short phrasing like 'Look left of the small red one.' "
    "Use the actual given size, color and direction in both sentences. Do not ask for an answer yet. "
    "In aside, make a short comment about doing work that does not mention a fitting or ask a "
    "question. In color, ask only the color of the neighbor using 'it', 'that one' or another reference to "
    "what you already discussed. In size, ask only how big it is. In description, ask for both color and size. "
    "Any synonyms in phrasing_hint are optional ways to ask. Put the question at different positions in the turns. "
    "In all follow-up questions omit the actual color, size and direction values. "
    "Vary wording with the requested voice style. Do not use examples listed in avoid. "
    "Avoid placeholders and answer choices. Keep each example short, complete and under 55 characters."
)


def collect(key: Path | None, seed: int, count: int, previous: dict[str, list[str]]) -> dict[str, list[str]]:
    mentor = OpenAICaregiver(key_file=key)
    mentor.max_output_tokens = 790

    def lesson(i: int) -> dict:
        size, color, side = SIZES[(seed + i // 2) % 2], COLORS[(seed + i) % 2], DIRECTIONS[(seed + i // 3) % 2]
        style = ("plain spoken", "quick at work", "patient", "checking what you saw", "short and curious",
                 "everyday phrasing that starts with could or can", "conversational with an opening interjection")[i % 7]
        hints = ("plain everyday words", "shade and dimensions", "hue and scale", "color and how big",
                 "color and size", "shade and measurement", "use 'that one' or 'it' flexibly")
        context = {"reference_fitting": f"{size} {color}", "direction": side, "voice_style": style, "example": i,
                   "phrasing_hint": hints[(seed + i // 7) % len(hints)]}
        if previous:
            context["avoid"] = {kind: [words(line, 2 * SIZES.index(size) + COLORS.index(color), DIRECTIONS.index(side)).decode()
                                       for line in lines[:10]] for kind, lines in previous.items()}
        try:
            outputs = mentor.respond(LESSON, json.dumps(context), SCHEMA)
        except (OSError, URLError, ValueError, KeyError, TypeError):
            return {}
        prepared = {}
        for kind in KINDS:
            chosen = []
            for entry in outputs.get(kind, ()):
                if not isinstance(entry, str):
                    continue
                line = " ".join(entry.split())
                if not line or not all(char.isprintable() for char in line):
                    continue
                if kind == "reference":
                    for term, signal in zip((size, color, side), TAGS, strict=True):
                        line = re.sub(rf"\b{term}\b", signal, line, flags=re.IGNORECASE)
                    valid = all(line.count(signal) == 1 for signal in TAGS) and len(words(line, 3)) <= 60
                    valid &= line.endswith((".", "!"))
                else:
                    forbidden = set(SIZES + COLORS + DIRECTIONS) & set(re.findall(r"[a-z]+", line.lower()))
                    valid = not forbidden and len(line.encode()) <= 60
                    valid &= line.endswith(".") if kind == "aside" else line.endswith("?")
                if valid:
                    chosen.append(line)
            prepared[kind] = chosen
        return prepared

    with ThreadPoolExecutor(max_workers=8) as pool:
        drafts = list(pool.map(lesson, range(count)))
    return {kind: list(dict.fromkeys(line for draft in drafts for line in draft.get(kind, ()))) for kind in KINDS}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exclude", type=Path)
    parser.add_argument("--key", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, default=32)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("Choose a positive lesson count")
    old = json.loads(args.exclude.read_text()) if args.exclude else {}
    lesson = collect(args.key, args.seed, args.count, old)
    if args.exclude:
        lesson = {kind: [line for line in lesson[kind] if line.casefold() not in {p.casefold() for p in old[kind]}]
                  for kind in KINDS}
    missing = [kind for kind, lines in lesson.items() if not lines]
    if missing:
        raise RuntimeError("The tutor did not supply turns for " + ", ".join(missing))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(lesson, indent=2, ensure_ascii=False) + "\n")
    print({kind: len(lines) for kind, lines in lesson.items()}, flush=True)


if __name__ == "__main__":
    main()
