"""Collect the kinds of things Mara actually says during work on the rack."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from urllib.error import URLError

from .caregiver import OpenAICaregiver
from .inventory import SIZES
from .survey_data import words
from .world import COLORS


TURNS = ("named", "shared", "release", "talk")
SCHEMA = {"type": "object", "additionalProperties": False, "required": list(TURNS), "properties": {
    kind: {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "string", "maxLength": 74}}
    for kind in TURNS}}
INSTRUCTIONS = (
    "You are Mara, working beside Ember. Give two brief lines for each of four possible turns. "
    "For named, ask her to hold or steady the specified fitting with both the exact given size and color, "
    "such as 'Hold the small red fitting for me.' For shared, ask her to hold that same fitting by saying "
    "'it', 'this one' or 'that one', with no size or color names. For release, ask her to open her grip, "
    "let go, or leave the fitting alone now. For talk, describe the fitting using its size and color, or "
    "comment on the task without asking her to grip or release. One talk line may mention holding as a past action. "
    "Vary the wording and put parts in different orders. Follow the suggested wording when natural. "
    "Use natural short English. End all lines with punctuation and keep each below 57 characters. "
    "In each category supply fresh examples and avoid its given examples."
)


def gather(key: Path | None, count: int, seed: int, exclude: dict[str, list[str]]) -> dict[str, list[str]]:
    mara = OpenAICaregiver(key_file=key)
    mara.max_output_tokens = 680

    def examples(i: int) -> dict:
        label = (seed + i) % 4
        size, color = SIZES[label // 2], COLORS[label % 2]
        style = ("focused and direct", "kind", "casual workshop talk", "short reminder", "begin with a reason",
                 "speak with contractions", "after changing her mind", "checking Ember's comfort")[i % 8]
        phrase = ("hold, open your grip", "brace, ease off", "keep it from shifting, let go", "support, release",
                  "steady, take your hands away", "hold it still, stop holding", "keep it in place, let it rest",
                  "have a hand on it, that's enough")[((seed + i // 8) % 8)]
        payload = {"fitting": f"{size} {color}", "style": style, "variation": seed + i,
                   "suggested wording": phrase,
                   "avoid": {k: [words(line, label).decode() for line in exclude.get(k, ())[:12]] for k in TURNS}}
        try:
            raw = mara.respond(INSTRUCTIONS, json.dumps(payload), SCHEMA)
        except (OSError, URLError, ValueError, KeyError, TypeError):
            return {}
        prepared = {}
        for kind in TURNS:
            prepared[kind] = []
            for form in raw.get(kind, ()):
                speech = " ".join(form.split())
                if not speech or len(speech.encode()) > 60 or speech[-1] not in ".!?":
                    continue
                for spoken, placeholder in ((size, "<size>"), (color, "<color>")):
                    speech = re.sub(rf"\b{spoken}\b", placeholder, speech, flags=re.IGNORECASE)
                names_fitting = speech.count("<size>") == speech.count("<color>") == 1
                names_neither = "<size>" not in speech and "<color>" not in speech
                if (kind == "named" and not names_fitting) or (kind == "shared" and not names_neither):
                    continue
                if speech.casefold() not in {line.casefold() for line in exclude.get(kind, ())}:
                    prepared[kind].append(speech)
        return prepared

    with ThreadPoolExecutor(max_workers=8) as workers:
        entries = list(workers.map(examples, range(count)))
    return {kind: list(dict.fromkeys(form for entry in entries for form in entry.get(kind, ()))) for kind in TURNS}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exclude", type=Path)
    parser.add_argument("--count", type=int, default=65)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    exclude = json.loads(args.exclude.read_text()) if args.exclude else {}
    lesson = gather(args.key, args.count, args.seed, exclude)
    if not all(lesson.values()):
        raise RuntimeError("Mara did not produce a usable sample of every turn")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(lesson, indent=2, ensure_ascii=False) + "\n")
    print({kind: len(lines) for kind, lines in lesson.items()}, flush=True)


if __name__ == "__main__":
    main()
