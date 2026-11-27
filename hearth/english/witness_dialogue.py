"""Collect public examples of a workshop partner answering from what she saw."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from urllib.error import URLError

from .caregiver import OpenAICaregiver
from .delivery_dialogue import SPOOL_COLORS, TRAY_COLORS
from .inventory import SIZES


SUBJECTS = tuple(f"{size} {color} spool" for size in SIZES for color in SPOOL_COLORS) + tuple(
    f"{color} tray" for color in TRAY_COLORS)


def exchanges(key: Path | None, seed: int, count: int) -> dict:
    mara = OpenAICaregiver(key_file=key)
    mara.max_output_tokens = 790
    instructions = (
        "Write brief turns in a real workshop conversation. Mara just carried a spool to a tray. A partner could not "
        "see it and asks which spool she held, or where she put it, depending on the observation provided. Mara "
        "answers using that observation. Each question should be open and should avoid suggesting a size or color. "
        "Make answers naturally varied. Give the exact observed size and color for a spool and the exact color for "
        "a tray. Use first person when natural. Keep each turn within 56 characters and do not include speaker labels. "
        "In a few replies use a short full sentence. In others use an ordinary fragment."
    )
    schema = {"type": "object", "additionalProperties": False, "required": ["turns"], "properties": {
        "turns": {"type": "array", "minItems": 5, "maxItems": 5, "items": {
            "type": "object", "additionalProperties": False, "required": ["question", "answer"],
            "properties": {word: {"type": "string", "maxLength": 56} for word in ("question", "answer")}}}}}

    def ask(i: int):
        subject = SUBJECTS[i % len(SUBJECTS)]
        setting = ("busy", "handing over to a new coworker", "starting a shift", "checking work", "trying to help")[i % 5]
        context = {"what Mara saw": subject, "situation": setting, "variation": seed + i}
        try:
            turns = mara.respond(instructions, json.dumps(context), schema)["turns"]
        except (ValueError, TypeError, KeyError, URLError, OSError):
            return subject, []
        return subject, [pair for pair in turns if all(0 < len(line.encode()) <= 60 for line in pair.values())]

    collected = {name: [] for name in SUBJECTS}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for subject, turns in pool.map(ask, range(count)):
            for pair in turns:
                if pair not in collected[subject]:
                    collected[subject].append(pair)
    if any(len(turns) < 3 for turns in collected.values()):
        raise RuntimeError("The caregiver supplied too few exchanges for some observations")
    return collected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=14583740)
    parser.add_argument("--count", type=int, default=64)
    args = parser.parse_args()
    observed = exchanges(args.key, args.seed, args.count)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(observed, indent=2, ensure_ascii=False) + "\n")
    print({key: len(turns) for key, turns in observed.items()}, flush=True)


if __name__ == "__main__":
    main()
