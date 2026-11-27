"""Collect natural directions, questions, and side conversation for a handover rail."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from urllib.error import URLError

from .caregiver import OpenAICaregiver
from .inventory import SIZES


SPOOL_COLORS = ("red", "blue", "amber")
TRAY_COLORS = ("green", "violet")
KINDS = ("deliver", "pick_up", "put_down", "ask_spool", "ask_tray", "talk")
RULES = {
    "deliver": ("size", "color", "tray"), "pick_up": ("size", "color"), "put_down": ("tray",),
    "ask_spool": (), "ask_tray": (), "talk": (),
}
SCHEMA = {"type": "object", "additionalProperties": False, "required": list(KINDS), "properties": {
    kind: {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "string", "maxLength": 74}}
    for kind in KINDS}}
INSTRUCTIONS = (
    "You are Mara at a workshop rail. Ember collects small or large colored spools with her jaw and puts them "
    "in colored trays. Give two short natural turns of each kind. Use the exact colors and sizes in the request. "
    "deliver asks her to move the given spool to the given tray now, with all three details in the same turn. "
    "Example 'Put the small blue spool in the violet tray.' In one deliver example mention the tray before the spool. "
    "pick_up asks for the given spool with both details and leaves its destination open. "
    "put_down refers to the spool as it or that one and asks for the given tray color. "
    "ask_spool asks which spool she brought, without giving its traits. ask_tray asks where it went without naming any color. "
    "talk is ordinary side conversation, with no request or question. "
    "Avoid the examples in avoid, use no placeholders, and keep each turn below 56 UTF-8 bytes."
)


def render(form: str, size: int = 0, color: int = 0, tray: int = 0) -> bytes:
    return (form.replace("<size>", SIZES[size]).replace("<color>", SPOOL_COLORS[color])
            .replace("<tray>", TRAY_COLORS[tray]).encode())


def collect(key: Path | None, seed: int, count: int, previous: dict[str, list[str]], *, contextual: bool = False) -> dict[str, list[str]]:
    mara = OpenAICaregiver(key_file=key)
    mara.max_output_tokens = 790

    def ask(i: int) -> dict:
        spool = (seed + i) % 6
        size, color = divmod(spool, 3)
        tray = (seed + i // 3) % 2
        values = {"size": SIZES[size], "color": SPOOL_COLORS[color], "tray": TRAY_COLORS[tray]}
        style = ("matter of fact", "casual", "patient", "while sorting for a coworker", "terse reminder",
                 "destination first", "correcting an earlier instruction", "plain everyday language")[i % 8]
        prompt = {"wanted": values, "speaking_style": style, "variation": i,
                  "avoid": {kind: [render(form, size, color, tray).decode() for form in previous.get(kind, ())[:12]]
                            for kind in KINDS}}
        directions = INSTRUCTIONS
        if contextual:
            directions += (" For ask_tray, refer to the spool either by name, as in 'Where did the small blue spool land?', "
                           "or by 'it'. You can ask whether it landed in a given tray. For ask_spool, you can refer to the tray by color. "
                           "Give turns someone might actually say when looking back on a delivery.")
        try:
            result = mara.respond(directions, json.dumps(prompt), SCHEMA)
        except (OSError, URLError, ValueError, KeyError, TypeError):
            return {}
        prepared = {}
        for kind in KINDS:
            cleaned = []
            for raw in result.get(kind, ()):
                line = " ".join(raw.split())
                if not line or len(line.encode()) > 60 or not line.endswith((".", "!", "?")):
                    continue
                if kind.startswith("ask_") and not line.endswith("?"):
                    continue
                if kind == "talk" and line.endswith("?"):
                    continue
                for name, value in values.items():
                    line = re.sub(rf"\b{value}\b", f"<{name}>", line, flags=re.IGNORECASE)
                names = all(line.count(f"<{k}>") == (k in RULES[kind]) for k in values)
                earlier_event = contextual and kind.startswith("ask_") and all(line.count(f"<{k}>") <= 1 for k in values)
                if names or earlier_event:
                    cleaned.append(line)
            prepared[kind] = cleaned
        return prepared

    with ThreadPoolExecutor(max_workers=10) as pool:
        examples = list(pool.map(ask, range(count)))
    difference = {}
    for kind in KINDS:
        old = {line.casefold() for line in previous.get(kind, ())}
        difference[kind] = list(dict.fromkeys(line for sample in examples for line in sample.get(kind, ())
                                             if line.casefold() not in old))
    return difference


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exclude", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, default=80)
    parser.add_argument("--contextual", action="store_true", help="Ask about deliveries while mentioning what moved")
    args = parser.parse_args()
    previous = json.loads(args.exclude.read_text()) if args.exclude else {}
    data = collect(args.key, args.seed, args.count, previous, contextual=args.contextual)
    if not all(data.values()):
        raise RuntimeError("Mara supplied no usable examples for " + ", ".join(k for k in data if not data[k]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    print({kind: len(lines) for kind, lines in data.items()}, flush=True)


if __name__ == "__main__":
    main()
