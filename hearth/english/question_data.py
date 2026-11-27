"""Record natural question and answer demonstrations about visible workshop events."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from urllib.error import URLError

import numpy as np

from .caregiver import OpenAICaregiver
from .experience_training import _grade
from .inventory import InventoryBench, SIZES
from .world import COLORS, CONDITIONS


TOPICS = ("size", "color", "condition", "verify")
WORDS = (SIZES, COLORS, CONDITIONS)
SCHEMA = {"type": "object", "additionalProperties": False, "required": list(TOPICS), "properties": {
    topic: {"type": "object", "additionalProperties": False, "required": ["question", "answer"],
            "properties": {"question": {"type": "string", "maxLength": 58},
                           "answer": {"type": "string", "maxLength": 58}}}
    for topic in TOPICS}}
INSTRUCTIONS = (
    "You are Mara, a patient repair worker demonstrating how two colleagues can talk about a fitting. "
    "Use the episode from an actual workshop inspection. For each tutor exercise, write a natural spoken question "
    "and an example of a short, truthful reply that another person could give after seeing the same finding. "
    "Give a separate question about the fitting's size, color, and the visible problem. The question may name "
    "one of the other clues to make clear what you mean. Ask in your own words and leave the requested fact open. "
    "For verify, ask if the proposed observation is right and answer yes or no, explaining what you see if useful. "
    "Keep the question and answer short enough to say in a single breath. Use everyday English. Vary phrasing. "
    "In each reply give the requested information directly. For size use small or large, for color red or blue, "
    "and for the condition use ordinary words for the actual visible sign. In a verification answer state agreement "
    "or disagreement directly. Finish each question with a question mark."
)
QUESTION_STYLES = (
    "Ask for a second opinion during a joint inspection.",
    "Use a short question suggesting a conclusion only in the verification task.",
    "Give a brief spoken lead-in before asking.",
    "Ask about what your colleague can tell from their viewpoint.",
    "Phrase it as a quick check right before choosing a tool.",
    "Use a natural fragment for a follow-up question.",
    "Ask about the evidence that your colleague can see.",
    "Vary the word order and use an everyday synonym in each question.",
)


def answer_correct(answer: bytes, traits: np.ndarray, topic: int, agrees: bool) -> bool:
    # This rubric filters demonstrations and grades evaluations. It is outside Ember's interface.
    words = re.findall(rb"[a-z]+", answer.lower())
    if topic == 3:
        return bool(words) and words[0] == (b"yes" if agrees else b"no")
    return _grade(answer, traits)[topic]


def states_answer(question: bytes, traits: np.ndarray, topic: int) -> bool:
    if topic == 3:
        return False
    if topic == 0 and re.search(rb"\bhow (?:big|large|small)\b", question.lower()):
        return False
    return _grade(question, traits)[topic]


def demonstrate(model: OpenAICaregiver, seed: int, *, varied: bool = False) -> list[dict]:
    room = InventoryBench(1, seed, access="shared", open_inspection=True)
    site = room.fault_site[0]
    traits = np.array([room.sizes[0, site], room.colors[0, site], room.fault[0]], dtype=np.int64)
    visible = dict(zip(TOPICS[:3], (names[i] for names, i in zip(WORDS, traits, strict=True)), strict=True))
    visible["visible_sign"] = "liquid is pooling below" if traits[2] == 0 else "the collar is rattling"
    rng = np.random.default_rng(seed)
    verify = int(rng.integers(3))
    agrees = bool(rng.integers(2))
    proposed = WORDS[verify][traits[verify] if agrees else 1 - traits[verify]]
    context = {"inspection": visible, "proposed_observation": {TOPICS[verify]: proposed},
               "speaking_style": ("quick check", "show curiosity", "work alongside", "ask plainly")[seed % 4]}
    if varied:
        context["phrasing"] = QUESTION_STYLES[seed % len(QUESTION_STYLES)]
    instructions = INSTRUCTIONS if not varied else INSTRUCTIONS + (
        " Follow the requested phrasing. Keep each question complete and under 52 characters. "
        "For verification, make the proposed description explicit in the question and vary how you ask for confirmation."
    )
    try:
        example = model.respond(instructions, json.dumps(context), SCHEMA)
    except (URLError, OSError, ValueError, KeyError, IndexError, TypeError):
        return []
    rows = []
    for i, topic in enumerate(TOPICS):
        try:
            question = " ".join(example[topic]["question"].split()).encode()
            answer = " ".join(example[topic]["answer"].split()).encode()
        except (KeyError, AttributeError, TypeError):
            continue
        if question.endswith(b"?") and len(question) <= 60 and 0 < len(answer) <= 60:
            if answer_correct(answer, traits, i, agrees) and not states_answer(question, traits, i):
                rows.append({"question": question, "answer": answer, "traits": traits, "seed": seed,
                             "topic": i, "agrees": agrees, "verify": verify, "proposed": proposed.encode()})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", type=Path)
    parser.add_argument("--count", type=int, default=96)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--varied", action="store_true", help="Record naturally varied inspection questions")
    parser.add_argument("--held-out", type=Path, nargs="+", default=[], help="Keep exact test questions out of the new lesson")
    args = parser.parse_args()
    if min(args.count, args.workers) <= 0:
        parser.error("Choose positive encounter and worker counts")
    model = OpenAICaregiver(key_file=args.key)
    model.max_output_tokens = 750
    held_out = set()
    for path in args.held_out:
        with np.load(path) as questions:
            held_out.update(questions["question"].tolist())
    records = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, episode in enumerate(pool.map(lambda seed: demonstrate(model, seed, varied=args.varied),
                                             range(args.seed, args.seed + args.count)), 1):
            records.extend(row for row in episode if row["question"] not in held_out)
            if i % 12 == 0 or i == args.count:
                print(f"{i}/{args.count} inspections, {len(records)} question and answer demonstrations", flush=True)
    if not records:
        raise RuntimeError("No question and answer demonstrations were recorded")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **{field: np.stack([row[field] for row in records]) for field in records[0]})


if __name__ == "__main__":
    main()
