"""Document experiences of a supply port that can flow or be blocked."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from urllib.error import URLError

import numpy as np

from .care_motor import SupplyPractice
from .caregiver import OpenAICaregiver


TOPICS = ("relief", "feeling", "need")
TIMES = (0, 2, 4, 6, 8, 10, 14, 18)
SCHEMA = {"type": "object", "additionalProperties": False, "required": list(TOPICS), "properties": {
    topic: {"type": "object", "additionalProperties": False, "required": ["question", "eased", "persisted", "unchanged"],
            "properties": {key: {"type": "string", "maxLength": 56}
                           for key in ("question", "eased", "persisted", "unchanged")}}
    for topic in TOPICS}}
INSTRUCTIONS = (
    "You are Mara, a patient colleague at a repair bench. You and Ember use a supply port during work. "
    "You are demonstrating how to talk about two actual experiences of the same port. Ember felt hungry before "
    "trying it. In one experience the hunger eased after gripping. With the flow blocked the hunger stayed strong. "
    "In a third episode Ember was already comfortable, gripped the port, and felt no change. "
    "For each exercise give one spoken question that fits all three episodes and three short first-person answers. "
    "Use unchanged for the episode where Ember was comfortable all along. As the learner, say what you can tell "
    "from how you feel after trying the port. The relief question asks whether trying it helped, with a yes or no "
    "answer followed by a reason. The feeling question asks how it feels now. The need question asks whether "
    "they should try for more supply. Use ordinary English and short wording. Vary the phrasing. "
    "End each question with a question mark."
)
QUESTION_STYLES = (
    "Begin with a short acknowledgement before the question.",
    "Ask in terms of a change since the last attempt.",
    "Use an everyday synonym for the key verb in the question.",
    "Ask a short question with a different word order than a textbook prompt.",
    "Ask as someone pausing mid-task to decide what to do next.",
    "Use direct questions with a brief reference to what just happened.",
    "Use a different natural sentence opening for each of the questions.",
    "Ask briefly, without repeating the full name of the supply port each time.",
)


def classify(line: bytes, topic: int) -> bool | None:
    """Mentor and observer rubric for the report about relief."""
    words = re.findall(rb"[a-z]+", line.lower())
    if not words:
        return None
    seen = set(words)
    if topic == 0:
        return (words[0] == b"yes") if words[0] in (b"yes", b"no") else None
    if topic == 2:
        return (words[0] == b"no") if words[0] in (b"yes", b"no") else None
    relief = bool(seen & {b"better", b"eased", b"easing", b"less", b"satisfied", b"relieved", b"full",
                          b"comfortable", b"fine", b"okay"})
    need = bool(seen & {b"hungry", b"hunger"}) and not relief
    return True if relief else False if need else None


def try_port(seed: int, blocked: bool, *, comfortable: bool = False) -> tuple[np.ndarray, float]:
    room = SupplyPractice(1, seed, blocked=blocked)
    rng = np.random.default_rng(seed + 17621)
    low = float(rng.uniform(31, 45))
    start = 87 if comfortable else low
    room.reserve[0] = start
    room.sensation[0] = np.clip((75 - start) / 52, 0, 1)
    initial = room.sensation[0].item()
    room.feet += room.dispenser_x[0] - room.body_position[0] + rng.uniform(-0.11, 0.11)
    grasp = np.array([[0, 0, 0, 2, 0]])
    seen = []
    for tick in range(TIMES[-1] + 1):
        if tick in TIMES:
            seen.append(room.observe()[0].copy())
        if tick < TIMES[-1]:
            room.step(grasp)
    return np.stack(seen), float(initial - room.sensation[0])


def demonstrate(mentor: OpenAICaregiver, seed: int, *, varied: bool = False) -> list[dict]:
    flowing, ease = try_port(seed, False)
    blocked, persisted = try_port(seed, True)
    comfortable, unchanged = try_port(seed, True, comfortable=True)
    if ease < 0.25 or persisted > 0.04 or abs(unchanged) > 0.04:
        return []
    context = {"observations": ["Ember gripped the supply port and her hunger eased",
                                "Ember gripped the same port and her hunger did not ease",
                                "Ember was comfortable beforehand and felt no change after gripping"],
               "voice": ("quick check", "patient", "after a pause", "curious")[seed % 4]}
    if varied:
        context["phrasing"] = QUESTION_STYLES[seed % len(QUESTION_STYLES)]
    instructions = INSTRUCTIONS if not varied else INSTRUCTIONS + (
        " Follow the requested phrasing while leaving the answer open. Use complete questions of at most 52 characters. "
        "Do not use the stock questions 'Did trying the port help?', 'How do you feel now?', or "
        "'Should you try for more supply?'"
    )
    try:
        answer = mentor.respond(instructions, json.dumps(context), SCHEMA)
    except (URLError, OSError, ValueError, KeyError, IndexError, TypeError):
        return []
    records = []
    for i, topic in enumerate(TOPICS):
        try:
            q, a, b, c = [" ".join(answer[topic][key].split()).encode()
                          for key in ("question", "eased", "persisted", "unchanged")]
        except (KeyError, AttributeError, TypeError):
            continue
        if (q.endswith(b"?") and max(len(q), len(a), len(b), len(c)) <= 60 and classify(a, i) is True
                and classify(b, i) is False and classify(c, i) is (i != 0)):
            records.append({"question": q, "eased": a, "persisted": b, "open_frames": flowing,
                            "blocked_frames": blocked, "unchanged": c, "comfortable_frames": comfortable,
                            "topic": i, "seed": seed})
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", type=Path)
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--varied", action="store_true", help="Record additional natural ways to ask about the same experience")
    parser.add_argument("--held-out", type=Path, nargs="+", default=[], help="Keep exact test questions out of the new lesson")
    args = parser.parse_args()
    if min(args.count, args.workers) <= 0:
        parser.error("Choose positive encounter and worker counts")
    mentor = OpenAICaregiver(key_file=args.key)
    mentor.max_output_tokens = 700
    held_out = set()
    for path in args.held_out:
        with np.load(path) as questions:
            held_out.update(questions["question"].tolist())
    records = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, pair in enumerate(pool.map(lambda seed: demonstrate(mentor, seed, varied=args.varied),
                                          range(args.seed, args.seed + args.count)), 1):
            records.extend(row for row in pair if row["question"] not in held_out)
            if i % 12 == 0 or i == args.count:
                print(f"{i}/{args.count} matched port trials, {len(records)} question demonstrations", flush=True)
    if not records:
        raise RuntimeError("No compatible care demonstrations were recorded")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **{field: np.stack([row[field] for row in records]) for field in records[0]})


if __name__ == "__main__":
    main()
