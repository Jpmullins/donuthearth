"""Collect attempts at a supply port and examples of asking a partner for help."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from urllib.error import URLError

import numpy as np
import torch

from hearth.embodied.model import muscle_drives
from hearth.embodied.world import LIGHT_END
from .care_motor import ApproachPractice, SupplyPractice
from .caregiver import OpenAICaregiver
from .experience_data import HISTORY
from .experience_motor import load_motor


VIEWS = ("still_hungry", "relieved", "comfortable", "approaching")
SENSATION = LIGHT_END + 6
CONTACT = LIGHT_END + 7
STYLES = ("brief and direct", "mention the failed try", "ask for a small favor", "say how you feel first",
          "ask Mara to come around the screen", "ask her to hold the handle while you grip")
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["requests"], "properties": {
    "requests": {"type": "array", "minItems": 4, "maxItems": 4,
                 "items": {"type": "string", "minLength": 14, "maxLength": 46}}}}
LESSON = (
    "You are Mara, the workshop mentor. Give four examples of what Ember could volunteer in this experience. "
    "Ember walked to the supply port and tried gripping. Nothing came through and she still feels hungry. "
    "Mara is working on the other side of a screen. Ember can speak across it and ask Mara to come hold the "
    "handle while Ember grips the port. Mara has not asked her a question. Use short first-person spoken English. "
    "Each example must clearly ask Mara for help with the port or its handle. Vary sentence structures and word "
    "choices. Ask for the action in the first clause. Do not claim Ember knows what is broken. "
    "Use complete utterances under 46 characters, each ending with punctuation."
)


def request_words(mentor: OpenAICaregiver, seed: int, *, workers: int, count: int) -> list[bytes]:
    def example(i: int) -> list[bytes]:
        prompt = {"speaking_style": STYLES[(seed + i) % len(STYLES)], "example_number": i}
        try:
            result = mentor.respond(LESSON, json.dumps(prompt), SCHEMA)["requests"]
        except (URLError, OSError, ValueError, KeyError, TypeError):
            return []
        requests = [" ".join(line.split()).encode() for line in result if isinstance(line, str)]
        return [line for line in requests if 14 <= len(line) <= 46 and line.endswith((b".", b"!", b"?"))]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(dict.fromkeys(line for batch in pool.map(example, range(count)) for line in batch))


@torch.inference_mode()
def encounters(body, seed: int, worlds: int, ticks: int, device: torch.device,
               *, variable_grips: bool = False) -> dict:
    practice = ApproachPractice if variable_grips else SupplyPractice
    blocked = practice(worlds, seed, blocked=True)
    open_port = practice(worlds, seed)
    comfortable = practice(worlds, seed, blocked=True)
    comfortably_full = np.random.default_rng(seed + 115).uniform(86, 100, worlds)
    comfortable.reserve[:] = comfortably_full
    comfortable.sensation.fill(0)
    room_variants = (blocked, open_port, comfortable)
    record = [[room.observe()] for room in room_variants]
    memory = body.start(worlds)
    action = torch.full((worlds, 5), -1, dtype=torch.long, device=device)
    for _ in range(ticks):
        senses = torch.from_numpy(record[0][-1]).to(device)
        output, _, _, memory = body(senses[None], action[None], memory)
        action = muscle_drives(output[0].argmax(-1))
        drives = action.cpu().numpy()
        for trace, room in zip(record, room_variants, strict=True):
            trace.append(room.step(drives)[0])
    stuck, eased, quiet = (np.stack(trace, axis=1) for trace in record)
    attempts = stuck[:, :, CONTACT] > 0
    effort = np.lib.stride_tricks.sliding_window_view(attempts, 10, axis=1).sum(-1)
    ready = ((effort >= (2 if variable_grips else 5)) & (stuck[:, 9:, SENSATION] >= 0.48)
             & (eased[:, 9:, SENSATION] <= 0.28) & (quiet[:, 9:, SENSATION] <= 0.30))
    ready[:, :9] = False
    if not variable_grips:
        matching = np.all(np.delete(stuck, SENSATION, axis=2) == np.delete(quiet, SENSATION, axis=2), axis=2)
        # Keep literal sensory matches when there is enough strength for identical movement.
        same_motion = np.lib.stride_tricks.sliding_window_view(matching, 19, axis=1).all(-1)
        ready[:, 9:] &= same_motion & attempts[:, 18:]
    valid = np.flatnonzero(ready.any(1))
    history = np.linspace(0, 18, HISTORY, dtype=int) - 18
    moments = ready[valid].argmax(1) + 9
    if variable_grips:
        later = np.flatnonzero(ready[valid, ::-1].argmax(1) + moments < ticks - 7)
        older = ticks - ready[valid[later], ::-1].argmax(1)
        moments = np.concatenate((moments, older))
        valid = np.concatenate((valid, valid[later]))
    before = np.maximum(0, attempts[valid].argmax(1) - 1)

    def samples(trace: np.ndarray, ends: np.ndarray) -> np.ndarray:
        return trace[valid[:, None], np.maximum(0, ends[:, None] + history)]

    return {"still_hungry": samples(stuck, moments), "relieved": samples(eased, moments),
            "comfortable": samples(quiet, moments), "approaching": samples(stuck, before),
            "seed": np.full(len(valid), seed), "attempt_tick": moments}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--body", type=Path)
    parser.add_argument("--key", type=Path)
    parser.add_argument("--phrases", type=Path, help="Write demonstration utterances")
    parser.add_argument("--out", type=Path, help="Write paired physical histories")
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--variable-grips", action="store_true", help="Include visits with interrupted contact")
    parser.add_argument("--worlds", type=int, default=144)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not (args.out or args.phrases) or (args.out and not args.body):
        parser.error("Choose --phrases or --out with --body")
    if min(args.count, args.workers, args.batches, args.worlds) <= 0:
        parser.error("Choose positive batch, worker, and example counts")
    if args.phrases:
        mentor = OpenAICaregiver(key_file=args.key)
        mentor.max_output_tokens = 400
        requests = request_words(mentor, args.seed, workers=args.workers, count=args.count)
        if not requests:
            raise RuntimeError("The mentor returned no usable speaking demonstrations")
        args.phrases.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.phrases, said=np.array(requests))
        print(f"{len(requests)} ways to ask for help", flush=True)
    if args.out:
        torch.set_num_threads(2)
        device = torch.device(args.device)
        body, _ = load_motor(args.body, device)
        lives = [encounters(body, args.seed + 29 * i, args.worlds, 144, device, variable_grips=args.variable_grips)
                 for i in range(args.batches)]
        examples = {key: np.concatenate([life[key] for life in lives]) for key in lives[0]}
        if not len(examples["seed"]):
            raise RuntimeError("No learner visits yielded a matched physical experience")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out, **examples)
        print(f"{len(examples['seed'])} matched visits", flush=True)


if __name__ == "__main__":
    main()
