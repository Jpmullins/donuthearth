"""Prepare audible lessons paired with publicly modeled spellings."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np

from .english.hearing_stream import HOP, SLICES, TICK_SAMPLES, WINDOW, read_wave, spectrum
from .english.speak import hear_caregiver
from .town_hearing import Utterance, readable
from .town_reading import NUMBERS, TEST_WORDS, TRAIN_WORDS


TRAIN_VOICES = ("en-us", "en-us", "en-us", "en-us", "en-us+m2", "en-us+f2", "en-us+f3", "en-gb")
TEST_VOICES = ("en-us", "en-us+m3", "en-us+f4")
QUANTIZATION = 64


@dataclass(frozen=True)
class Lesson:
    speech: str
    response: bool
    town: bool


def dialogue(paths, limit, rng):
    import pyarrow.parquet as parquet

    exchanges = {}
    for path in paths:
        for batch in parquet.ParquetFile(path).iter_batches(batch_size=768, columns=["messages"]):
            for row in batch.to_pylist():
                for message in row["messages"][:4]:
                    text = message["content"].strip()
                    if any(ch in text for ch in ("\\", "http", "```")):
                        continue
                    for line in re.split(r"(?<=[.!?])\s+|[\n;]+", text)[:4]:
                        if not re.fullmatch(r"[A-Za-z][A-Za-z\s,.?!'’–-]+[.?!]", line.strip()):
                            continue
                        label = readable(line)
                        if 20 <= len(label) <= 92:
                            exchanges.setdefault(label, Lesson(line.strip(), line.strip().endswith("?"), False))
            if len(exchanges) >= limit * 3:
                break
    material = list(exchanges.values())
    rng.shuffle(material)
    # Dialogue and its held-out counterpart contain distinct normalized utterances.
    positive = [line for line in material if line.response][:limit // 2]
    negative = [line for line in material if not line.response][:limit // 2]
    return positive[:len(negative)] + negative[:len(positive)]


def town_lessons(all_forms, benchmark=False):
    for kind, forms in all_forms.items():
        for form in forms:
            versions = (form.format(claim=amount) for amount in NUMBERS) if "{claim}" in form else (form,)
            for line in versions:
                yield Lesson(line, True, True)
                if not benchmark:
                    yield Lesson("Ember, " + line, True, True)
    if not benchmark:
        for resident in ("Mara", "Iona", "Nell", "Idris"):
            for question in TRAIN_WORDS["count"] + TRAIN_WORDS["change"]:
                yield Lesson(f"{resident}, {question}", False, True)
        for line in ("Ember, I'm next to you.", "The path to the market is open.",
                     "I'll put the bread here for later.", "We can bring the apples back tomorrow."):
            yield Lesson(line, False, True)


def render(synthesizer, lesson, voice, speed, seed):
    rng = np.random.default_rng(seed)
    sound = read_wave(hear_caregiver(synthesizer, lesson.speech.encode(), speed, voice=voice))
    gain = 1 / (1 + 0.24 * rng.uniform(0, 5.6))
    lead = int(rng.integers(40, 3900))
    tail = TICK_SAMPLES * 6
    aligned = np.pad(gain * sound, (lead, tail + (-len(sound) - lead) % TICK_SAMPLES))
    noise = float(rng.uniform(0, 0.001))
    aligned += rng.normal(0, noise, len(aligned)).astype(np.float32)
    capture = spectrum(np.pad(aligned, (WINDOW - HOP, 0)))
    turn = Utterance()
    observed = []
    for i in range(0, len(capture), SLICES):
        received = turn.listen(capture[i:i + SLICES])
        if received is not None:
            observed.append(received)
    target = readable(lesson.speech)
    if len(observed) != 1 or len(target) + sum(a == b for a, b in zip(target, target[1:])) >= len(observed[0]):
        return None
    features = (observed[0] * QUANTIZATION).round().clip(0, 255).astype(np.uint8)
    return features, target, lesson.response, lesson.town, voice


def save(output, records):
    received, speech, questions, town, voices = zip(*records, strict=True)
    lengths = np.asarray([len(x) for x in received], dtype=np.int32)
    transcript_lengths = np.asarray([len(x) for x in speech], dtype=np.int32)
    np.savez(output, signal=np.concatenate(received), lengths=lengths,
             speech=np.frombuffer(b"".join(speech), dtype=np.uint8), speech_lengths=transcript_lengths,
             questions=np.asarray(questions), town=np.asarray(town), voices=np.asarray(voices))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", type=Path, required=True)
    parser.add_argument("--forms", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--synthesizer", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--generic", type=int, default=14000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=349619)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    public = dialogue(args.source, args.generic + 600, rng)
    rng.shuffle(public)
    collected = json.loads(args.forms.read_text())
    used = {readable(line.speech) for line in town_lessons(TEST_WORDS, benchmark=True)}
    forms = {category: tuple(sorted(set(entries) | set(collected.get(category, []))))
             for category, entries in TRAIN_WORDS.items()}
    local = list(town_lessons(forms))
    local = [line for line in local if readable(line.speech.removeprefix("Ember, ")) not in used]
    public = [line for line in public if readable(line.speech) not in used]
    train = public[600:] + local * 6
    held = public[:600] + list(town_lessons(TEST_WORDS, benchmark=True)) * 3
    args.out.mkdir(parents=True, exist_ok=True)
    for split, lines in (("train", train), ("held", held)):
        rng.shuffle(lines)
        voices = TRAIN_VOICES if split == "train" else TEST_VOICES
        assignments = [(args.synthesizer, line, str(rng.choice(voices)), int(rng.integers(147, 180)),
                        int(rng.integers(1, 2**31))) for line in lines]
        print(f"{split}: recording {len(lines):,} turns", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as workers:
            captures = [record for record in workers.map(lambda job: render(*job), assignments) if record is not None]
        save(args.out / f"{split}.npz", captures)
        print(f"{split}: {len(captures):,} audible turns, {sum(record[3] for record in captures):,} in Hearth lessons",
              flush=True)


if __name__ == "__main__":
    main()
