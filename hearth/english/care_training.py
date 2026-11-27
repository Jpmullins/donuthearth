"""Learn to answer about a felt need and about what changed after using the port."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from hearth.embodied.world import LIGHT_END
from .care_data import TOPICS, classify
from .ear import CaregiverVoice
from .hearing_stream import SLICES
from .model import PAD, encode
from .question_training import evaluate as assess_rack, paired_examples, physical
from .stream_experience import DialogueExperience, GroupedExperience, StreamExperience, load_stream
from .stream_training import WorkshopAudio, corpus, missing_sound


SENSATION = LIGHT_END + 6


def care_examples(paths: list[Path]) -> tuple[list[bytes], list[bytes], np.ndarray]:
    questions, utterances, histories = [], [], []
    for path in paths:
        with np.load(path) as data:
            outcomes = [("eased", "open_frames"), ("persisted", "blocked_frames")]
            if "comfortable_frames" in data:
                outcomes.append(("unchanged", "comfortable_frames"))
            for answer, observation in outcomes:
                questions.extend(data["question"].tolist())
                utterances.extend(data[answer].tolist())
                histories.extend(data[observation])
    return questions, utterances, np.stack(histories)


def learn(model: StreamExperience, args: argparse.Namespace, device: torch.device) -> None:
    rng = np.random.default_rng(args.seed)
    care_q, care_a, care_seen = care_examples(args.examples)
    rack_examples = [paired_examples(path, rng) for path in args.questions]
    rack_q = [question for prompts, _, _ in rack_examples for question in prompts]
    rack_a = [answer for _, answers, _ in rack_examples for answer in answers]
    rack_traits = np.concatenate([traits for _, _, traits in rack_examples])
    tutor = CaregiverVoice(args.teacher_voice)
    rack_seen = physical(tutor, rack_traits, rng.integers(3_250_000, 9_800_000, len(rack_traits)).tolist())
    seen = torch.as_tensor(np.concatenate((care_seen, rack_seen)), device=device)
    speech = encode(care_a + rack_a, device)
    grouped = isinstance(model, GroupedExperience)
    sound = WorkshopAudio(care_q + rack_q, args.teacher_voice, (134, 159, 179), recent_event=grouped,
                          voices=("en-us", "en-us+f2") if grouped else ("en-us",))
    with np.load(args.reports) as reports:
        old_camera = torch.as_tensor(reports["physical"], device=device)
        old_speech = encode(reports["said"].tolist(), device)
    model.requires_grad_(False)
    parts = (model.compose, model.bytes, model.expression)
    for part in parts:
        part.requires_grad_(True)
        part.train()
    model.writing_order.requires_grad_(True)
    if grouped:
        writer = [item for item in model.parameters() if item.requires_grad]
        for part in (model.ear, model.local_groups, model.broad_groups, model.local_sound, model.sound_detail):
            part.requires_grad_(True)
        model.acoustic_order.requires_grad_(True)
        model.event_order.requires_grad_(True)
        writer_ids = {id(item) for item in writer}
        ear = [item for item in model.parameters() if item.requires_grad and id(item) not in writer_ids]
        optimizer = torch.optim.AdamW([{"params": writer}, {"params": ear, "lr": 0.00008}], lr=0.00024)
        inspection, words = corpus(args.inspections, device)
        inspection_audio = WorkshopAudio(words, args.teacher_voice, (137, 173), recent_event=True)
    else:
        model.dialogue_ear.requires_grad_(True)
        model.dialogue_order.requires_grad_(True)
        optimizer = torch.optim.AdamW((item for item in model.parameters() if item.requires_grad), lr=0.00018)
    for step in range(args.steps):
        current = rng.integers(len(care_q), size=args.batch)
        previous = rng.integers(len(care_q), len(seen), size=args.batch // 2)
        rows = np.concatenate((current, previous))
        heard = torch.from_numpy(sound.render(rows, rng, previous_speech=step % 3 == 0)).to(device)
        reports = rng.integers(len(old_camera), size=args.batch // 4)
        visual = torch.cat((seen[rows], old_camera[reports]))
        examples = torch.cat((speech[rows], old_speech[reports]))
        audible = F.pad(heard, (0, 0, 0, 0, 0, len(reports)))
        target = examples[:, :(examples != PAD).sum(1).max().item()]
        latent, mask = model.remember_for_answer(visual + torch.randn_like(visual) * 0.006, audible)
        words = model.write_logits(latent, mask, target[:, :-1])
        loss = F.cross_entropy(words.flatten(0, 1), target[:, 1:].flatten(), ignore_index=PAD)
        if grouped and step % 2 == 0:
            rows = rng.integers(len(inspection), size=args.batch // 2)
            stream = torch.from_numpy(inspection_audio.render(rows, rng, mode="training")).to(device)
            before = inspection[rows, :1]
            observed = inspection[rows, -1, :LIGHT_END]
            memory, _ = model.remember(before, stream)
            prediction, _ = model.anticipate(memory, before)
            weight = 1 + 10 * (before[:, 0, :LIGHT_END] - observed).abs()
            reconstructed, target_sound = missing_sound(model, heard)
            loss = loss + 5 * ((prediction - observed).square() * weight).mean()
            loss = loss + 0.5 * F.mse_loss(reconstructed, target_sound)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 0 or (step + 1) % 200 == 0 or step + 1 == args.steps:
            print(f"{step + 1:5} updates  dialogue loss {loss.item():.3f}", flush=True)
    model.eval()


@torch.inference_mode()
def assess(model: StreamExperience, path: Path, teacher: str, device: torch.device, seed: int,
           *, voice_variant: str = "en-us", listen_back: Callable[[list[bytes]], list[bytes]] | None = None) -> dict:
    with np.load(path) as cases:
        first, second, topics = (torch.as_tensor(cases[field], device=device)
                                 for field in ("open_frames", "blocked_frames", "topic"))
        quiet = torch.as_tensor(cases["comfortable_frames"], device=device) if "comfortable_frames" in cases else None
        prompts = cases["question"].tolist()
    audio = WorkshopAudio(prompts, teacher, (144, 171), recent_event=isinstance(model, GroupedExperience),
                          voices=(voice_variant,))
    stream = torch.from_numpy(audio.render(np.arange(len(prompts)), np.random.default_rng(seed),
                                          previous_speech=False)).to(device)

    def report(frames: torch.Tensor) -> list[bytes]:
        written = model.write(*model.remember_for_answer(frames, stream))
        return listen_back(written) if listen_back else written

    def grade(lines: list[bytes], expected: bool | list[bool]) -> np.ndarray:
        wants = [expected] * len(lines) if isinstance(expected, bool) else expected
        return np.array([classify(answer, topic) is value for answer, topic, value in
                         zip(lines, topics.tolist(), wants, strict=True)])

    eased, still = report(first), report(second)
    correct_eased, correct_still = grade(eased, True), grade(still, False)
    hidden_first, hidden_second = first.clone(), second.clone()
    hidden_first[:, :, SENSATION] = 0.45
    hidden_second[:, :, SENSATION] = 0.45
    paired = correct_eased & correct_still
    hidden = grade(report(hidden_first), True) & grade(report(hidden_second), False)
    by_topic = {}
    for i, topic in enumerate(TOPICS):
        rows = topics.cpu().numpy() == i
        by_topic[topic] = {"pairs": int(rows.sum()), "flow_open": int((rows & correct_eased).sum()),
                           "flow_blocked": int((rows & correct_still).sum()),
                           "both": int((rows & paired).sum()), "both_without_sensation": int((rows & hidden).sum())}
    comfortable = []
    if quiet is not None:
        comfortable = report(quiet)
        truth = [topic != 0 for topic in topics.tolist()]
        correct_quiet = grade(comfortable, truth)
        flat_first, flat_quiet = first.clone(), quiet.clone()
        flat_first[:, :, SENSATION] = first[:, -1:, SENSATION]
        flat_quiet[:, :, SENSATION] = quiet[:, -1:, SENSATION]
        no_history = grade(report(flat_first), True) & grade(report(flat_quiet), truth)
        for i, topic in enumerate(TOPICS):
            rows = topics.cpu().numpy() == i
            by_topic[topic].update(comfortable=int((rows & correct_quiet).sum()),
                                  all_three=int((rows & paired & correct_quiet).sum()),
                                  eased_and_comfortable_with_flat_sensation=int((rows & no_history).sum()))
    return {"scores": by_topic, "examples": [{"question": prompt.decode(errors="replace"),
             "eased": a.decode(errors="replace"), "persisted": b.decode(errors="replace"),
             "comfortable": comfortable[i].decode(errors="replace") if comfortable else None}
             for i, (prompt, a, b) in enumerate(zip(prompts[:18], eased[:18], still[:18], strict=True))]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--examples", type=Path, nargs="+", required=True)
    parser.add_argument("--held-out", type=Path, required=True)
    parser.add_argument("--questions", type=Path, nargs="+", required=True)
    parser.add_argument("--held-out-questions", type=Path)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--inspections", type=Path, help="Sensed inspections for rehearsing anticipation with a shared ear")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2300)
    parser.add_argument("--batch", type=int, default=26)
    parser.add_argument("--seed", type=int, default=883467)
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.steps <= 0 or args.batch < 4:
        parser.error("Choose positive steps and a batch of at least four")
    with np.load(args.held_out) as fresh:
        for path in args.examples:
            with np.load(path) as seen:
                if set(fresh["seed"]) & set(seen["seed"]):
                    parser.error("Use independent test visits to the port")
    if args.held_out_questions:
        with np.load(args.held_out_questions) as fresh:
            for path in args.questions:
                with np.load(path) as seen:
                    if set(seen["seed"]) & set(fresh["seed"]):
                        parser.error("Use independent test inspections")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model, source = load_stream(args.checkpoint, device)
    if isinstance(model, GroupedExperience) and not args.inspections:
        parser.error("Supply recorded inspections to rehearse the grouped ear's view predictions")
    if not isinstance(model, (DialogueExperience, GroupedExperience)):
        parser.error("Use a dialogue or grouped-hearing checkpoint")
    before = assess(model, args.held_out, args.teacher_voice, device, args.seed + 391)
    print("Before practice", before["scores"], flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    learn(model, args, device)
    torch.save({**source, "weights": model.state_dict(), "care_updates": args.steps, "body_history_span": 19},
               args.out / "ember.pt")
    after = assess(model, args.held_out, args.teacher_voice, device, args.seed + 391)
    metrics = {"before": before, "learned": after}
    if args.held_out_questions:
        rack = argparse.Namespace(**{**vars(args), "held_out": args.held_out_questions,
                                     "recent_event": isinstance(model, GroupedExperience)})
        metrics["rack_dialogue"] = assess_rack(model, rack, device)
        print("Rack dialogue", metrics["rack_dialogue"]["scores"], flush=True)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print("After practice", after["scores"], flush=True)


if __name__ == "__main__":
    main()
