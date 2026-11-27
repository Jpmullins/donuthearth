"""Ground outgoing requests in experienced effort, sensation, and conversation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .care_training import care_examples
from .ear import CaregiverVoice
from .hearing_stream import BANDS
from .model import PAD, encode
from .question_training import paired_examples, physical
from .request_data import SENSATION, VIEWS
from .speech_policy import SpeechPolicy
from .stream_experience import GroupedExperience, load_stream
from .stream_training import WorkshopAudio


def sense(actor, frames: np.ndarray, sound: np.ndarray, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    episodes = []
    with torch.no_grad():
        for start in range(0, len(frames), 48):
            rows = slice(start, start + 48)
            episodes.append(actor.remember_for_answer(torch.as_tensor(frames[rows], device=device),
                                                       torch.as_tensor(sound[rows], device=device)))
    return tuple(torch.cat(batch) for batch in zip(*episodes, strict=True))


def capture(actor, data, audio: WorkshopAudio, concurrent: WorkshopAudio, seed: int, device: torch.device):
    rng = np.random.default_rng(seed)
    count = len(data["seed"])
    ambient = audio.render(rng.integers(len(audio.phrases), size=count), rng, mode="context_only")
    questions = rng.integers(len(concurrent.phrases), size=count)
    other_question = concurrent.render(questions, rng, previous_speech=False)
    quiet = np.zeros_like(ambient)
    visits = {name: tuple(sense(actor, data[name], heard, device) for heard in (quiet, ambient, other_question))
              for name in VIEWS}
    return visits, questions


def writer(actor, visits, replies, args, device: torch.device,
           rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    care_questions, care_answers, care_frames = care_examples(args.care)
    rack_questions, rack_answers, rack_traits = paired_examples(args.rack, rng)
    rack_frames = physical(CaregiverVoice(args.teacher_voice), rack_traits,
                           rng.integers(9_500_000, 18_800_000, len(rack_traits)).tolist())
    questions = care_questions + rack_questions
    answers = care_answers + rack_answers
    camera = np.concatenate((care_frames, rack_frames))
    audio = WorkshopAudio(questions, args.teacher_voice, (139, 164, 181), recent_event=True)
    heard = audio.render(np.arange(len(camera)), rng, previous_speech=True)
    remembered, hidden = sense(actor, camera, heard, device)
    if args.drive_only:
        return remembered, hidden
    with np.load(args.phrases) as file:
        demonstrations = encode(file["said"].tolist(), device)
    expressions = encode(answers, device)
    actor.requires_grad_(False)
    actor.add_request_intent()
    actor.request_intent.requires_grad_(True)
    for module in (actor.bytes, actor.compose, actor.expression):
        module.requires_grad_(True)
        module.train()
    actor.writing_order.requires_grad_(True)
    optimizer = torch.optim.AdamW((param for param in actor.parameters() if param.requires_grad), lr=0.00018)
    for step in range(args.steps):
        surroundings = visits["still_hungry"]
        request_memory, request_mask = surroundings[step % len(surroundings)]
        question_memory, question_mask = surroundings[-1]
        current = rng.integers(len(request_memory), size=24)
        paired = rng.integers(len(question_memory), size=12)
        previous = rng.integers(len(remembered), size=18)
        both = question_memory[paired]
        inputs = torch.cat((actor.intend_to_ask(request_memory[current]), actor.intend_to_ask(both), both,
                            remembered[previous]))
        padding = torch.cat((request_mask[current], question_mask[paired], question_mask[paired], hidden[previous]))
        examples = torch.cat((demonstrations[rng.integers(len(demonstrations), size=len(current))],
                              demonstrations[rng.integers(len(demonstrations), size=len(paired))],
                              replies[paired], expressions[previous]))
        target = examples[:, :(examples != PAD).sum(1).max().item()]
        logits = actor.write_logits(inputs + 0.008 * torch.randn_like(inputs), padding, target[:, :-1])
        loss = F.cross_entropy(logits.flatten(0, 1), target[:, 1:].flatten(), ignore_index=PAD)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        optimizer.step()
        if step == 0 or (step + 1) % 250 == 0 or step + 1 == args.steps:
            print(f"{step + 1} expression updates, loss {loss.item():.3f}", flush=True)
    actor.eval()
    return remembered, hidden


def learn_drive(visits, seeds: np.ndarray, dialogue, device: torch.device) -> SpeechPolicy:
    # Keep entire sets of matched visits together when selecting the threshold.
    group = torch.tensor(seeds, device=device)
    validation = torch.isin(group, group.unique()[::4])
    memories, masks, recent, labels, held = [], [], [], [], []
    for condition, surroundings in visits.items():
        for memory, mask in surroundings:
            target = memory.new_full((len(memory),), float(condition == "still_hungry"))
            for used in (False, True) if condition == "still_hungry" else (False,):
                memories.append(memory)
                masks.append(mask)
                recent.append(torch.rand_like(target) * 0.30 + (0.68 if used else 0))
                labels.append(torch.zeros_like(target) if used else target)
                held.append(validation)
    memory, mask = dialogue
    memories.append(memory)
    masks.append(mask)
    recent.append(memory.new_zeros(len(memory)))
    labels.append(memory.new_zeros(len(memory)))
    held.append(torch.zeros(len(memory), dtype=torch.bool, device=device))
    memory, mask, recent, labels, validation = map(torch.cat, (memories, masks, recent, labels, held))
    trained = SpeechPolicy().to(device)
    optimizer = torch.optim.AdamW(trained.parameters(), lr=0.0007)
    train = (~validation).nonzero().flatten()
    for _ in range(1100):
        sample = train[torch.randint(len(train), (64,), device=device)]
        score = trained(memory[sample] + 0.012 * torch.randn_like(memory[sample]), mask[sample], recent[sample])
        weight = 1 + 2.0 * labels[sample]
        loss = F.binary_cross_entropy_with_logits(score, labels[sample], weight=weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        score = trained(memory[validation], mask[validation], recent[validation])
        target = labels[validation].bool()
        cutoffs = torch.quantile(score, torch.linspace(0.25, 0.95, 32, device=device))
        fires = score[:, None] > cutoffs
        chooses = (fires & target[:, None]).sum(0) - 2 * (fires & ~target[:, None]).sum(0)
        trained.cutoff = float(cutoffs[chooses.argmax()])
    return trained.eval()


@torch.inference_mode()
def evaluate(actor, policy, visits, data, audio, device: torch.device) -> dict:
    totals = {}
    for condition, surroundings in visits.items():
        totals[condition] = []
        for memory, mask in surroundings:
            score = policy(memory, mask, memory.new_zeros(len(memory)))
            totals[condition].append(int((score > policy.cutoff).sum()))
    paired = data["still_hungry"].copy()
    paired[:, :, SENSATION] = data["comfortable"][:, :, SENSATION]
    count = len(paired)
    silence = np.zeros((count, audio.width, BANDS), dtype=np.float32)
    memory, mask = sense(actor, paired, silence, device)
    replaced = int((policy(memory, mask, memory.new_zeros(count)) > policy.cutoff).sum())
    examples = []
    memory, mask = visits["still_hungry"][0]
    positive = (policy(memory, mask, memory.new_zeros(count)) > policy.cutoff).nonzero().flatten()
    for answer in actor.write(actor.intend_to_ask(memory[positive[:18]]), mask[positive[:18]]) if len(positive) else []:
        examples.append(answer.decode(errors="replace"))
    memory, mask = visits["still_hungry"][-1]
    named = actor.write(actor.intend_to_ask(memory[:8]), mask[:8])
    ordinary = actor.write(memory[:8], mask[:8])
    competing = [{"initiating": first.decode(errors="replace"), "replying": second.decode(errors="replace")}
                 for first, second in zip(named, ordinary, strict=True)]
    return {"matched_visits": count, "starts_by_condition": totals,
            "sound_conditions": ["quiet", "earlier unrelated speech", "current question"],
            "expressions_with_current_question": competing,
            "starts_after_replacing_sensation": replaced, "examples": examples}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--visits", type=Path, nargs="+", required=True)
    parser.add_argument("--held-out", type=Path, required=True)
    parser.add_argument("--phrases", type=Path, required=True)
    parser.add_argument("--care", type=Path, nargs="+", required=True)
    parser.add_argument("--rack", type=Path, required=True)
    parser.add_argument("--reports", type=Path, required=True, help="Earlier unrelated workshop speech")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2150)
    parser.add_argument("--drive-only", action="store_true", help="Retain Ember's learned expression while practicing when to ask")
    parser.add_argument("--seed", type=int, default=482775)
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("Choose a positive number of updates")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    actor, source = load_stream(args.checkpoint, device)
    if not isinstance(actor, GroupedExperience):
        parser.error("Use the grouped workshop learner")
    histories = []
    for path in args.visits:
        with np.load(path) as recorded:
            histories.append({key: recorded[key] for key in (*VIEWS, "seed")})
    data = {key: np.concatenate([item[key] for item in histories]) for key in histories[0]}
    with np.load(args.held_out) as check, np.load(args.reports) as reports, np.load(args.care[-1]) as care:
        if set(data["seed"]) & set(check["seed"]) or len(set(data["seed"])) < 4:
            parser.error("Use at least four training batches and independent evaluation visits")
        ambience = WorkshopAudio(list(dict.fromkeys(reports["said"].tolist())), args.teacher_voice, (145, 177),
                                  recent_event=True)
        concurrent = WorkshopAudio(care["question"].tolist(), args.teacher_voice, (145, 177), recent_event=True)
        practice, prompts = capture(actor, data, ambience, concurrent, args.seed, device)
        replies = encode(care["persisted"][prompts].tolist(), device)
        dialogue = writer(actor, practice, replies, args, device, np.random.default_rng(args.seed))
        drive = learn_drive(practice, data["seed"], dialogue, device)
        fresh, _ = capture(actor, check, ambience, concurrent, args.seed + 307, device)
        result = evaluate(actor, drive, fresh, check, ambience, device)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({**source, "weights": actor.state_dict(),
                "with_request_intent": actor.request_intent is not None,
                "request_updates": source.get("request_updates", 0) + (0 if args.drive_only else args.steps)},
               args.out / "ember.pt")
    torch.save({"format": "hearth-speech-policy-v1", "weights": drive.state_dict(), "cutoff": drive.cutoff,
                "answer_aware": True}, args.out / "request.pt")
    (args.out / "matched-evidence.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
