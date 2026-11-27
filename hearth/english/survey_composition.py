"""Learn separately how a heard direction moves attention from a visible reference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .model import encode
from .stream_experience import load_stream
from .stream_training import WorkshopAudio
from .survey_data import DIRECTIONS, words
from .survey_training import EarlierLearning, evaluate, vocabulary, writing_loss


def movement_lessons(templates: list[str]) -> list[str]:
    explicit = ("<side>.", "Look <side>.", "Look to the <side>.", "A step to the <side>.",
                "Move your eyes to the <side>.", "Take a look on the <side> of it.",
                "The neighbor to the <side>.", "I mean the fitting on its <side>.",
                "See what's directly <side> of that one.")
    generic = (line.replace("<size> <color> ", "") for line in templates)
    return list(dict.fromkeys((*explicit, *(line for line in generic if "<size>" not in line and "<color>" not in line))))


def learn_direction(navigator, templates, args, device, rng) -> None:
    instructions = movement_lessons(templates)
    audible = [template.replace("<side>", side).encode() for side in DIRECTIONS for template in instructions]
    sound = WorkshopAudio(audible, args.teacher_voice, (134, 160, 184), recent_event=True, voices=("en-us", "en-us+f2"))
    optimizer = torch.optim.AdamW(navigator.direction.parameters(), lr=0.0009)
    for step in range(args.direction_steps):
        choice = rng.integers(len(audible), size=52)
        history = torch.from_numpy(sound.render(choice, rng, previous_speech=step % 3 == 0)).to(device)
        demonstrated_side = torch.as_tensor(choice // len(instructions), device=device)
        loss = F.cross_entropy(navigator.direction_logits(history), demonstrated_side)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    navigator.direction.requires_grad_(False)
    print(f"Direction practiced in {len(audible)} spoken forms without a named reference", flush=True)


def learn(actor, data, phrases, args, device) -> None:
    rng = np.random.default_rng(args.seed)
    actor.requires_grad_(False)
    actor.add_survey_navigation()
    nav = actor.survey_navigation
    learn_direction(nav, phrases["questions"], args, device, rng)
    questions, base = vocabulary(phrases["questions"], data["anchor"], data["direction"])
    sound = WorkshopAudio(questions, args.teacher_voice, (144, 176), recent_event=True, voices=("en-us", "en-us+f2"))
    previous = EarlierLearning(args, device, rng)
    forms = sorted(phrases["answers"], key=len)[:14]
    production = encode([words(form, label) for label in range(4) for form in forms], device)
    frames = [torch.as_tensor(data[key], device=device) for key in ("visible", "rearranged")]
    flashes = [torch.as_tensor(data[key], device=device) for key in ("flashes", "moved_flashes")]
    another = [torch.as_tensor(data[key], device=device) for key in ("opposite_flash", "moved_opposite_flash")]
    labels = [data["target"], data["other"]]
    for part in (actor.compose, actor.bytes, actor.expression):
        part.requires_grad_(True)
        part.train()
    actor.writing_order.requires_grad_(True)
    optimizer = torch.optim.AdamW((p for p in actor.parameters() if p.requires_grad), lr=0.00028)
    for step in range(args.steps):
        variant = step % 2
        rows = rng.integers(len(base), size=args.batch)
        need = base[rows] + rng.integers(len(phrases["questions"]), size=len(rows))
        heard = torch.from_numpy(sound.render(need, rng, previous_speech=step % 3 != 0)).to(device)
        visible = frames[variant][rows]
        with torch.no_grad():
            memory, _ = actor.remember(visible, heard)
            reference = actor.where_to_look(memory, visible.size(1))[..., 0].softmax(-1)
            rehearsal = previous.sample(actor, rng)
        attended, _ = nav.attended_view(visible, heard, reference)
        encoded = production[labels[variant][rows] * len(forms) + rng.integers(len(forms), size=len(rows))]
        reply = writing_loss(actor, attended[:, None], heard.new_zeros((len(rows), 1), dtype=torch.bool), encoded)
        both = nav.all_neighbors(nav.lights(visible), reference)
        direct = flashes[variant][rows, :, 1]
        indirect = another[variant][rows]
        direct_points_right = torch.as_tensor(data["direction"][rows], device=device, dtype=torch.bool)[:, None]
        left_ray = torch.where(direct_points_right, indirect, direct)
        right_ray = torch.where(direct_points_right, direct, indirect)
        glow = torch.stack((left_ray, right_ray), dim=1)
        indicated = glow / glow.sum(-1, keepdim=True).clamp_min(1e-6)
        follow = -(indicated * both.log_softmax(-1)).sum(-1).mean()
        should_survey = nav.activate(memory[:, 0])
        other_memory = torch.cat([prior[0][:, 0] for prior in rehearsal])
        role = F.softplus(-should_survey).mean() + F.softplus(nav.activate(other_memory)).mean()
        remember = sum(writing_loss(actor, *pair) for pair in rehearsal)
        loss = reply + .72 * follow + .20 * role + .30 * remember
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        optimizer.step()
        if step == 0 or (step + 1) % 250 == 0 or step + 1 == args.steps:
            print(f"{step + 1} combined lessons, reply loss {reply.item():.3f}, scan loss {follow.item():.3f}", flush=True)
    actor.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--visits", type=Path, required=True)
    parser.add_argument("--phrases", type=Path, required=True)
    parser.add_argument("--held-out", type=Path, required=True)
    parser.add_argument("--new-wordings", type=Path, required=True)
    parser.add_argument("--care", type=Path, required=True)
    parser.add_argument("--rack", type=Path, required=True)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--request-words", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2350)
    parser.add_argument("--direction-steps", type=int, default=1200)
    parser.add_argument("--batch", type=int, default=36)
    parser.add_argument("--seed", type=int, default=568140)
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--voice-variant", default="en-us+m3")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.direction_steps, args.steps, args.batch) <= 0:
        parser.error("Choose positive practice counts")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    actor, existing = load_stream(args.checkpoint, device)
    if getattr(actor, "survey_focus", None) is None:
        parser.error("Start with the learned optical survey focus")
    phrases = json.loads(args.phrases.read_text())
    test = json.loads(args.new_wordings.read_text())["questions"]
    with np.load(args.visits) as visits, np.load(args.held_out) as check:
        if set(zip(visits["anchor"], visits["direction"])) & set(zip(check["anchor"], check["direction"])):
            parser.error("Use unseen combinations for the check")
        if set(test) & set(phrases["questions"]):
            parser.error("Use independent wordings for the check")
        learn(actor, visits, phrases, args, device)
        args.out.mkdir(parents=True, exist_ok=True)
        torch.save({**existing, "weights": actor.state_dict(), "with_survey_navigation": True,
                    "navigation_updates": args.steps}, args.out / "ember.pt")
        result = evaluate(actor, args, check, test, device)
    (args.out / "metrics.json").write_text(json.dumps({"written": result}, indent=2) + "\n")
    print(result["scores"], result["focus"], flush=True)


if __name__ == "__main__":
    main()
