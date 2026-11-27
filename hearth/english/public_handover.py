"""Learn to follow spoken directions from public demonstrations on the rail."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from hearth.embodied.world import LIGHT_CHANNELS, LIGHT_END, RAYS
from .delivery_body import QuietDelivery
from .delivery_dialogue import render
from .delivery_mind import DELIVER, PICK, PLACE, SPEECH, DeliveryMind
from .delivery_training import UNSEEN
from .followup_training import SpokenPractice
from .name_world import illuminate
from .stream_experience import GroupedExperience
from .stream_training import WorkshopAudio, missing_sound


class Demonstrations:
    """Mara speaks and points with a lamp. The learner gets the microphone and camera traces."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.random = np.random.default_rng(args.seed)
        room = QuietDelivery(args.scenes, args.seed, quiet=True, decision_model=None, caregiver=None)
        rows = np.arange(room.count)
        wanted = room.fault_site
        sizes, colors = room.sizes[rows, wanted], room.colors[rows, wanted]
        tray = room.wanted_tray.copy()
        for size, color, well in UNSEEN:
            mask = (sizes == size) & (colors == color) & (tray == well)
            tray[mask] ^= 1
        self.lines = json.loads(args.lesson.read_text())
        phrases = {render(line, size, color, well) for key, examples in self.lines.items()
                   if key in ("deliver", "pick_up", "put_down", "talk") for line in examples
                   for size in range(2) for color in range(3) for well in range(2)
                   if key != "deliver" or (size, color, well) not in UNSEEN}
        self.audio = WorkshopAudio(sorted(phrases), args.teacher_voice, (146, 162, 179),
                                   voices=("en-us", "en-us+f2", "en-us+m2"), workers=10).clips
        self.material = list(zip(sizes.tolist(), colors.tolist(), tray.tolist(), strict=True))
        origin = self.random.uniform(-1.23, 1.23, room.count).astype(np.float32)
        self.view, self.light = [], []
        selection = (room.centers[rows, wanted], room.trays[rows, tray])
        for _ in range(3):
            offset = origin + self.random.uniform(-0.10, 0.10, room.count)
            room.feet += (offset - room.body_position)[:, None]
            frame = room.observe()
            picture = frame[:, :LIGHT_END].reshape(-1, RAYS, LIGHT_CHANNELS)
            beam = []
            for place in selection:
                lit = picture.copy()
                aim = place + self.random.uniform(-0.10, 0.10, room.count)
                illuminate(lit, room.body_position[:, None] + room.offsets, aim)
                beam.append(lit)
            self.view.append(frame)
            self.light.append(np.stack(beam, axis=1))
        self.view = np.stack(self.view, axis=1)
        self.light = np.stack(self.light, axis=1)

    def clip(self, key: str, row: int) -> np.ndarray:
        form = self.random.choice(self.lines[key])
        examples = self.audio[render(form, *self.material[row])]
        return examples[self.random.integers(len(examples))]

    def batch(self, amount: int):
        rng = self.random
        rows = rng.integers(len(self.view), size=amount)
        mode = rng.integers(6, size=amount)
        foreground = self.view[rows]
        picture = foreground[..., :LIGHT_END].reshape(amount, 3, RAYS, LIGHT_CHANNELS)
        demonstrated = self.light[rows].copy()
        demonstrated[mode >= 3] = picture[mode >= 3, :, None]
        demonstrated[mode == 1, :, 1] = picture[mode == 1]
        demonstrated[mode == 2, :, 0] = picture[mode == 2]
        heard = []
        for row, phase in zip(rows, mode, strict=True):
            key = ("deliver", "pick_up", "put_down", "talk", "deliver", "talk")[phase]
            clip = self.clip(key, row)
            earlier = self.clip("talk", row) if rng.random() < 0.68 else None
            context = SpokenPractice.context(clip, rng, complete=phase != 4, earlier=earlier, stale=phase == 5)
            heard.append(context)
        return foreground, demonstrated, np.stack(heard)


def study(args: argparse.Namespace) -> None:
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    data = Demonstrations(args)
    learner = GroupedExperience().to(device)
    mind = DeliveryMind(args.width, args.depth).to(device)
    hearing = [*learner.ear.parameters(), *learner.local_groups.parameters(), *learner.sound_detail.parameters()]
    optimizer = torch.optim.AdamW([*mind.parameters(), *hearing], lr=0.0006)
    for step in range(1, args.steps + 1):
        unlit, demonstrated, pressure = (torch.from_numpy(x).to(device) for x in data.batch(args.batch))
        picture = unlit[..., :LIGHT_END].unflatten(-1, (RAYS, LIGHT_CHANNELS))
        # The reflection is measured by comparing ordinary pictures before and during a gesture.
        light = (demonstrated - picture[:, :, None]).clamp_min(0).mean(dim=(1, 4)).pow(2)
        present = light.amax(dim=-1) > 0.0008
        practice = torch.where(present[:, 0], PICK, SPEECH)
        practice = torch.where(present[:, 1], torch.where(present[:, 0], DELIVER, PLACE), practice)
        focus = light / light.sum(-1, keepdim=True).clamp_min(1e-6)
        impression, direction, _ = mind.listen(learner, pressure)
        gaze = mind.locate(mind.see(unlit), impression)
        pointing = -(gaze.log_softmax(-1) * focus).sum(-1)
        grounding = (pointing * present).sum() / present.sum().clamp_min(1)
        turn = F.cross_entropy(direction, practice)
        fragment, observed = missing_sound(learner, pressure)
        sound = F.smooth_l1_loss(fragment, observed)
        loss = turn + 1.4 * grounding + 0.20 * sound
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([*mind.parameters(), *hearing], 2.0)
        optimizer.step()
        if step == 1 or step % 250 == 0 or step == args.steps:
            print(f"{step} updates, turn {turn.item():.3f}, pointing {grounding.item():.3f}, sound {sound.item():.3f}", flush=True)
        if step % 1000 == 0 or step == args.steps:
            args.out.mkdir(parents=True, exist_ok=True)
            torch.save({"format": "hearth-grouped-stream-v1", "weights": learner.state_dict(), "steps": step},
                       args.out / "ear.pt")
            torch.save({"format": "hearth-delivery-mind-v1", "width": mind.width, "depth": mind.depth,
                        "weights": mind.state_dict(), "updates": step, "demonstrations": args.scenes},
                       args.out / "mind.pt")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lesson", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--seed", type=int, default=3511151)
    parser.add_argument("--scenes", type=int, default=10000)
    parser.add_argument("--steps", type=int, default=4400)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--depth", type=int, default=4)
    args = parser.parse_args()
    if min(args.scenes, args.steps, args.batch, args.depth) < 1 or args.width < 4 or args.width % 4:
        parser.error("Use positive sizes and a width divisible by four")
    study(args)


if __name__ == "__main__":
    main()
