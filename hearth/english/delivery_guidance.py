"""Practice carrying with the camera targets produced by Ember's learned listener."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from hearth.embodied.world import FRAME_SIZE, RAYS
from .delivery_body import CarryPractice, DeliveryPractice, practice_body
from .delivery_dialogue import render
from .delivery_mind import PICK, PLACE, load_delivery_mind
from .followup_training import SpokenPractice
from .stream_experience import load_stream
from .stream_training import WorkshopAudio


@torch.inference_mode()
def camera_requests(learner, mind, lesson, acoustic, seed: int, device):
    rng = np.random.default_rng(seed)
    speech = [[render(line, size, color) for line in lesson["pick_up"][:26]] for size in range(2) for color in range(3)]
    speech.extend([render(line, tray=tray) for line in lesson["put_down"][:26]] for tray in range(2))
    recordings = WorkshopAudio([line for choices in speech for line in choices], acoustic, (150, 177), workers=8)
    choices = []
    for i, lines in enumerate(speech):
        cues = [SpokenPractice.context(clip, rng, complete=True) for line in lines for clip in recordings.clips[line]]
        aim, selected, _ = mind.listen(learner, torch.from_numpy(np.stack(cues)).to(device))
        observed = selected.argmax(1) == (PICK if i < 6 else PLACE)
        embeddings = aim[observed, int(i >= 6)].cpu().numpy()
        if len(embeddings) < 3:
            raise RuntimeError("Ember supplied too few audio impressions for handover practice")
        choices.append(embeddings)
    return choices


class GuidedDelivery(DeliveryPractice):
    def __init__(self, count, seed, mind, patterns, device, *, mixed: float = 0.0) -> None:
        self.mind, self.patterns, self.device = mind, patterns, device
        self.mixed = mixed
        self.handoff = torch.zeros(count, 2, mind.width, device=device)
        self.visual = np.zeros(count, dtype=bool)
        self.camera_history = None
        super().__init__(count, seed, rest=0.16 if mixed else 0.0, late_tray=True)

    def _next_jobs(self, mask):
        super()._next_jobs(mask)
        if not self.resting_bench or not mask.any():
            return
        self.visual[mask] = self.marker_random.random(mask.sum()) < self.mixed
        for i in np.flatnonzero(mask):
            spool = self.fault_site[i]
            features = (3 * self.sizes[i, spool] + self.colors[i, spool], 6 + self.wanted_tray[i])
            heard = [self.patterns[feature][self.marker_random.integers(len(self.patterns[feature]))] for feature in features]
            self.handoff[i] = torch.from_numpy(np.stack(heard)).to(self.device)

    @torch.no_grad()
    def observe(self):
        frames = super().observe()
        current = torch.from_numpy(frames[:, :FRAME_SIZE]).to(self.device)
        if self.camera_history is None:
            self.camera_history = current[:, None].expand(-1, 3, -1)
        else:
            self.camera_history = torch.cat((self.camera_history[:, 1:], current[:, None]), dim=1)
        rays = self.mind.locate(self.mind.see(self.camera_history), self.handoff).softmax(-1).cpu().numpy()
        rows = ~self.visual
        rays[self.waiting] = 0
        rays[self.clock < self.reveal_tray_at, 1] = 0
        frames[rows, FRAME_SIZE:] = rays[rows].reshape(-1, 2 * RAYS)
        return frames


@torch.inference_mode()
def validate(body, mind, patterns, seed, device):
    room = GuidedDelivery(128, seed, mind, patterns, device)
    frame = room.observe()
    memory = body.start(room.count)
    previous = torch.full((room.count, 5), -1, dtype=torch.long, device=device)
    ended = np.zeros(room.count, dtype=bool)
    good = np.zeros_like(ended)
    while not ended.all():
        traces = torch.from_numpy(frame).to(device)
        previous, memory = body.carry(traces[:, :FRAME_SIZE], traces[:, FRAME_SIZE:].reshape(-1, 2, RAYS), previous, memory)
        frame, _, result = room.step(previous.cpu().numpy())
        good |= result["right_delivery"] & ~ended
        ended |= result["done"]
    return int(good.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ear", type=Path, required=True)
    parser.add_argument("--body", type=Path, required=True)
    parser.add_argument("--mind", type=Path, required=True)
    parser.add_argument("--lesson", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--ticks", type=int, default=1_200_000)
    parser.add_argument("--worlds", type=int, default=224)
    parser.add_argument("--seed", type=int, default=8039491)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    learner, _ = load_stream(args.ear, device)
    mind, _ = load_delivery_mind(args.mind, device)
    cues = camera_requests(learner, mind, json.loads(args.lesson.read_text()), args.teacher_voice, args.seed + 656, device)
    trainer = CarryPractice(args.worlds, args.seed, args.body, device, resume=True)
    trainer.world = GuidedDelivery(args.worlds, args.seed + 842, mind, cues, device, mixed=0.25)
    seed = args.seed + 38572
    print("Matched guidance before practice", validate(trainer.agent, mind, cues, seed, device), "/128", flush=True)
    practice_body(trainer, args, device, validate=lambda agent: validate(agent, mind, cues, seed, device))


if __name__ == "__main__":
    main()
