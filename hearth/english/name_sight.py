"""Learn what Mara is showing and recognize it after the rail is rearranged."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from hearth.embodied.world import LIGHT_CHANNELS, LIGHT_END, RAYS
from .name_hearing import NAME_WIDTH
from .name_world import DETAILED_VIEW, NamingRail


class NameSight(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.reflectance = nn.Sequential(nn.Conv1d(3 * LIGHT_CHANNELS, 96, 5, padding=2), nn.GELU(),
                                          nn.Conv1d(96, NAME_WIDTH, 3, padding=1), nn.GELU())
        self.illuminator = nn.Conv1d(NAME_WIDTH, 1, 1)
        self.attention = nn.Sequential(nn.AdaptiveMaxPool1d(1), nn.Flatten(1), nn.Linear(NAME_WIDTH, 1))
        self.visual_name = nn.Conv1d(NAME_WIDTH, NAME_WIDTH, 1)
        self.samples = RAYS

    def forward(self, view: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        optics = view if view.ndim == 4 else view[..., :LIGHT_END].unflatten(-1, (RAYS, LIGHT_CHANNELS))
        local = torch.cat((optics[:, -1], optics.mean(1), optics.amax(1) - optics.amin(1)), dim=-1)
        information = self.reflectance(local.transpose(1, 2))
        return self.visual_name(information), self.illuminator(information).squeeze(1), self.attention(information).squeeze(1)

    @staticmethod
    def saw(objects: Tensor, lamp: Tensor) -> Tensor:
        return F.normalize((objects * lamp.softmax(-1)[:, None]).sum(-1), dim=1)

    @staticmethod
    def find(objects: Tensor, pictured: Tensor) -> Tensor:
        return 12 * (F.normalize(objects, dim=1) * pictured[:, :, None]).sum(1)

    @staticmethod
    def motor_focus(locations: Tensor) -> Tensor:
        if locations.size(-1) == RAYS:
            return locations
        narrow = torch.linspace(-1, 1, locations.size(-1), device=locations.device)
        wide = torch.linspace(-1, 1, RAYS, device=locations.device)
        spread = (1 - (narrow[:, None] - wide[None]).abs() / (2 / (RAYS - 1))).clamp_min(0)
        return locations @ spread


class QuietNaming(NamingRail):
    def _caregiver_turns(self) -> np.ndarray:
        return np.zeros(self.count, dtype=bool)


def views(seed: int, count: int, *, detailed: bool = False):
    rng = np.random.default_rng(seed)
    room = QuietNaming(count, seed, decision_model=None, caregiver=None, quiet=True)
    projection = DETAILED_VIEW if detailed else room.offsets
    indices = np.arange(count)
    spool = room.shown[:, 0]
    center = room.centers[indices, spool].copy()
    original = rng.uniform(-0.48, 0.48, count)
    room.show_light[:] = center + rng.uniform(-0.055, 0.055, count)

    def camera(where):
        shots = []
        for i in range(3):
            movement = rng.uniform(-0.071, 0.071, count) if i < 2 else 0
            room.feet += (where + movement - room.body_position)[:, None]
            shots.append(room.detail_view() if detailed else room.physical_view())
        return np.stack(shots, axis=1)

    def caution(where, at):
        attention = (1 - abs(at[:, None] - (where[:, None] + projection)) / (0.48 if detailed else 0.74)).clip(min=0)
        return (attention / attention.sum(1, keepdims=True).clip(min=1e-6)).astype(np.float32)

    shown = camera(original)
    looking = caution(original, center)
    room.show_light[:] = np.nan
    room.centers[:] = np.take_along_axis(room.centers, rng.random(room.centers.shape).argsort(axis=1), axis=1)
    center = room.centers[indices, spool].copy()
    following = rng.choice((0.0, 0.35, 0.75, 1.0), count) * center + rng.uniform(-0.28, 0.28, count)
    moved = camera(following)
    where = caution(following, center)
    # Some scenes have the lamp on a different spool, with identical stock.
    other = room.centers[indices, room.shown[:, 1]]
    room.show_light[:] = other
    foil = camera(following)
    return shown, looking, moved, where, foil, caution(following, other)


def load_name_sight(path: Path, device: torch.device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("format") != "hearth-name-sight-v1":
        raise ValueError("Expected the learner's visual naming checkpoint")
    model = NameSight().to(device)
    model.load_state_dict(saved["weights"])
    model.samples = int(saved.get("samples", RAYS))
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=6708581)
    parser.add_argument("--scenes", type=int, default=14600)
    parser.add_argument("--steps", type=int, default=3200)
    parser.add_argument("--batch", type=int, default=80)
    parser.add_argument("--detailed", action="store_true", help="Practice with the finer visual samples")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.scenes, args.steps, args.batch) < 1:
        parser.error("Choose positive numbers of scenes, training steps, and observations per sample")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    model = NameSight().to(device)
    images, focus, moved, object_place, other, other_focus = (torch.from_numpy(v).to(device) for v in
                                                            views(args.seed, args.scenes, detailed=args.detailed))
    optim = torch.optim.AdamW(model.parameters(), lr=0.00067)
    for step in range(args.steps):
        i = rng.integers(len(images), size=args.batch)
        surface, point, bright = model(images[i])
        familiar, _, dark = model(moved[i])
        alternative, light, clear = model(other[i])
        impression = model.saw(surface, point)
        competing = model.saw(alternative, light)
        contrast = model.find(familiar, competing)
        after = model.find(familiar, impression)
        opinion = -(point.log_softmax(1) * focus[i]).sum(1).mean()
        orientation = -(after.log_softmax(1) * object_place[i]).sum(1).mean()
        pointing = -(light.log_softmax(1) * other_focus[i]).sum(1).mean()
        other_spool = -(contrast.log_softmax(1) * other_focus[i]).sum(1).mean()
        detecting = F.softplus(-bright).mean() + F.softplus(dark).mean() + F.softplus(-clear).mean()
        objective = 0.57 * (opinion + pointing) + orientation + other_spool + 0.32 * detecting
        optim.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optim.step()
        if step == 0 or (step + 1) % 350 == 0 or step + 1 == args.steps:
            print(f"{step + 1} visual updates, lamp {opinion.item():.3f}, moved spool {orientation.item():.3f}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    samples = len(DETAILED_VIEW) if args.detailed else RAYS
    torch.save({"format": "hearth-name-sight-v1", "weights": model.state_dict(), "updates": args.steps, "samples": samples},
               args.out / "sight.pt")
    result = {"scenes": 0, "noticed_light": 0, "located_rearranged_spool": 0, "dark_marked_as_lit": 0}
    model.eval()
    with torch.inference_mode():
        groups = (np.array_split(v, 8) for v in views(args.seed + 64644, 768, detailed=args.detailed))
        for image, focus, next_camera, where, foil, other_at in zip(*groups, strict=True):
            image, moved, other = (torch.from_numpy(v).to(device) for v in (image, next_camera, foil))
            surface, weight, bright = model(image)
            after, _, dark = model(moved)
            alternative, light, clear = model(other)
            chosen = model.find(after, model.saw(surface, weight)).argmax(1).cpu().numpy()
            secondary = model.find(after, model.saw(alternative, light)).argmax(1).cpu().numpy()
            result["scenes"] += len(focus)
            result["noticed_light"] += int((bright.sigmoid() > 0.75).sum())
            result["dark_marked_as_lit"] += int((dark.sigmoid() > 0.75).sum())
            margin = (samples - 1) // (RAYS - 1)
            result["located_rearranged_spool"] += int(((abs(chosen - where.argmax(1)) <= margin) &
                                                         (abs(secondary - other_at.argmax(1)) <= margin)).sum())
    (args.out / "sight-metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    main()
