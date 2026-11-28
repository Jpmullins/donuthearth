"""Learn a causal model of speech units from Ember's recorded encounters."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .minecraft_mind import attention
from .minecraft_voice import MIN_MOTOR_STEPS, PHRASE_STEPS, STRIDE, Mouth, normalize_length

if TYPE_CHECKING:
    from .minecraft_grounding import Encounter


UNITS = 192
END, BEGIN, PADDING = UNITS, UNITS + 1, UNITS + 2
PAST_STEPS = 48
VOICE_STEPS = PHRASE_STEPS // STRIDE
HELD_TURNS = 32
HOLDOUT_GAP = 80


@dataclass
class PhraseTurn:
    view: Tensor
    previous: Tensor
    units: Tensor


class PhraseSequence(nn.Module):
    """Predict the next learned sound unit from the scene and prior sound units."""

    def __init__(self, vision_width: int, glimpses: int, width: int = 128):
        super().__init__()
        self.see = nn.Sequential(nn.Flatten(), nn.LayerNorm(glimpses * vision_width), nn.Linear(glimpses * vision_width, width))
        self.embed = nn.Embedding(PADDING + 1, width, padding_idx=PADDING)
        self.position = nn.Parameter(torch.randn(1 + PAST_STEPS + VOICE_STEPS + 1, width) * 0.03)
        self.listen = attention(width, 3)
        self.next = nn.Linear(width, END + 1)

    def forward(self, sight: Tensor, earlier: Tensor, prefix: Tensor) -> Tensor:
        sounds = torch.cat((earlier, prefix), dim=1)
        tokens = torch.cat((self.see(sight).unsqueeze(1), self.embed(sounds)), dim=1)
        padding = F.pad(sounds.eq(PADDING), (1, 0), value=False)
        causal = torch.ones(tokens.size(1), tokens.size(1), device=tokens.device, dtype=torch.bool).triu(1)
        predicted = self.listen(tokens + self.position[:tokens.size(1)], mask=causal,
                                src_key_padding_mask=padding, is_causal=True)
        return self.next(predicted[:, 1 + earlier.size(1):])


def earlier_turn(episode: Encounter, previous: Encounter | None) -> bool:
    """Use the preceding sound only when it was fully heard before this one began."""
    return previous is not None and 0 <= episode.onset - previous.finished <= 240


def training_before_holdout(episodes: list[Encounter], hold: int) -> list[Encounter]:
    cutoff = episodes[-hold].onset - HOLDOUT_GAP
    return [episode for episode in episodes[:-hold] if episode.finished < cutoff]


class GroundedPhrases:
    def __init__(self, directory: Path, eye: nn.Module, mouth: Mouth, width: int, looks: int, device: torch.device):
        self.path = directory / "phrasing.pt"
        self.device = device
        self.vision_shape = (looks, width)
        # Keep the learned acoustic coordinate system stable as the live mouth continues practicing.
        self.eye = deepcopy(eye).eval().requires_grad_(False)
        self.mouth = deepcopy(mouth).eval().requires_grad_(False)
        self.model = PhraseSequence(width, looks).to(device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=4e-4, fused=device.type == "cuda")
        self.codebook: Tensor | None = None
        self.cache: dict[Encounter, tuple[Tensor, Tensor]] = {}
        self.steps = 0
        self.metrics = {}
        self.rng = np.random.default_rng(314)
        if self.path.is_file():
            saved = torch.load(self.path, map_location=device, weights_only=True)
            self.eye.load_state_dict(saved["eye"])
            self.mouth.load_state_dict(saved["mouth"])
            self.model.load_state_dict(saved["model"])
            self.optimizer.load_state_dict(saved["optimizer"])
            self.codebook = saved["codebook"]
            self.steps = saved["steps"]
            self.metrics = saved["metrics"]
            if "actual_prefix" not in self.metrics:
                self.metrics.pop("uses_order", None)

    @torch.no_grad()
    def acoustic_frames(self, sound: np.ndarray) -> Tensor:
        track = torch.as_tensor(sound, device=self.device, dtype=torch.float32)
        return self.mouth.encode(normalize_length(track)[None])[0]

    @torch.no_grad()
    def make_units(self, training: list[Encounter]) -> None:
        frames = torch.cat([self.acoustic_frames(event.full_sound) for event in training])
        if len(frames) < 4 * UNITS:
            return
        seed = torch.as_tensor(self.rng.choice(len(frames), size=UNITS, replace=False), device=self.device)
        prototypes = frames[seed]
        for _ in range(24):
            group = torch.cdist(frames, prototypes).argmin(-1)
            count = group.bincount(minlength=UNITS).unsqueeze(-1)
            sums = torch.zeros_like(prototypes).index_add_(0, group, frames)
            prototypes = torch.where(count > 0, sums / count.clamp_min(1), prototypes)
        self.codebook = prototypes

    @torch.no_grad()
    def visual_context(self, view: np.ndarray) -> Tensor:
        return self.eye(torch.as_tensor(view, device=self.device).float() / 255)

    @torch.no_grad()
    def examples(self, heard: list[Encounter], first_turns: set[Encounter] | None = None) -> list[PhraseTurn]:
        retained = set(heard)
        self.cache = {key: pair for key, pair in self.cache.items() if key in retained}
        examples = []
        previous = None
        prior_units = torch.empty(0, dtype=torch.long, device=self.device)
        for episode in heard:
            cached = self.cache.get(episode)
            if cached is None:
                frame = self.acoustic_frames(episode.full_sound)
                units = torch.cdist(frame, self.codebook).argmin(-1)
                cached = self.visual_context(episode.view), units
                self.cache[episode] = cached
            sight, units = cached
            prior = (prior_units[-PAST_STEPS:] if (first_turns is None or episode not in first_turns)
                     and earlier_turn(episode, previous) else prior_units[:0])
            examples.append(PhraseTurn(sight, prior, units))
            previous, prior_units = episode, units
        return examples

    def batch(self, examples: list[PhraseTurn]) -> tuple[Tensor, ...]:
        sight = torch.stack([example.view for example in examples])
        history = torch.stack([F.pad(example.previous, (PAST_STEPS - len(example.previous), 0), value=PADDING)
                               for example in examples])
        sequence = pad_sequence([F.pad(F.pad(example.units, (1, 0), value=BEGIN), (0, 1), value=END)
                                 for example in examples], batch_first=True, padding_value=PADDING)
        return sight, history, sequence[:, :-1], sequence[:, 1:]

    @torch.no_grad()
    def evaluate(self, held: list[PhraseTurn]) -> None:
        seen, earlier, prefix, targets = self.batch(held)
        rotated = torch.arange(len(held), device=self.device).roll(len(held) // 2)
        active = targets.ne(PADDING)
        begins = active & (torch.arange(targets.size(1), device=self.device) < 8)
        comparable_prefixes = prefix.lt(UNITS) & prefix[rotated].lt(UNITS) & targets.lt(UNITS)
        results = {}
        for name, sight, context in (("actual", seen, earlier), ("shuffled", seen[rotated], earlier[rotated]),
                                    ("shuffled_view", seen[rotated], earlier),
                                    ("quiet", torch.zeros_like(seen), torch.full_like(earlier, PADDING))):
            logits = self.model(sight, context, prefix)
            errors = F.cross_entropy(logits.transpose(1, 2), targets, ignore_index=PADDING, reduction="none")
            results[name] = float(errors[active].mean())
            results[f"{name}_start"] = float(errors[begins].mean())
            if name == "quiet":
                results["actual_prefix"] = float(errors[comparable_prefixes].mean())
        unrelated = self.model(torch.zeros_like(seen), torch.full_like(earlier, PADDING), prefix[rotated])
        unrelated_error = F.cross_entropy(unrelated.transpose(1, 2), targets, ignore_index=PADDING, reduction="none")
        results["unrelated_prefix"] = float(unrelated_error[comparable_prefixes].mean())
        self.metrics = {"held": len(held), "units": int(torch.unique(targets[active & targets.ne(END)]).numel()),
                        **results, "uses_order": results["actual_prefix"] < 0.9 * results["unrelated_prefix"],
                        "helps": results["actual_start"] < 0.97 * min(results["shuffled_start"],
                            results["quiet_start"], results["shuffled_view_start"])}

    def fit(self, encounters: list[Encounter], steps: int = 4, *,
            rehearsal: list[list[Encounter]] | None = None) -> None:
        heard = [episode for episode in encounters if episode.full_sound is not None and episode.onset > 0]
        if len(heard) < HELD_TURNS + 32:
            return
        earlier = training_before_holdout(heard, HELD_TURNS)
        if len(earlier) < 16:
            return
        cutoff = heard[-HELD_TURNS].onset - HOLDOUT_GAP
        old_sections = [[episode for episode in section if episode.full_sound is not None
                        and episode.onset > 0 and episode.finished < cutoff] for section in rehearsal or ()]
        archived = [episode for section in old_sections for episode in section]
        if self.codebook is None:
            self.make_units(archived + earlier)
            if self.codebook is None:
                return
        first_turns = {section[0] for section in old_sections if section} | {heard[0]}
        all_turns = self.examples(archived + heard, first_turns)
        past_turns, complete = all_turns[:len(archived)], all_turns[len(archived):]
        eligible = set(earlier)
        training = [turn for episode, turn in zip(heard, complete, strict=True) if episode in eligible]
        held = complete[-HELD_TURNS:]
        archived_count = min(4, len(past_turns))
        for _ in range(steps):
            examples = [training[index] for index in self.rng.choice(len(training), 16 - archived_count, replace=False)]
            examples.extend(past_turns[index] for index in self.rng.choice(len(past_turns), archived_count, replace=False))
            view, past, prefix, desired = self.batch(examples)
            without_context = torch.rand(len(view), device=self.device) < 0.2
            view = view.masked_fill(without_context[:, None, None], 0)
            past = past.masked_fill(without_context[:, None], PADDING)
            prediction = self.model(view, past, prefix)
            loss = F.cross_entropy(prediction.transpose(1, 2), desired, ignore_index=PADDING)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1)
            self.optimizer.step()
            self.steps += 1
        self.evaluate(held)

    @torch.inference_mode()
    def speak(self, view: np.ndarray, tick: int, last: Encounter | None) -> Tensor | None:
        if not self.metrics.get("helps") or last is None or last.full_sound is None or not 0 <= tick - last.finished <= 240:
            return None
        earlier = self.acoustic_frames(last.full_sound)
        units = torch.cdist(earlier, self.codebook).argmin(-1)[-PAST_STEPS:]
        context = F.pad(units, (PAST_STEPS - len(units), 0), value=PADDING)[None]
        return self.generate(self.visual_context(view)[None], context)

    @torch.inference_mode()
    def explore(self) -> Tensor | None:
        if not self.metrics.get("uses_order"):
            return None
        scene = torch.zeros((1, *self.vision_shape), device=self.device)
        context = torch.full((1, PAST_STEPS), PADDING, device=self.device, dtype=torch.long)
        return self.generate(scene, context)

    def generate(self, scene: Tensor, context: Tensor) -> Tensor | None:
        prefix = torch.full((1, 1), BEGIN, dtype=torch.long, device=self.device)
        for _ in range(VOICE_STEPS):
            logits = self.model(scene, context, prefix)[0, -1]
            scores, options = logits.topk(12)
            unit = int(options[torch.multinomial((scores * 1.4).softmax(-1), 1)])
            if unit == END:
                break
            prefix = F.pad(prefix, (0, 1), value=unit)
        if prefix.size(1) - 1 < MIN_MOTOR_STEPS // STRIDE:
            return None
        return self.mouth.drive(self.codebook[prefix[:, 1:]])[0]

    def persist(self) -> None:
        if self.codebook is None:
            return
        stage = self.path.with_suffix(".tmp")
        torch.save({"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                    "eye": self.eye.state_dict(), "mouth": self.mouth.state_dict(), "codebook": self.codebook,
                    "steps": self.steps, "metrics": self.metrics}, stage)
        stage.replace(self.path)
