"""A fresh multimodal Ember model for the Minecraft body."""

from __future__ import annotations

from math import log

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .english.model import BEGIN, END, PAD


MOTOR_SIZES = (3, 3, 3, 3, 2, 2, 2, 2, 3, 2, 3)
# Pocket slot, release, and sustained reach all use the same hand.
HAND_EFFORTS = ((0, 0, 0), (1, 0, 0), (2, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 2))
CONTEXT = 24
SHORT_PRINT_BYTES = 96
PRINT_BYTES = 256
MODALITIES = ("light", "body", "air", "ink")
HORIZONS = ((1, 2, 3), (5, 6, 7, 8))
BODY_CHANNELS = 12
SIDE_CONTACT, SUPPORTED, HUNGER, COMFORT, FATIGUE = 4, 5, 6, 7, 8
HAND_OCCUPIED, HAND_ACTIVE = 10, 11
POCKET_CYCLE = 8
VISION_SIZE = (160, 90)
CUE_SAMPLES = 3
CUE_AFTER = (4, 5, 6)
# The ears release a time-ordered mix after the spatial mixer and client poll have caught up.
HEARING_DELAY = 24


def native_resolution(photos: np.ndarray) -> np.ndarray:
    """Read older half-resolution memories at the current input shape."""
    if photos.shape[-2:] == (45, 80):
        return photos.repeat(2, axis=-2).repeat(2, axis=-1)
    return photos


def motor_bits(drive: Tensor) -> Tensor:
    return torch.cat([F.one_hot(choice, size) for choice, size in
                      zip(drive.unbind(dim=-1), MOTOR_SIZES, strict=True)], dim=-1)


def attention(width: int, depth: int) -> nn.TransformerEncoder:
    layers = nn.TransformerEncoderLayer(width, attention_heads(width), width * 3, dropout=0,
                                        batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layers, depth, norm=nn.LayerNorm(width), enable_nested_tensor=False)


def attention_heads(width: int) -> int:
    return max(4, width // 64) if width % 64 == 0 else 4


class Senses(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.light = nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=3, padding=2), nn.GELU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 3)), nn.Flatten(), nn.Linear(384, width), nn.LayerNorm(width),
        )
        self.body = nn.Sequential(nn.Linear(BODY_CHANNELS, 48), nn.GELU(), nn.Linear(48, width), nn.LayerNorm(width))
        self.air = nn.Sequential(
            nn.Conv2d(2, 24, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 3)), nn.Flatten(), nn.Linear(288, width), nn.LayerNorm(width),
        )
        self.bytes = nn.Embedding(PAD + 1, width, padding_idx=PAD)
        self.ink = nn.Sequential(nn.Conv1d(width, width, 5, padding=2), nn.GELU(), nn.Conv1d(width, width, 5, padding=2))
        self.ink_out = nn.Linear(4 * width, width)

    def read_print(self, symbols: Tensor) -> Tensor:
        encoded = self.ink_out.bias.expand(symbols.size(0), -1)
        visible = symbols[:, 0].ne(PAD)
        extended = symbols[:, SHORT_PRINT_BYTES + 2:].ne(PAD).any(-1)
        # Preserve the original pooling positions for earlier observations of short print.
        for mask, capacity in ((visible & ~extended, SHORT_PRINT_BYTES), (extended, PRINT_BYTES)):
            rows = mask.nonzero().flatten()
            if rows.numel():
                text = symbols.index_select(0, rows)[:, :capacity + 2]
                features = self.ink(self.bytes(text).transpose(1, 2)).masked_fill(text[:, None].eq(PAD), 0)
                pooled = F.adaptive_avg_pool1d(features, 4).flatten(1)
                encoded = encoded.index_copy(0, rows, self.ink_out(pooled))
        return encoded

    def forward(self, light: Tensor, body: Tensor, air: Tensor, ink: Tensor) -> Tensor:
        batches, moments = body.shape[:2]
        visual = self.light(light.flatten(0, 1).float() / 255)
        bodily = self.body(body.flatten(0, 1))
        acoustic = self.air(air.flatten(0, 1).float() / 255)
        written = self.read_print(ink.flatten(0, 1))
        return torch.stack((visual, bodily, acoustic, written), dim=1).unflatten(0, (batches, moments))


class Ember(nn.Module):
    """Learn event structure and control from the same stream of encounters."""

    def __init__(self, width: int = 128, depth: int = 3, context: int = CONTEXT) -> None:
        super().__init__()
        self.width = width
        self.depth = depth
        self.context = context
        self.senses = Senses(width)
        self.sense_kind = nn.Parameter(torch.randn(len(MODALITIES) + 2, width) * 0.04)
        self.no_ink = nn.Parameter(torch.zeros(width))
        self.efference = nn.Linear(sum(MOTOR_SIZES), width)
        self.fuse = attention(width, 1)
        self.time = nn.Parameter(torch.randn(context, width) * 0.04)
        self.timeline = attention(width, depth)
        self.motor = nn.Linear(width, sum(MOTOR_SIZES))
        self.value = nn.Linear(width, 1)
        nn.init.normal_(self.motor.weight, std=0.01)
        nn.init.zeros_(self.motor.bias)
        with torch.no_grad():
            for part in self.motor.bias.split(MOTOR_SIZES):
                part[0] = log(2 if len(part) == 3 else 4)
        self.expected = nn.Sequential(nn.Linear(width + sum(MOTOR_SIZES), width * 2), nn.GELU(),
                                      nn.Linear(width * 2, len(HORIZONS) * len(MODALITIES) * width))
        self.ink_position = nn.Parameter(torch.randn(PRINT_BYTES + 1, width) * 0.04)
        self.inscribe = attention(width, 2)
        self.expression = nn.Linear(width, END + 1)

    def events(self, sensed: Tensor, previous: Tensor, conceal_ink: Tensor | None = None) -> Tensor:
        if conceal_ink is not None:
            ink = torch.where(conceal_ink[..., None], self.no_ink, sensed[:, :, 3])
            sensed = torch.cat((sensed[:, :, :3], ink.unsqueeze(2)), dim=2)
        motor = self.efference(motor_bits(previous).float()).unsqueeze(2)
        summary = sensed.new_zeros(*sensed.shape[:2], 1, self.width)
        tokens = torch.cat((summary, sensed, motor), dim=2) + self.sense_kind
        return self.fuse(tokens.flatten(0, 1))[:, 0].unflatten(0, sensed.shape[:2])

    def remember(self, events: Tensor) -> Tensor:
        length = events.size(1)
        causal = torch.ones((length, length), dtype=torch.bool, device=events.device).triu(1)
        return self.timeline(events + self.time[-length:], mask=causal, is_causal=True)

    def policy(self, memory: Tensor, prior: Tensor, body: Tensor) -> tuple[Tensor, ...]:
        """Let the last leg effort carry forward while the body is moving freely."""
        parts = self.motor(memory).split(MOTOR_SIZES, dim=-1)
        neutral = (1.3, 1.5, 0.5, 0.5, 1.6, 1.6, 0.9, 1.4, 4.0, 5.0, 2.8)
        in_motion = body[..., (0, 2)].square().sum(-1).ge(0.02 ** 2)
        moving_freely = in_motion & body[..., SIDE_CONTACT].lt(0.5) & body[..., SUPPORTED].lt(0.5)
        scores = [part + part.new_tensor([rest] + [0] * (size - 1))
                  for part, rest, size in zip(parts, neutral, MOTOR_SIZES, strict=True)]
        for axis in (2, 3):
            previous = prior[..., axis]
            continuation = moving_freely & previous.ne(0)
            scores[axis] = scores[axis] + 2.2 * continuation.unsqueeze(-1) * F.one_hot(previous, MOTOR_SIZES[axis])
        return tuple(scores)

    def forecast(self, memory: Tensor, issued: Tensor) -> Tensor:
        condition = torch.cat((memory, motor_bits(issued).float()), dim=-1)
        return self.expected(condition).unflatten(-1, (len(HORIZONS), len(MODALITIES), self.width))

    def write_logits(self, memory: Tensor, prefix: Tensor) -> Tensor:
        prior = self.senses.bytes(prefix) + self.ink_position[:prefix.size(1)]
        tokens = torch.cat((memory.unsqueeze(1), prior), dim=1)
        causal = torch.ones((tokens.size(1), tokens.size(1)), dtype=torch.bool, device=tokens.device).triu(1)
        return self.expression(self.inscribe(tokens, mask=causal, is_causal=True)[:, 1:])

    @torch.inference_mode()
    def write(self, memory: Tensor, limit: int = PRINT_BYTES) -> bytes:
        prefix = torch.full((1, 1), BEGIN, dtype=torch.long, device=memory.device)
        output = bytearray()
        for _ in range(min(limit, PRINT_BYTES)):
            symbol = int(self.write_logits(memory, prefix)[0, -1].argmax())
            if symbol == END:
                break
            output.append(symbol)
            prefix = F.pad(prefix, (0, 1), value=symbol)
        return bytes(output)


class AcousticOutcome(nn.Module):
    """Predict a change in sight from past experience and a stretch of current sound."""

    def __init__(self, width: int):
        super().__init__()
        self.heard = nn.Sequential(nn.LayerNorm(CUE_SAMPLES * width), nn.Linear(CUE_SAMPLES * width, width),
                                   nn.GELU())
        self.change = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, width), nn.GELU(),
                                    nn.Linear(width, width))

    @staticmethod
    def examples(memory: Tensor, air: Tensor, sight: Tensor, audible: Tensor, ticks: Tensor, *,
                 delay_ticks: int = 0) -> tuple[Tensor, ...] | None:
        """Pair sound with the camera clock. Past context and visual targets bracket the physical cue."""
        length = memory.size(1)
        if length <= CUE_AFTER[-1] + 1:
            return None
        onsets = torch.arange(1, length - CUE_AFTER[-1], CUE_SAMPLES, device=memory.device)
        window = onsets[:, None] + torch.arange(CUE_SAMPLES, device=memory.device)
        views = torch.cat(((onsets - 1)[:, None], onsets[:, None] + onsets.new_tensor(CUE_AFTER)), dim=1)
        audible_windows = audible[:, window].sum(-1) >= 2
        if delay_ticks:
            wanted_ticks = ticks[:, views] - delay_ticks
            views = torch.searchsorted(ticks.contiguous(), wanted_ticks.flatten(1).contiguous(), right=True)
            views = (views.reshape_as(wanted_ticks) - 1).clamp_min(0)
            observed_ticks = ticks.gather(1, views.flatten(1)).reshape_as(wanted_ticks)
            lag = wanted_ticks - observed_ticks
            audible_windows &= ((0 <= lag) & (lag <= 8)).all(-1)
            # A camera gap may leave the first proposed target inside the sound itself.
            audible_windows &= observed_ticks[..., 1] > ticks[:, window[:, -1]] - delay_ticks
        else:
            views = views.expand(ticks.size(0), -1, -1)
        times = ticks[:, onsets][audible_windows]
        if times.numel() < 2:
            return None
        # Pair each context with a different stretch of real sound, separated in world time.
        ordered = times.argsort()
        swapped = ordered.roll(len(ordered) // 2)
        separated = (times[ordered] - times[swapped]).abs() >= 64
        if not separated.any():
            return None
        matched, mismatched = ordered[separated], swapped[separated]
        rows = audible_windows.nonzero()[:, 0][matched, None]
        frame_indexes = views[audible_windows][matched]
        past = memory[rows[:, 0], frame_indexes[:, 0]]
        visual = sight[rows, frame_indexes]
        sounds = air[:, window][audible_windows].flatten(1)
        return past, sounds[matched], sounds[mismatched], visual[:, 1:].mean(1) - visual[:, 0]

    def forward(self, past: Tensor, actual: Tensor, foil: Tensor, wanted: Tensor) -> Tensor:
        sounds = self.heard(torch.stack((actual, foil), dim=1))
        candidates = torch.cat((sounds, torch.zeros_like(sounds[:, :1])), dim=1)
        context = past[:, None].expand_as(candidates)
        prediction = self.change(torch.cat((context, candidates), dim=-1))
        return (prediction - wanted[:, None]).square().mean(-1)

    def errors(self, memory: Tensor, air: Tensor, sight: Tensor, audible: Tensor, ticks: Tensor, *,
               delay_ticks: int = 0) -> Tensor | None:
        examples = self.examples(memory, air, sight, audible, ticks, delay_ticks=delay_ticks)
        return self(*examples) if examples is not None else None

    @staticmethod
    def loss(errors: Tensor) -> Tensor:
        matched, swapped, silent = errors.unbind(-1)
        return matched.mean() + 0.35 * silent.mean() + 0.2 * F.relu(0.01 + matched - swapped).mean()


class ActionConsequences(nn.Module):
    """Predict next-observation changes from a view, sensations, and a candidate effort."""

    def __init__(self, width: int, hidden: int = 192):
        super().__init__()
        self.situation = nn.Linear(width + BODY_CHANNELS, hidden)
        self.effort = nn.Linear(sum(MOTOR_SIZES), hidden, bias=False)
        self.change = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU())
        self.body_change = nn.Linear(hidden, BODY_CHANNELS)
        self.proprioception = nn.Sequential(nn.Linear(BODY_CHANNELS + sum(MOTOR_SIZES), hidden), nn.GELU(),
                                          nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, BODY_CHANNELS))
        self.view_change = nn.Linear(hidden, width)
        self.preference = nn.Linear(width, BODY_CHANNELS)
        nn.init.zeros_(self.preference.weight)
        nn.init.zeros_(self.preference.bias)
        self.register_buffer("axes", torch.tensor([axis for axis, size in enumerate(MOTOR_SIZES) for _ in range(size)]),
                             persistent=False)
        self.register_buffer("options", torch.tensor([choice for size in MOTOR_SIZES for choice in range(size)]),
                             persistent=False)

    def forward(self, view: Tensor, body: Tensor, drive: Tensor) -> tuple[Tensor, Tensor]:
        state = self.situation(torch.cat((view, body), dim=-1))
        issued = motor_bits(drive).float()
        effect = self.change(state + self.effort(issued))
        return body + self.predict_body(body, issued, effect), self.view_change(effect)

    def predict_body(self, body: Tensor, drive: Tensor, expected: Tensor) -> Tensor:
        sensation = torch.cat((body[..., :3] * 8, body[..., 3:], drive), dim=-1)
        return self.proprioception(sensation) + 0.25 * self.body_change(expected)

    def policy_offsets(self, memory: Tensor, view: Tensor, body: Tensor, previous: Tensor) -> tuple[Tensor, ...]:
        # Compare one muscle group at a time, with other commands held at their last settings.
        with torch.no_grad():
            choices = previous.unsqueeze(-2).expand(*previous.shape[:-1], self.axes.numel(), previous.shape[-1]).clone()
            choices[..., torch.arange(self.axes.numel(), device=choices.device), self.axes] = self.options
            state = self.situation(torch.cat((view, body), dim=-1)).unsqueeze(-2)
            issued = motor_bits(choices).float()
            candidate_body = body.unsqueeze(-2).expand(*choices.shape[:-1], BODY_CHANNELS)
            prediction = self.predict_body(candidate_body, issued, self.change(state + self.effort(issued)))
        weight = self.preference(memory).tanh()
        unsupported = body[..., SUPPORTED].lt(0.5).unsqueeze(-1)
        return (unsupported * (prediction * weight.unsqueeze(-2)).sum(-1)).split(MOTOR_SIZES, dim=-1)


def policy_statistics(logits: tuple[Tensor, ...], drive: Tensor) -> tuple[Tensor, Tensor]:
    choices = drive.split(1, dim=-1)
    log_probs = [head.log_softmax(-1) for head in logits]
    chosen = [head.gather(-1, choice).squeeze(-1) for head, choice in zip(log_probs, choices, strict=True)]
    entropy = [-(head.exp() * head).sum(-1) for head in log_probs]
    return torch.stack(chosen).sum(0), torch.stack(entropy).sum(0)


def hand_policy(logits: tuple[Tensor, ...], body: Tensor, hand_efforts: Tensor) -> tuple[tuple[Tensor, ...], Tensor]:
    """Use the learned scores to choose one physically compatible hand effort."""
    hand = sum(scores.index_select(-1, hand_efforts[:, axis]) for axis, scores in enumerate(logits[-3:]))
    using = body[..., HAND_ACTIVE].ge(0.5).unsqueeze(-1)
    resting = hand_efforts.eq(0).all(-1)
    can_interrupt = hand_efforts[:, -1].eq(2)
    allowed = ~using | resting | can_interrupt
    hand = hand + 2.2 * (using & resting)
    return (*logits[:-3], hand.masked_fill(~allowed, torch.finfo(hand.dtype).min)), allowed


def policy_choices(drive: Tensor, hand_efforts: Tensor, allowed: Tensor) -> tuple[Tensor, Tensor]:
    """Map recorded efforts to policy choices, identifying older incompatible commands."""
    match = drive[..., None, -3:].eq(hand_efforts).all(-1) & allowed
    selected = match.long().argmax(-1, keepdim=True)
    return torch.cat((drive[..., :-3], selected), dim=-1), match.any(-1)
