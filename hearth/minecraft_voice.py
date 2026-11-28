"""Learn and exercise a vocal motor from pressure waves heard in Hearth."""

from __future__ import annotations

import argparse
from base64 import b64encode
from collections.abc import Callable
from dataclasses import dataclass
import hashlib
from pathlib import Path
from time import time_ns
import wave

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .english.voice import BANDS, FFT, HOP, RATE, pcm, sound


MOTOR_STEPS = 96
MIN_MOTOR_STEPS = 24
PHRASE_STEPS = 480
STRIDE = 4
HISTORY = PHRASE_STEPS // STRIDE
TRAIN_CLIPS = 256
EAR_BLOCK = RATE // 100
EAR_PAUSE = 40
EAR_LIMIT = 400
LISTENING_PAUSE = 90
LISTENING_LIMIT = 650


def listening_pressure(span: np.ndarray, effort_blocks: np.ndarray) -> np.ndarray:
    """Attenuate centered sound during own vocal effort and keep the rest of the scene."""
    if not effort_blocks.any():
        return span
    retained = span.copy().reshape(-1, EAR_BLOCK, 2)
    overlap = retained[effort_blocks]
    retained[effort_blocks] = overlap - overlap.mean(axis=-1, keepdims=True)
    return retained.reshape(-1, 2)


class AudibleEvents:
    """Retain stretches of the actual stereo input using only its energy and Ember's own effort."""

    def __init__(self, directory: Path, *, suffix: str = "", pause: int = EAR_PAUSE, limit: int = EAR_LIMIT,
                 minimum_rms: float = 0.004):
        self.directory = directory
        self.suffix = suffix
        self.pause = pause
        self.limit = limit
        self.minimum_power = minimum_rms ** 2
        directory.mkdir(parents=True, exist_ok=True)
        self.blocks: list[np.ndarray] = []
        self.path: Path | None = None
        self.quiet = self.active = self.serial = 0
        self.after_effort = False
        self.arrivals: list[Path] = []
        self.arrival_ticks: dict[Path, int] = {}
        self.completed: list[Path] = []
        self.completed_onsets: dict[Path, int] = {}
        self.completed_ends: dict[Path, int] = {}
        self.onset_tick: int | None = None
        self.active_end: int | None = None
        self.after_vocal_effort: list[Path] = []
        self.other: Path | None = None
        self.mixed = len(list(directory.glob("*.wav")))

    def hear(self, span: np.ndarray, tick: int, recent_effort: bool | np.ndarray,
             clock: np.ndarray | None = None) -> None:
        self.arrivals.clear()
        self.arrival_ticks.clear()
        self.completed.clear()
        self.completed_onsets.clear()
        self.completed_ends.clear()
        self.after_vocal_effort.clear()
        blocks = span.reshape(-1, EAR_BLOCK, 2)
        efforts = np.broadcast_to(recent_effort, len(blocks))
        times = clock.reshape(-1, EAR_BLOCK) if clock is not None else None
        if self.path is None and not span.any():
            return
        for index, block in enumerate(blocks):
            active = np.square(block).mean() >= self.minimum_power
            if not self.blocks:
                if not active:
                    continue
                self.serial += 1
                self.path = self.directory / f"{tick:012d}-{self.serial:06d}{self.suffix}.wav"
                self.after_effort = bool(efforts[index])
                self.onset_tick = None
                self.active_end = None
                if times is not None:
                    block_clock = times[index]
                    if block_clock[0] >= 0 and np.all(np.diff(block_clock) == 1):
                        self.onset_tick = int(block_clock[0]) // (RATE // 20)
                if not self.after_effort:
                    self.arrivals.append(self.path)
                    if self.onset_tick is not None:
                        self.arrival_ticks[self.path] = self.onset_tick
            if active and times is not None and times[index, -1] >= 0:
                self.active_end = int(times[index, -1]) // (RATE // 20)
            self.blocks.append(block)
            self.quiet = 0 if active else self.quiet + 1
            self.active += int(active)
            if self.quiet >= self.pause or len(self.blocks) >= self.limit:
                self._finish()

    def _finish(self) -> None:
        path = self.path
        assert path is not None
        if self.active >= 8:
            waveforms = np.concatenate(self.blocks)
            samples = (waveforms.clip(-1, 32767 / 32768) * 32768).round().astype("<i2")
            stage = path.with_suffix(".tmp")
            with wave.open(str(stage), "wb") as recording:
                recording.setparams((2, 2, RATE, 0, "NONE", "not compressed"))
                recording.writeframes(samples.tobytes())
            stage.replace(path)
            self.mixed += 1
            if self.onset_tick is not None:
                self.completed_onsets[path] = self.onset_tick
            if self.active_end is not None:
                self.completed_ends[path] = self.active_end
            if self.after_effort:
                self.after_vocal_effort.append(path)
            else:
                self.completed.append(path)
                self.other = path
        elif not self.after_effort:
            # Resolve short events so an archived onset cannot outlive its sound.
            self.completed.append(path)
        self.blocks.clear()
        self.path = None
        self.quiet = self.active = 0


def heard_bands(path: Path) -> Tensor:
    """Convert audible energy to motor-sized bands without language labels."""
    with wave.open(str(path), "rb") as recording:
        channels = recording.getnchannels()
        if (channels not in (1, 2) or recording.getsampwidth() != 2 or recording.getframerate() != RATE):
            raise ValueError("Expected Hearth's 16 kHz, 16-bit PCM")
        raw = recording.readframes(recording.getnframes())
    air = np.frombuffer(raw, dtype="<i2").astype(np.float32).reshape(-1, channels)
    energy = np.square(air).mean(axis=0)
    voice = air[:, int(energy.argmax())]
    active = np.flatnonzero(np.abs(voice) > max(60, np.abs(voice).max() * 0.022))
    if len(active) < 250:
        raise ValueError("The recording has too little audible energy")
    audible = voice[max(0, active[0] - 400):active[-1] + 401]
    normalized = audible * min(1 / 6200, 0.65 / np.abs(audible).max())
    samples = torch.from_numpy(normalized)
    spectrum = torch.stft(samples, FFT, HOP, window=torch.hann_window(FFT), return_complex=True)
    return torch.log1p(4 * spectrum.abs())


def normalize_length(track: Tensor, maximum: int = PHRASE_STEPS) -> Tensor:
    length = min(track.size(-1), maximum)
    aligned = length + (-length) % STRIDE
    return F.pad(track[:, :length], (0, max(MIN_MOTOR_STEPS, aligned) - length))


def contour_match(reference: Tensor, heard: Tensor) -> float:
    """Compare changing bands, allowing different amplitude and small differences in duration."""
    def shape(track):
        pooled = F.adaptive_avg_pool2d(track[None, None], (64, 32))[0, 0]
        return F.normalize((pooled - pooled.mean(dim=-1, keepdim=True)).flatten(), dim=0)

    durations = (reference.size(-1), heard.size(-1))
    return float(shape(reference).dot(shape(heard))) * min(durations) / max(durations)


class Mouth(nn.Module):
    """A learned acoustic bottleneck and a causal predictor for new vocal movement."""

    def __init__(self, width: int = 96, motor: int = 36):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(BANDS, width, 5, padding=2), nn.GELU(),
            nn.Conv1d(width, width, 6, stride=2, padding=2), nn.GELU(),
            nn.Conv1d(width, width, 6, stride=2, padding=2), nn.GELU(),
            nn.Conv1d(width, motor, 1), nn.Tanh(),
        )
        self.decoder = nn.Sequential(
            nn.Conv1d(motor, width, 5, padding=2), nn.GELU(),
            nn.Conv1d(width, width * 2, 5, padding=2), nn.GELU(),
            nn.Conv1d(width * 2, BANDS, 3, padding=1), nn.Softplus(),
        )
        self.history = nn.Linear(motor, width)
        self.order = nn.Parameter(torch.randn(HISTORY, width) * 0.035)
        layers = nn.TransformerEncoderLayer(width, 4, 3 * width, dropout=0,
                                            batch_first=True, norm_first=True, activation="gelu")
        self.sequence = nn.TransformerEncoder(layers, 3, norm=nn.LayerNorm(width), enable_nested_tensor=False)
        self.next = nn.Linear(width, motor)
        self.start = nn.Parameter(torch.zeros(1, 1, motor))
        with torch.no_grad():
            self.decoder[-2].bias.fill_(-2.3)

    def encode(self, track: Tensor) -> Tensor:
        return self.encoder(track).transpose(1, 2)

    def drive(self, movement: Tensor) -> Tensor:
        cabled = movement.transpose(1, 2).repeat_interleave(STRIDE, dim=-1)
        return self.decoder(cabled)

    def predict(self, history: Tensor) -> Tensor:
        history = history[:, -HISTORY:]
        length = history.size(1)
        mask = torch.ones((length, length), dtype=torch.bool, device=history.device).triu(1)
        entries = self.history(history) + self.order[:length]
        return self.next(self.sequence(entries, mask=mask, is_causal=True)).tanh()

    @torch.inference_mode()
    def imitate(self, track: Tensor) -> Tensor:
        return self.drive(self.encode(track))

    @torch.inference_mode()
    def continue_sound(self, track: Tensor | None, steps: int = MOTOR_STEPS) -> Tensor:
        context = self.start if track is None else self.encode(track)
        sounds = []
        for _ in range(steps // STRIDE):
            movement = self.predict(context)[:, -1:]
            movement = (movement + torch.randn_like(movement) * 0.12).clamp(-1, 1)
            sounds.append(movement)
            context = torch.cat((context, movement), dim=1)
        return self.drive(torch.cat(sounds, dim=1))


def distortion(prediction: Tensor, target: Tensor) -> Tensor:
    """Weight audible bands and changes without defining phones or words."""
    mismatch = (prediction - target).square()
    dynamics = (prediction.diff(dim=-1) - target.diff(dim=-1)).abs().mean()
    return (mismatch * (1 + target)).mean() + 0.10 * dynamics


def archive_clip(source: Path, archive: Path) -> Path:
    archive.mkdir(parents=True, exist_ok=True)
    raw = source.read_bytes()
    digest = hashlib.blake2b(raw, digest_size=16).hexdigest()
    recorded = archive / f"{digest}.wav"
    if not recorded.exists():
        stage = recorded.with_suffix(".tmp")
        stage.write_bytes(raw)
        stage.replace(recorded)
    return recorded


def collect(hearing: Path, archive: Path) -> list[tuple[Path, Tensor]]:
    for source in sorted(hearing.glob("[0-9]*.wav"))[-TRAIN_CLIPS:]:
        if source.with_suffix(".self").exists():
            continue
        archive_clip(source, archive)
    samples = []
    for item in sorted(archive.glob("*.wav"), key=lambda path: (path.stat().st_mtime_ns, path.name))[-TRAIN_CLIPS:]:
        try:
            samples.append((item, heard_bands(item)))
        except (ValueError, wave.Error):
            continue
    return samples


def draw(samples: list[Tensor], rng: np.random.Generator, count: int, device: torch.device, frames: int) -> Tensor:
    tracks = []
    for index in rng.integers(0, len(samples), size=count):
        track = samples[index]
        offset = int(rng.integers(0, max(1, track.size(-1) - frames + 1)))
        window = track[:, offset:offset + frames]
        tracks.append(F.pad(window, (0, frames - window.size(-1))))
    return torch.stack(tracks).to(device)


def fit(model: Mouth, optimizer: torch.optim.Optimizer, tracks: list[Tensor],
        rng: np.random.Generator, steps: int) -> None:
    device = model.start.device
    longer = [track for track in tracks if track.size(-1) > MOTOR_STEPS]
    longest = min(PHRASE_STEPS, max((track.size(-1) for track in longer), default=MOTOR_STEPS))
    phrase = longest + (-longest) % STRIDE
    for _ in range(steps):
        frames = phrase if rng.random() >= 0.5 else MOTOR_STEPS
        sources = longer if frames > MOTOR_STEPS else tracks
        target = draw(sources, rng, max(6, 24 * MOTOR_STEPS // frames), device, frames)
        broken = target * (torch.rand((len(target), 1, frames), device=device) > 0.12)
        encoded = model.encode(broken)
        reconstructed = model.drive(encoded)
        with torch.no_grad():
            actual = model.encode(target)
        prefix = torch.cat((model.start.expand(len(target), -1, -1), actual[:, :-1]), dim=1)
        predicted = model.predict(prefix)
        forecast = F.smooth_l1_loss(predicted, actual, beta=0.2)
        loss = distortion(reconstructed, target) + 0.45 * forecast + 0.02 * encoded.square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()


def pressure(commands: Tensor) -> bytes:
    return pcm(sound(commands.cpu().T, commands.size(-1) - 1))


def voice_effort(commands: Tensor, sequence: int) -> dict:
    assert commands.ndim == 2 and commands.size(0) == BANDS and MIN_MOTOR_STEPS <= commands.size(1) <= PHRASE_STEPS
    quantized = (commands.detach().cpu().T.clamp(0, 7) * (255 / 7)).round().to(torch.uint8)
    return {"sequence": sequence, "bands": b64encode(quantized.numpy().tobytes()).decode("ascii")}


def render_effort(bands: bytes) -> bytes:
    frames = len(bands) // BANDS
    if len(bands) % BANDS or not MIN_MOTOR_STEPS <= frames <= PHRASE_STEPS:
        raise ValueError("Unexpected length for a vocal effort")
    levels = torch.from_numpy(np.frombuffer(bands, dtype=np.uint8).copy()).float().reshape(frames, BANDS) * (7 / 255)
    return pressure(levels.T)


def restore(path: Path, device: torch.device) -> tuple[Mouth, dict]:
    state = torch.load(path, map_location=device, weights_only=True)
    if state["format"] != "hearth-minecraft-mouth-v1":
        raise ValueError("Expected a Hearth mouth checkpoint")
    mouth = Mouth().to(device)
    old_order = state["mouth"]["order"]
    if old_order.size(0) < mouth.order.size(0):
        extended = mouth.order.detach().clone()
        extended[:old_order.size(0)].copy_(old_order)
        state["mouth"]["order"] = extended
    mouth.load_state_dict(state["mouth"])
    return mouth, state


def save(model: Mouth, optimizer: torch.optim.Optimizer, out: Path, steps: int, trained: list[str]) -> None:
    destination = out / "mouth.pt"
    stage = destination.with_suffix(".tmp")
    torch.save({"format": "hearth-minecraft-mouth-v1", "mouth": model.state_dict(),
                "optimizer": optimizer.state_dict(), "steps": steps, "trained": trained}, stage)
    stage.replace(destination)


@dataclass
class VocalTrial:
    tick: int
    drive: Tensor
    heard_before: Tensor | None
    imitation: bool = False
    judged: bool = False
    match_margin: float = 0.0


class VocalPractice:
    """Link the shared event state to exploratory vocal action and its consequences."""

    def __init__(self, directory: Path, device: torch.device, size: int):
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.archive = directory / "encounters"
        self.archive.mkdir(exist_ok=True)
        mouth_path = directory / "mouth.pt"
        self.mouth, saved = restore(mouth_path, device) if mouth_path.is_file() else (Mouth().to(device), {})
        self.optimizer = torch.optim.AdamW(self.mouth.parameters(), lr=0.0003, fused=device.type == "cuda")
        if saved:
            self.optimizer.load_state_dict(saved["optimizer"])
            positions = self.optimizer.state.get(self.mouth.order, {})
            for key in ("exp_avg", "exp_avg_sq"):
                if key in positions:
                    missing = self.mouth.order.size(0) - positions[key].size(0)
                    if missing > 0:
                        positions[key] = F.pad(positions[key], (0, 0, 0, missing))
        self.optimizer.param_groups[0]["lr"] = 0.0003
        self.gate = nn.Linear(size, 1).to(device)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -1.8)
        self.social = torch.optim.AdamW(self.gate.parameters(), lr=0.0003)
        self.echo = nn.Linear(size, 1).to(device)
        nn.init.zeros_(self.echo.weight)
        nn.init.zeros_(self.echo.bias)
        self.echo_optimizer = torch.optim.AdamW(self.echo.parameters(), lr=0.0003)
        self.rng = np.random.default_rng(558)
        self.attempts = self.opportunities = 0
        self.recalls = 0
        self.imitations = 0
        self.babbles = 0
        self.sequenced_vocals = 0
        self.last_sequenced_effort = None
        self.trial: VocalTrial | None = None
        self.ear_feedback = {"imitations": 0, "babbles": 0}
        self.steps = saved.get("steps", 0)
        self.trained = set(saved.get("trained", []))
        self.experiences = []
        for item in sorted(self.archive.glob("*.wav"), key=lambda path: path.stat().st_mtime_ns)[-TRAIN_CLIPS:]:
            if item.stem in self.trained:
                self.experiences.append(heard_bands(item))
        self.condition = None
        self.pending = None
        self.last_heard = -1000
        self.recent_clip = None
        self.busy_until = -1
        self.own_sound_until = -1
        self.expected = 0.0
        self.checkpoint = directory / "practice.pt"
        if self.checkpoint.is_file():
            state = torch.load(self.checkpoint, map_location=device, weights_only=True)
            self.gate.load_state_dict(state["gate"])
            self.social.load_state_dict(state["optimizer"])
            if "echo" in state:
                self.echo.load_state_dict(state["echo"])
                self.echo_optimizer.load_state_dict(state["echo_optimizer"])
            self.attempts, self.opportunities, self.expected = state["attempts"], state["opportunities"], state["expected"]
            self.recalls = state.get("recalls", 0)
            self.imitations = state.get("imitations", 0)
            self.babbles = state.get("babbles", 0)
            self.sequenced_vocals = state.get("sequenced_vocals", 0)
            self.last_sequenced_effort = state.get("last_sequenced_effort")
            self.ear_feedback = state.get("ear_feedback", self.ear_feedback)

    def echo_chance(self, event: Tensor) -> Tensor:
        # Keep both choices available while their actual acoustic consequences are being learned.
        return 0.15 + 0.7 * self.echo(event).sigmoid()

    def hear_attempt(self, clips: list[Path], onsets: dict[Path, int] | None = None) -> None:
        trial = self.trial
        if trial is None or trial.judged or trial.heard_before is None:
            return
        for clip in clips:
            onset = (onsets or {}).get(clip, int(clip.name.split("-", 1)[0]))
            if not 0 <= onset - trial.tick <= 30:
                continue
            try:
                felt = heard_bands(clip)[:, :PHRASE_STEPS]
            except (OSError, ValueError, wave.Error):
                continue
            expected = contour_match(trial.drive, felt)
            if expected < 0.25 or expected <= contour_match(trial.drive.flip(-1), felt) + 0.05:
                continue
            match = contour_match(trial.heard_before, felt)
            foil = contour_match(trial.heard_before.flip(-1), felt)
            trial.match_margin = match - foil
            trial.judged = True
            route = "imitations" if trial.imitation else "babbles"
            self.ear_feedback[route] += 1
            self.ear_feedback["latest"] = {"tick": onset, "imitation": trial.imitation, "heard_match": match,
                                           "reversed_match": foil, "effort_match": expected}
            break

    def listen(self, other: Path | None) -> None:
        if other is None or other == self.recent_clip:
            return
        self.recent_clip = other
        try:
            heard = heard_bands(other)
            recorded = archive_clip(other, self.archive)
        except (OSError, ValueError, wave.Error):
            self.condition = None
            return
        self.condition = normalize_length(heard)[None].to(self.mouth.start.device)
        if recorded.stem not in self.trained:
            self.trained.add(recorded.stem)
            self.experiences.append(heard)
            self.experiences = self.experiences[-TRAIN_CLIPS:]
            fit(self.mouth, self.optimizer, self.experiences, self.rng, 8)
            self.steps += 8

    def decide(self, tick: int, event: Tensor, other: Path | None, hunger: float, comfort: float,
               recall: Callable[[], Tensor | None] | None = None, *, listening: bool = False,
               explore: Callable[[], Tensor | None] | None = None) -> dict | None:
        fresh = other is not None and other != self.recent_clip
        if fresh:
            self.last_heard = tick
        self.listen(other)
        if not self.steps:
            return None
        if self.pending is not None:
            began, context, acted, copied, before, opening, warmth, peak, invitation = self.pending
            peak = max(peak, comfort - warmth)
            new_turn = other is not None and other != before
            if tick < self.busy_until or (tick - began < 110 and (peak < 0.15 or tick - began < 18) and not new_turn):
                self.pending = (began, context, acted, copied, before, opening, warmth, peak, invitation)
                return None
            if 18 <= tick - began < 160:
                response = 0.06 * float(new_turn) + 0.7 * peak + max(0, opening - hunger)
                reward = response - 0.009 * acted
                chance = self.gate(context).view(()) + invitation
                action = chance.new_tensor(acted)
                loss = F.binary_cross_entropy_with_logits(chance, action) * (reward - self.expected)
                self.social.zero_grad(set_to_none=True)
                loss.backward()
                self.social.step()
                if copied is not None:
                    chance = self.echo_chance(context).view(())
                    quality = self.trial.match_margin if self.trial is not None and self.trial.tick == began else 0.0
                    advantage = reward - self.expected + 0.35 * quality
                    loss = F.binary_cross_entropy(chance, chance.new_tensor(copied)) * advantage
                    self.echo_optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    self.echo_optimizer.step()
                self.expected += 0.08 * (reward - self.expected)
                self.opportunities += 1
                if self.experiences:
                    fit(self.mouth, self.optimizer, self.experiences, self.rng, 2)
                    self.steps += 2
            self.pending = None
        if listening:
            return None
        context = event.detach().clone()
        available = self.condition is not None and tick - self.last_heard <= 100
        invitation = 2.1 if available else 0.0
        with torch.inference_mode():
            voiced = float(torch.bernoulli((self.gate(context) + invitation).sigmoid()).item())
            copied = float(torch.bernoulli(self.echo_chance(context)).item()) if voiced and (available or recall is not None) else None
        self.pending = tick, context, voiced, copied, other, hunger, comfort, 0.0, invitation
        if not voiced:
            return None
        sequenced = False
        if copied and available:
            commands = self.mouth.imitate(self.condition)[0]
            self.imitations += 1
        else:
            commands = recall() if copied and recall is not None else None
            if commands is None:
                commands = explore() if explore is not None else None
                if commands is None:
                    commands = self.mouth.continue_sound(None)[0]
                else:
                    self.sequenced_vocals += 1
                    sequenced = True
                self.babbles += 1
            else:
                self.recalls += 1
        reference = self.condition[0].detach().cpu() if available else None
        self.trial = VocalTrial(tick, commands.detach().cpu(), reference, bool(copied and available))
        sounding_ticks = (4 * commands.size(-1) + 24) // 25
        self.busy_until = tick + max(30, sounding_ticks + 10)
        self.own_sound_until = self.busy_until + 6
        self.attempts += 1
        sequence = time_ns()
        if sequenced:
            self.last_sequenced_effort = {"tick": tick, "sequence": sequence}
        return {**voice_effort(commands, sequence), "until": tick + 22}

    def persist(self) -> None:
        save(self.mouth, self.optimizer, self.directory, self.steps, sorted(self.trained))
        stage = self.checkpoint.with_suffix(".tmp")
        torch.save({"gate": self.gate.state_dict(), "optimizer": self.social.state_dict(),
                    "attempts": self.attempts, "opportunities": self.opportunities, "expected": self.expected,
                    "echo": self.echo.state_dict(), "echo_optimizer": self.echo_optimizer.state_dict(),
                    "recalls": self.recalls, "imitations": self.imitations, "babbles": self.babbles,
                    "sequenced_vocals": self.sequenced_vocals, "last_sequenced_effort": self.last_sequenced_effort,
                    "ear_feedback": self.ear_feedback}, stage)
        stage.replace(self.checkpoint)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hearing", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=550)
    parser.add_argument("--holdout", type=int, default=2)
    args = parser.parse_args()
    if args.steps <= 0 or args.holdout < 1:
        parser.error("Both steps and holdout count must be positive")
    torch.set_num_threads(2)
    torch.manual_seed(818)
    samples = collect(args.hearing, args.out / "encounters")
    if len(samples) < args.holdout + 2:
        parser.error("More distinct audible encounters are needed")
    train, test = samples[:-args.holdout], samples[-args.holdout:]
    device = torch.device(args.device)
    mouth = Mouth().to(device)
    optimizer = torch.optim.AdamW(mouth.parameters(), lr=0.0012, fused=device.type == "cuda")
    targets = [(path, normalize_length(track)[None].to(device)) for path, track in test]
    with torch.inference_mode():
        before = [float(distortion(mouth.imitate(target), target)) for _, target in targets]
    rng = np.random.default_rng(818)
    fit(mouth, optimizer, [track for _, track in train], rng, args.steps)
    save(mouth, optimizer, args.out, args.steps, [path.stem for path, _ in train])
    with torch.inference_mode():
        for index, ((source, target), baseline) in enumerate(zip(targets, before, strict=True), 1):
            produced = mouth.imitate(target)
            (args.out / f"held-out-{index}-imitation.wav").write_bytes(pressure(produced[0]))
            (args.out / f"held-out-{index}-source.wav").write_bytes(source.read_bytes())
            print(f"Held-out recording {index}: pressure-band error {baseline:.4f} to "
                  f"{float(distortion(produced, target)):.4f}", flush=True)
    print(f"{len(train)} heard recordings trained, {len(test)} recordings held out, {args.steps} updates", flush=True)


if __name__ == "__main__":
    main()
