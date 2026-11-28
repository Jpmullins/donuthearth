"""Act and learn online from the local Minecraft body's sensory exchange."""

from __future__ import annotations

import argparse
from base64 import b64decode
from collections import deque
from copy import deepcopy
from dataclasses import dataclass
import fcntl
from io import BytesIO
import json
from pathlib import Path
from time import monotonic, sleep
import wave

import numpy as np
from PIL import Image
import torch
from torch import Tensor
from torch.nn import functional as F

from .english.model import BEGIN, END, PAD
from .minecraft_grounding import GraspView, VocalGrounding, scene_at
from .minecraft_mind import (BODY_CHANNELS, COMFORT, CONTEXT, CUE_SAMPLES, FATIGUE, HAND_EFFORTS, HAND_OCCUPIED,
                             HEARING_DELAY, HORIZONS, HUNGER, MODALITIES, MOTOR_SIZES, POCKET_CYCLE, PRINT_BYTES,
                             SIDE_CONTACT, SUPPORTED, VISION_SIZE,
                             AcousticOutcome, ActionConsequences, Ember, attention_heads, hand_policy, native_resolution,
                             policy_choices, policy_statistics)
from .minecraft_voice import EAR_BLOCK, LISTENING_LIMIT, LISTENING_PAUSE, AudibleEvents, VocalPractice, listening_pressure


HISTORY = 8192
CHUNK = 128
BODY_RATE = 16_000
SAMPLES_PER_TICK = BODY_RATE // 20
VISION_MEMORY_TICKS = HEARING_DELAY + (LISTENING_LIMIT + LISTENING_PAUSE) * EAR_BLOCK // SAMPLES_PER_TICK + 20
EAR_WINDOW = np.hanning(256).astype(np.float32)


def publish(path: Path, content: dict) -> None:
    stage = path.with_suffix(".tmp")
    stage.write_text(json.dumps(content))
    stage.replace(path)


def effort(drive: np.ndarray, sequence: int) -> dict:
    yaw, pitch, stride, side, jump, crouch, reach, touch, cycle, release, sustained_reach = map(int, drive)
    return {"sequence": sequence, "yaw": (0, -6, 6)[yaw], "pitch": (0, -5, 5)[pitch],
            "forward": stride == 1, "backward": stride == 2, "left": side == 1, "right": side == 2,
            "jump": bool(jump), "crouch": bool(crouch), "reach": bool(reach), "touch": bool(touch),
            "cycle": (0, -1, 1)[cycle], "release": bool(release), "sustainedReach": sustained_reach, "ticks": 5}


class Ears:
    """Play the physical stereo field in world-time order through a short buffer."""

    def __init__(self, home: Path, initial: int):
        self.archive = home / "hearing"
        self.heard = initial
        self.pending: list[tuple[int, np.ndarray]] = []
        self.clips = 0
        self.own_clips = 0
        self.late = 0
        self.expired = 0
        self.span = np.empty((0, 2), dtype=np.float32)
        self.span_clock = np.empty(0, dtype=np.int64)

    def receive(self, sequence: int, previous_tick: int, tick: int) -> np.ndarray:
        end = (tick - HEARING_DELAY) * SAMPLES_PER_TICK
        samples = SAMPLES_PER_TICK * min(24, max(1, tick - previous_tick))
        start = end - samples
        for index in range(max(self.heard + 1, sequence - 39, 0), sequence + 1):
            source = self.archive / f"{index:09d}.wav"
            try:
                with wave.open(str(source), "rb") as clip:
                    if (clip.getnchannels(), clip.getsampwidth(), clip.getframerate()) != (2, 2, BODY_RATE):
                        continue
                    sound = np.frombuffer(clip.readframes(clip.getnframes()), dtype="<i2").reshape(-1, 2)
            except FileNotFoundError:
                continue
            try:
                onset = int(source.with_suffix(".tick").read_text()) * SAMPLES_PER_TICK
            except (OSError, ValueError):
                onset = start
            self.late += onset < start
            self.expired += onset + len(sound) <= start
            self.pending.append((onset, sound))
            if source.with_suffix(".self").exists():
                self.own_clips += 1
            else:
                self.clips += 1
        self.heard = max(self.heard, sequence)
        span = np.zeros((samples, 2), dtype=np.float32)
        for onset, sound in self.pending:
            first = max(start, onset)
            last = min(end, onset + len(sound))
            if first < last:
                span[first - start:last - start] += sound[first - onset:last - onset] / 32768
        self.pending = [(onset, sound) for onset, sound in self.pending if onset + len(sound) > end]
        self.span_clock = np.arange(start, end, dtype=np.int64)
        self.span = span.clip(-1, 32767 / 32768)
        if not self.span.any():
            return np.zeros((2, 24, 32), dtype=np.uint8)
        offsets = np.linspace(0, samples - len(EAR_WINDOW), 24, dtype=np.int64)
        windows = self.span[offsets[:, None] + np.arange(len(EAR_WINDOW))] * EAR_WINDOW[None, :, None]
        power = np.abs(np.fft.rfft(windows, axis=1))[:, :128].reshape(24, 32, 4, 2).mean(axis=2)
        return (255 * np.log1p(power.clip(0, 18)) / np.log(19)).astype(np.uint8).transpose(2, 0, 1)


def observe(packet: dict, ears: Ears, previous_tick: int) -> tuple[dict[str, np.ndarray], bytes]:
    with Image.open(BytesIO(b64decode(packet["light"]))) as frame:
        light = np.asarray(frame.convert("RGB").resize(VISION_SIZE, Image.Resampling.BOX)).transpose(2, 0, 1)
    body = np.asarray(packet["body"], dtype=np.float32)
    if len(body) < BODY_CHANNELS:
        body = np.pad(body, (0, BODY_CHANNELS - len(body)))
    ink = b64decode(packet.get("text", ""))[:PRINT_BYTES]
    symbols = np.full(PRINT_BYTES + 2, PAD, dtype=np.int16)
    if ink:
        symbols[:len(ink) + 2] = [BEGIN, *ink, END]
    return {"light": light, "body": body,
            "air": ears.receive(int(packet.get("heard_sequence", -1)), previous_tick, packet["world_tick"]),
            "ink": symbols}, ink


@dataclass
class Moment:
    senses: dict[str, np.ndarray]
    previous: np.ndarray
    drive: np.ndarray
    logp: float
    segment: int
    tick: int
    printed: bool
    reward: float = 0
    consequence: bool = False


class GraspCamera:
    """Keep the first settled view from a sustained new grip."""

    def __init__(self):
        self.grasped: int | None = None

    def observe(self, before: Moment, tick: int, senses: dict[str, np.ndarray]) -> GraspView | None:
        occupied = senses["body"][HAND_OCCUPIED] >= 0.5
        if not before.consequence or not 0 < tick - before.tick <= 10 or before.drive[POCKET_CYCLE] or not occupied:
            self.grasped = None
        elif before.senses["body"][HAND_OCCUPIED] < 0.5:
            self.grasped = tick
        elif self.grasped is not None and tick - self.grasped >= 4:
            view = GraspView(self.grasped, tick, senses["light"])
            self.grasped = None
            return view
        return None


def remembered_grasps(moments):
    camera = GraspCamera()
    entries = list(moments)
    for before, after in zip(entries, entries[1:]):
        if before.segment != after.segment:
            camera.grasped = None
        elif (view := camera.observe(before, after.tick, after.senses)) is not None:
            yield view


def experiences(directory: Path, through: int | None = None):
    records = sorted(path for path in directory.glob("experience-*.npz")
                     if through is None or int(path.stem.rsplit("-", 1)[-1]) <= through)
    for record in records[-HISTORY // CHUNK:]:
        with np.load(record, allow_pickle=False) as data:
            columns = {key: data[key] for key in data.files}
        columns["light"] = native_resolution(columns["light"])
        missing_print = PRINT_BYTES + 2 - columns["ink"].shape[-1]
        if missing_print > 0:
            columns["ink"] = np.pad(columns["ink"], ((0, 0), (0, missing_print)), constant_values=PAD)
        consequence = columns.get("consequence", np.zeros(len(columns["tick"]), dtype=bool))
        missing = len(MOTOR_SIZES) - columns["drive"].shape[-1]
        if missing > 0:
            for key in ("drive", "previous"):
                columns[key] = np.pad(columns[key], ((0, 0), (0, missing)))
            # The old policy did not sample the added muscle decisions, so its joint log probability differs.
            consequence = np.zeros_like(consequence)
        body = columns["body"]
        if body.shape[-1] < BODY_CHANNELS:
            columns["body"] = np.pad(body, ((0, 0), (0, BODY_CHANNELS - body.shape[-1])))
            # The missing sensations were never recorded, so skip these clips for control credit.
            consequence = np.zeros_like(consequence)
        for index, tick in enumerate(columns["tick"]):
            data_at = {key: columns[key][index] for key in MODALITIES}
            yield Moment(data_at, columns["previous"][index], columns["drive"][index],
                         float(columns["logp"][index]), int(columns["segment"][index]), int(tick),
                         bool(columns["printed"][index]), float(columns["reward"][index]), bool(consequence[index]))


def tensors(batch: list[list[Moment]], device: torch.device) -> dict[str, Tensor]:
    def put(items, dtype=None) -> Tensor:
        return torch.as_tensor(np.asarray(items), dtype=dtype, device=device)

    values = {name: put([[moment.senses[name] for moment in window] for window in batch],
                        torch.long if name == "ink" else None) for name in MODALITIES}
    for name, dtype in (("previous", torch.long), ("drive", torch.long), ("logp", torch.float32),
                        ("printed", torch.bool), ("reward", torch.float32), ("consequence", torch.bool),
                        ("tick", torch.long)):
        values[name] = put([[getattr(moment, name) for moment in window] for window in batch], dtype)
    return values


EXPANDED_PARAMETERS = {"senses.body.0.weight": 1, "efference.weight": 1, "motor.weight": 0,
                       "motor.bias": 0, "expected.0.weight": 1, "ink_position": 0}


def append_channels(tensor: Tensor, full_shape: torch.Size, axis: int) -> Tensor:
    missing = full_shape[axis] - tensor.size(axis)
    if missing <= 0:
        return tensor
    shape = list(tensor.shape)
    shape[axis] = missing
    return torch.cat((tensor, tensor.new_zeros(shape)), dim=axis)


def expand_action_tensor(name: str, tensor: Tensor, target: Tensor, old_body: int) -> Tensor:
    if name == "proprioception.0.weight" and tensor.shape != target.shape:
        # The input contains body, then motor bits. Keep their original slices in order.
        body = append_channels(tensor[:, :old_body], target[:, :BODY_CHANNELS].shape, 1)
        motors = append_channels(tensor[:, old_body:], target[:, BODY_CHANNELS:].shape, 1)
        return torch.cat((body, motors), dim=1)
    for axis, size in enumerate(target.shape):
        if tensor.size(axis) != size:
            tensor = append_channels(tensor, target.shape, axis)
    return tensor


def action_examples(batch: dict[str, Tensor], view: Tensor) -> tuple[Tensor, ...]:
    """Pair an acknowledged effort with the next sensations at the usual motor cadence."""
    elapsed = batch["tick"].diff(dim=1)
    valid = batch["consequence"][:, :-1] & elapsed.ge(4) & elapsed.le(6)
    body = batch["body"]
    return (view[:, :-1][valid], body[:, :-1][valid], batch["drive"][:, :-1][valid],
            body[:, 1:][valid], view.diff(dim=1)[valid])


def heard_then_felt_starts(recent: list[Moment], starts: list[int], audibility: np.ndarray, span: int, *,
                           delay_ticks: int = 0) -> list[int]:
    """Keep a heard stretch and its later felt change inside one acknowledged experience."""
    horizon = min(32, span - 1)
    if span - horizon <= CUE_SAMPLES:
        return []
    lead = 4 if span - horizon > 4 + CUE_SAMPLES else 1
    valid_starts = set(starts)
    breaks = np.r_[0, np.cumsum([
        not first.consequence or first.segment != second.segment or not 0 < second.tick - first.tick < 24
        for first, second in zip(recent, recent[1:])
    ])]
    selected = set()
    for after, (before, response) in enumerate(zip(recent, recent[1:]), start=1):
        if before.reward < 0.035 or not before.consequence:
            continue
        first = max(lead, after - horizon)
        latest = after - 1
        cue_cutoff = response.tick + delay_ticks - 5
        while (latest + 1 < len(recent) and recent[latest + 1].segment == response.segment
               and recent[latest + 1].tick <= cue_cutoff):
            latest += 1
        for cue in range(latest - CUE_SAMPLES + 1, first - 1, -1):
            last_heard = recent[cue + CUE_SAMPLES - 1]
            gap = response.tick - last_heard.tick + delay_ticks
            if gap > 80:
                break
            start = min(cue, after) - lead
            end = cue + horizon
            if (gap < 5 or start not in valid_starts or end >= start + span
                    or breaks[end] != breaks[start]
                    or audibility[cue + CUE_SAMPLES] - audibility[cue] < 2):
                continue
            selected.add(start)
            break
    return sorted(selected)


def contact_checks(recent: list[Moment]) -> dict[str, int]:
    """Count what followed movement efforts when Ember felt a side contact."""
    contacts = repeats = moved_clear = 0
    for previous, current, following in zip(recent, recent[1:], recent[2:]):
        if (not previous.consequence or not current.consequence
                or not (previous.segment == current.segment == following.segment)
                or not (4 <= current.tick - previous.tick <= 6 and 4 <= following.tick - current.tick <= 6)):
            continue
        body, next_body = current.senses["body"], following.senses["body"]
        before = previous.drive[2:4]
        if not before.any() or body[SIDE_CONTACT] < 0.5 or body[SUPPORTED] > 0.5 or next_body[SUPPORTED] > 0.5:
            continue
        contacts += 1
        repeats += int(np.array_equal(before, current.drive[2:4]))
        moved_clear += int(next_body[SIDE_CONTACT] < 0.5 and np.linalg.norm(next_body[[0, 2]]) >= 0.02)
    return {"contacts": contacts, "repeats": repeats, "moved_clear": moved_clear}


class Learner:
    def __init__(self, directory: Path, device: torch.device, seed: int, config: dict | None = None):
        torch.manual_seed(seed)
        self.device = device
        self.hand_efforts = torch.tensor(HAND_EFFORTS, dtype=torch.long, device=device)
        self.rng = np.random.default_rng(seed)
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.checkpoint = directory / "ember.pt"
        saved = torch.load(self.checkpoint, map_location=device, weights_only=True) if self.checkpoint.exists() else None
        default = {"width": 128, "depth": 3, "context": CONTEXT}
        architecture = saved.get("architecture", default) if saved else {**default, **(config or {})}
        if saved and config and any(architecture[key] != value for key, value in config.items()):
            raise ValueError("A different architecture needs a separate run directory")
        self.mind = Ember(**architecture).to(device)
        self.target = deepcopy(self.mind.senses).eval().requires_grad_(False)
        self.optimizer = torch.optim.AdamW(self.mind.parameters(), lr=0.0003, fused=device.type == "cuda")
        self.acoustic = AcousticOutcome(self.mind.width).to(device)
        self.acoustic_optimizer = torch.optim.AdamW(self.acoustic.parameters(), lr=0.0003, fused=device.type == "cuda")
        self.actions = ActionConsequences(self.mind.width).to(device)
        self.action_optimizer = torch.optim.AdamW(self.actions.parameters(), lr=0.001, fused=device.type == "cuda")
        self.action_updates = 0
        self.action_checks = {}
        self.actions_in_policy = False
        self.sound_checks = {"checks": 0, "pairs": 0}
        self.history = deque(maxlen=HISTORY)
        self.unwritten = []
        self.trace = deque(maxlen=self.mind.context)
        self.recent = deque(maxlen=self.mind.context)
        self.segment = 0
        self.frames = self.updates = self.pages = self.heard = self.moving = 0
        self.heard_self = 0
        self.replayed = 0
        voice_path = directory / "voice-mixed"
        self.audible = AudibleEvents(voice_path / "perceived")
        self.listening = AudibleEvents(voice_path / "listening", suffix="-listening",
                                       pause=LISTENING_PAUSE, limit=LISTENING_LIMIT)
        self.voice = VocalPractice(voice_path, device, self.mind.width)
        self.metrics = {}
        if saved:
            if saved["format"] != "ember-minecraft-v1":
                raise ValueError("Expected a Minecraft Ember checkpoint")
            parameters = dict(self.mind.named_parameters())
            weights = saved["weights"]
            for name, axis in EXPANDED_PARAMETERS.items():
                weights[name] = append_channels(weights[name], parameters[name].shape, axis)
            target_weights = saved["target"]
            target_weights["body.0.weight"] = append_channels(target_weights["body.0.weight"], self.target.body[0].weight.shape, 1)
            self.mind.load_state_dict(weights)
            self.target.load_state_dict(target_weights)
            self.optimizer.load_state_dict(saved["optimizer"])
            for name, axis in EXPANDED_PARAMETERS.items():
                parameter = parameters[name]
                moments = self.optimizer.state.get(parameter, {})
                for field in ("exp_avg", "exp_avg_sq"):
                    if field in moments:
                        moments[field] = append_channels(moments[field], parameter.shape, axis)
            self.frames = saved["frames"]
            self.updates = saved["updates"]
            self.pages = saved["pages"]
            self.heard = saved["heard"]
            self.heard_self = saved.get("heard_self", 0)
            self.replayed = saved.get("replayed", 0)
            self.moving = saved.get("moving", 0)
            self.segment = saved["segment"] + 1
            self.metrics = saved["metrics"]
            self.history.extend(experiences(directory, self.frames))
            if "acoustic_outcome" in saved:
                self.acoustic.load_state_dict(saved["acoustic_outcome"]["weights"])
                self.acoustic_optimizer.load_state_dict(saved["acoustic_outcome"]["optimizer"])
                self.sound_checks = saved["sound_checks"]
            if saved.get("action_outcome", {}).get("version") == 2:
                action_state = saved["action_outcome"]
                old_body = action_state["weights"]["body_change.bias"].numel()
                parameters = dict(self.actions.named_parameters())
                self.actions.load_state_dict({name: expand_action_tensor(name, value, parameters[name], old_body)
                                              for name, value in action_state["weights"].items()})
                self.action_optimizer.load_state_dict(action_state["optimizer"])
                for name, parameter in parameters.items():
                    moments = self.action_optimizer.state.get(parameter, {})
                    for field in ("exp_avg", "exp_avg_sq"):
                        if field in moments:
                            moments[field] = expand_action_tensor(name, moments[field], parameter, old_body)
                self.action_updates = action_state["updates"]
                self.action_checks = action_state["checks"]
                self.actions_in_policy = saved.get("actions_in_policy", False)
        self.checked_through = self.frames
        self.hearing_timing = {}
        self.grounding = VocalGrounding(voice_path, self.target.light, self.voice.mouth, self.mind.width, device,
                                       remembered_vision=((moment.tick, moment.senses["light"]) for moment in self.history),
                                       remembered_grasps=remembered_grasps(self.history))

    def separate(self) -> None:
        self.trace.clear()
        self.recent.clear()
        self.segment += 1

    def motor_logits(self, memory: Tensor, previous: Tensor, sight: Tensor, body: Tensor) -> tuple[Tensor, ...]:
        logits = self.mind.policy(memory, previous, body)
        if not self.actions_in_policy:
            return logits
        offsets = self.actions.policy_offsets(memory, sight, body, previous)
        return tuple(base + bias for base, bias in zip(logits, offsets, strict=True))

    @torch.inference_mode()
    def choose(self, moment: Moment) -> tuple[np.ndarray, float, Tensor]:
        batch = tensors([[moment]], self.device)
        seen = self.mind.senses(*(batch[key] for key in MODALITIES))
        self.trace.append(self.mind.events(seen, batch["previous"]))
        self.recent.append(moment)
        memory = self.mind.remember(torch.cat(tuple(self.trace), dim=1))[:, -1]
        sight = self.target.light(batch["light"][:, -1].float() / 255) if self.actions_in_policy else seen[:, -1, 0]
        body = batch["body"][:, -1]
        logits = self.motor_logits(memory, batch["previous"][:, -1], sight, body)
        policy, _ = hand_policy(logits, body, self.hand_efforts)
        selected = torch.cat([torch.multinomial(head.softmax(-1), 1) for head in policy], dim=-1)
        drive = torch.cat((selected[..., :-1], self.hand_efforts[selected[..., -1]]), dim=-1)
        logp, _ = policy_statistics(policy, selected)
        return drive[0].cpu().numpy(), float(logp[0]), memory

    def accept(self, previous: Moment, senses: dict[str, np.ndarray]) -> None:
        before, body = previous.senses["body"], senses["body"]
        relief = max(0.0, float(before[HUNGER] - body[HUNGER]))
        warmth = max(0.0, float(body[COMFORT] - before[COMFORT]))
        effort = max(0.0, float(body[FATIGUE] - before[FATIGUE]))
        previous.reward = 0.6 * relief + 0.35 * warmth - 0.025 * effort
        previous.consequence = True
        self.history.append(previous)
        self.unwritten.append(previous)
        self.frames += 1
        self.pages += int(previous.printed)
        self.moving += int(np.linalg.norm(body[[0, 2]]) > 0.02)
        if self.frames % 64 == 0:
            self.train(new_encounters=True)
        if len(self.unwritten) >= CHUNK:
            self.save()

    @torch.no_grad()
    def check_acoustic_outcomes(self, notes: list[Moment]) -> None:
        if not notes:
            return
        edge = [moment for moment in notes if moment.segment == notes[-1].segment]
        batch = tensors([edge], self.device)
        data = tuple(batch[key] for key in MODALITIES)
        seen = self.mind.senses(*data)
        memory = self.mind.remember(self.mind.events(seen, batch["previous"], batch["printed"]))
        sight = self.target.light(batch["light"][0].float() / 255).unsqueeze(0)
        audible = batch["air"].flatten(2).any(-1)
        for delay, key in ((0, "latest"), (HEARING_DELAY, "latest_at_sound_time")):
            errors = self.acoustic.errors(memory, seen[:, :, 2], sight, audible, batch["tick"], delay_ticks=delay)
            if errors is None:
                continue
            heard, swapped, silent = errors.mean(0).tolist()
            self.sound_checks[key] = {"tick": edge[-1].tick, "pairs": len(errors), "heard": heard,
                                      "swapped": swapped, "silent": silent, "camera_delay_ticks": delay}
            if delay == 0:
                self.sound_checks["checks"] += 1
                self.sound_checks["pairs"] += len(errors)

    @staticmethod
    def action_loss(network: ActionConsequences, examples: tuple[Tensor, ...]) -> Tensor:
        view, prior, drive, observed, change = examples
        body, sight_change = network(view, prior, drive)
        motion = F.smooth_l1_loss(8 * body[:, :3], 8 * observed[:, :3], beta=0.1)
        other = F.smooth_l1_loss(body[:, 3:], observed[:, 3:], beta=0.1)
        return motion + other + 0.5 * F.smooth_l1_loss(sight_change, change, beta=0.2)

    @torch.no_grad()
    def check_action_outcomes(self, examples: tuple[Tensor, ...], tick: int) -> None:
        scene, body, drive, actual, change = examples
        alternative = drive.roll(len(drive) // 2, dims=0)
        meaningful = drive.ne(alternative).any(-1)
        if int(meaningful.sum()) < 24:
            return
        scene, body, drive, actual, change, alternative = (
            value[meaningful] for value in (*examples, alternative))
        predicted_body, predicted_sight = self.actions(scene, body, drive)
        shuffled_body, shuffled_sight = self.actions(scene, body, alternative)
        motion = lambda value: float(F.mse_loss(value[:, :3], actual[:, :3]))
        issued, swapped, still = [motion(value) for value in (predicted_body, shuffled_body, body)]
        self.action_checks = {"tick": tick, "pairs": len(actual), "issued": issued, "swapped": swapped,
                              "previous": still, "sight_issued": float(F.mse_loss(predicted_sight, change)),
                              "sight_swapped": float(F.mse_loss(shuffled_sight, change))}
        carried = body[:, SUPPORTED].gt(0.5)
        for state, mask in (("independent", ~carried), ("carried", carried)):
            if not mask.any():
                continue
            errors = {key: float(F.mse_loss(value[mask, :3], actual[mask, :3])) for key, value in
                      (("issued", predicted_body), ("swapped", shuffled_body), ("previous", body))}
            self.action_checks[state] = {"pairs": int(mask.sum()), **errors}
            if state == "independent" and len(actual[mask]) >= 24:
                self.actions_in_policy = errors["issued"] < 0.9 * min(errors["swapped"], errors["previous"])

    def rehearse_action_outcomes(self) -> bool:
        """Fit the added predictor on this body's own earlier experience, holding back the newest trials."""
        if self.action_updates or len(self.history) < 512:
            return False
        entries = list(self.history)[-3072:]
        combined = tensors([entries], self.device)
        same_life = torch.tensor([a.segment == b.segment for a, b in zip(entries, entries[1:])], device=self.device)
        combined["consequence"][:, :-1] &= same_life
        with torch.no_grad():
            sight = torch.cat([self.target.light(part.float() / 255)
                               for part in combined["light"][0].split(128)]).unsqueeze(0)
        cut = len(entries) - 160
        training = action_examples({key: value[:, :cut] for key, value in combined.items()}, sight[:, :cut])
        held = action_examples({key: value[:, cut:] for key, value in combined.items()}, sight[:, cut:])
        if len(training[0]) < 256:
            return False
        conditions = (training[1][:, 3:6].round().long() * torch.tensor([1, 2, 4], device=self.device)).sum(-1)
        frequencies = conditions.bincount()
        weights = 1 / frequencies[conditions].float()
        probabilities = (0.5 / len(conditions) + 0.5 * weights / weights.sum()).cpu().numpy().astype(np.float64)
        probabilities /= probabilities.sum()
        for _ in range(192):
            rows = torch.as_tensor(self.rng.choice(len(training[0]), 64, replace=False, p=probabilities), device=self.device)
            loss = self.action_loss(self.actions, tuple(values[rows] for values in training))
            self.action_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.action_optimizer.step()
            self.action_updates += 1
        self.check_action_outcomes(held, entries[-1].tick)
        return True

    def train(self, new_encounters: bool = False) -> None:
        entries = list(self.history)
        span = self.mind.context
        if new_encounters and self.frames > self.checked_through:
            fresh = min(64, span, self.frames - self.checked_through)
            self.check_acoustic_outcomes(entries[-fresh:])
            edge = [moment for moment in entries[-fresh:] if moment.segment == entries[-1].segment]
            if len(edge) >= 25:
                recent = tensors([edge], self.device)
                with torch.no_grad():
                    sight = self.target.light(recent["light"][0].float() / 255).unsqueeze(0)
                self.check_action_outcomes(action_examples(recent, sight), edge[-1].tick)
            self.checked_through = self.frames
        starts = [index for index in range(len(entries) - span + 1)
                  if entries[index].segment == entries[index + span - 1].segment]
        if not starts:
            return
        indexes = self.rng.choice(starts, size=min(12, len(starts)), replace=False).tolist()
        current = [index for index in starts[-384:] if entries[index].consequence]
        if current:
            indexes.extend(self.rng.choice(current, size=min(6, len(current)), replace=False).tolist())
        reading = [index for index in starts if any(moment.printed for moment in entries[index:index + span])]
        if reading:
            indexes.extend(self.rng.choice(reading, size=min(4, len(reading)), replace=False).tolist())
        audible = np.r_[0, np.cumsum([moment.senses["air"].any() for moment in entries])]
        linked = heard_then_felt_starts(entries, starts, audible, span, delay_ticks=HEARING_DELAY)
        available = [index for index in linked if index not in indexes]
        linked_count = min(2, len(available))
        if linked_count:
            indexes.extend(self.rng.choice(available, size=linked_count, replace=False).tolist())
        listening = [index for index in starts if audible[index + span] - audible[index] >= 6 and index not in indexes]
        if listening:
            indexes.extend(self.rng.choice(listening, size=min(4 - linked_count, len(listening)), replace=False).tolist())
        # A strong felt change can be rare. Include the efforts that preceded it in replay.
        relief = np.r_[0, np.cumsum([moment.consequence and moment.reward >= 0.035 for moment in entries])]
        felt = [index for index in starts if relief[index + span - 1] > relief[index + 4] and index not in indexes]
        felt_count = min(4, len(felt))
        if felt_count:
            indexes.extend(self.rng.choice(felt, size=felt_count, replace=False).tolist())
        batch = tensors([entries[index:index + span] for index in indexes], self.device)
        data = tuple(batch[key] for key in MODALITIES)
        seen = self.mind.senses(*data)
        events = self.mind.events(seen, batch["previous"], batch["printed"])
        memory = self.mind.remember(events)
        forecasts = self.mind.forecast(memory, batch["drive"])
        with torch.no_grad():
            encoded = self.target(*data)
        world_loss, margin = self.event_loss(forecasts, encoded, batch)
        actions = action_examples(batch, encoded[:, :, 0])
        action_loss = self.action_loss(self.actions, actions) if len(actions[0]) else memory.sum() * 0
        policy, utility = self.control_loss(memory, batch, encoded[:, :, 0])
        writing = batch["printed"]
        ink_loss = memory.sum() * 0
        if writing.any():
            text = batch["ink"][writing]
            text = text[:, :int(text.ne(PAD).sum(-1).max())]
            letters = self.mind.write_logits(memory[writing], text[:, :-1])
            wanted = text[:, 1:]
            ink_loss = F.cross_entropy(letters.flatten(0, 1), wanted.flatten(), ignore_index=PAD)
        heard = self.acoustic.errors(memory, seen[:, :, 2], encoded[:, :, 0],
                                     batch["air"].flatten(2).any(-1), batch["tick"])
        sound_loss = AcousticOutcome.loss(heard) if heard is not None else memory.sum() * 0
        loss = world_loss + 0.4 * ink_loss + 0.2 * policy + 0.1 * utility + 0.2 * sound_loss + action_loss
        self.optimizer.zero_grad(set_to_none=True)
        self.acoustic_optimizer.zero_grad(set_to_none=True)
        self.action_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.mind.parameters(), 1.0)
        self.optimizer.step()
        if len(actions[0]):
            torch.nn.utils.clip_grad_norm_(self.actions.parameters(), 1)
            self.action_optimizer.step()
            self.action_updates += 1
        if heard is not None:
            torch.nn.utils.clip_grad_norm_(self.acoustic.parameters(), 1.0)
            self.acoustic_optimizer.step()
        with torch.no_grad():
            for target, source in zip(self.target.parameters(), self.mind.senses.parameters(), strict=True):
                target.lerp_(source, 0.025)
            if self.recent:
                current = tensors([list(self.recent)], self.device)
                encoded = self.mind.senses(*(current[key] for key in MODALITIES))
                self.trace.clear()
                self.trace.extend(self.mind.events(encoded, current["previous"]).split(1, dim=1))
        self.updates += 1
        self.grounding.fit()
        self.metrics = {"event_loss": float(world_loss.detach()), "event_margin": float(margin.detach()),
                        "sound_outcome_loss": float(sound_loss.detach()) if heard is not None else None,
                        "action_outcome_loss": float(action_loss.detach()) if len(actions[0]) else None,
                        "ink_loss": float(ink_loss.detach()) if writing.any() else None,
                        "policy_loss": float(policy.detach()), "value_loss": float(utility.detach()),
                        "felt_replay_windows": felt_count, "heard_then_felt_replay_windows": linked_count,
                        "heard_then_felt_available": len(linked)}

    @staticmethod
    def event_loss(forecasts: Tensor, encoded: Tensor, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        losses, margins = [], []
        air = batch["air"].ne(0).flatten(2).any(-1)
        ink = batch["ink"].ne(PAD).any(-1)
        always = torch.ones_like(air)
        active = torch.stack([always, always, air, ink], dim=-1)
        for head, offsets in enumerate(HORIZONS):
            length = forecasts.size(1) - offsets[-1]
            source = F.normalize(forecasts[:, :length, head], dim=-1)
            target = F.normalize(torch.stack([encoded[:, shift:shift+length] for shift in offsets]).mean(0), dim=-1)
            actual = 1 - (source * target).sum(-1)
            unrelated = 1 - (source * target.roll(1, dims=0 if target.size(0) > 1 else 1)).sum(-1)
            observed = torch.stack([active[:, shift:shift+length] for shift in offsets]).any(0)
            gap = (unrelated - actual)[observed]
            variance = source[..., :2, :].flatten(0, 1).std(0, unbiased=False)
            losses.append(actual[observed].mean() + F.relu(0.15 - gap).mean() + F.relu(0.045 - variance).mean())
            margins.append(gap.mean())
        return torch.stack(losses).mean(), torch.stack(margins).mean()

    def control_loss(self, memory: Tensor, batch: dict[str, Tensor], sight: Tensor) -> tuple[Tensor, Tensor]:
        horizon = min(32, memory.size(1) - 1)
        latest = memory.size(1) - horizon
        values = self.mind.value(memory).squeeze(-1)
        active = batch["consequence"].unfold(1, horizon, 1)[:, :latest].all(-1)
        if not active.any():
            return values.sum() * 0, values.sum() * 0
        returns = values[:, horizon:].detach()
        discounts = 0.985 ** torch.arange(horizon, device=values.device)
        gain = (batch["reward"].unfold(1, horizon, 1)[:, :latest] * discounts).sum(-1)
        gain = gain + (0.985 ** horizon) * returns
        advantage = (gain - values[:, :latest]).detach()
        body = batch["body"][:, :latest]
        logits = self.motor_logits(memory[:, :latest], batch["previous"][:, :latest], sight[:, :latest], body)
        policy, allowed = hand_policy(logits, body, self.hand_efforts)
        choices, compatible = policy_choices(batch["drive"][:, :latest], self.hand_efforts, allowed)
        logp, entropy = policy_statistics(policy, choices)
        ratio = (logp - batch["logp"][:, :latest]).exp()
        objective = torch.minimum(ratio * advantage, ratio.clamp(0.85, 1.15) * advantage)
        chosen = active & compatible
        motor_loss = -objective[chosen].mean() - 0.0025 * entropy[chosen].mean() if chosen.any() else values.sum() * 0
        return motor_loss, F.mse_loss(values[:, :latest][active], gain[active])

    def save(self) -> None:
        if self.unwritten:
            records = self.unwritten
            name = self.directory / f"experience-{self.frames:012d}.npz"
            data = {key: np.stack([moment.senses[key] for moment in records]) for key in MODALITIES}
            data.update({key: np.asarray([getattr(moment, key) for moment in records])
                         for key in ("previous", "drive", "logp", "segment", "tick", "printed", "reward", "consequence")})
            stage = name.with_suffix(".tmp")
            with stage.open("wb") as stream:
                np.savez_compressed(stream, **data)
            stage.replace(name)
            self.unwritten = []
        state = {"frames": self.frames, "updates": self.updates, "pages": self.pages, "heard": self.heard,
                 "moving": self.moving, "heard_self": self.heard_self,
                 "vision_size": VISION_SIZE,
                 "print_bytes": PRINT_BYTES,
                 "motor_sizes": MOTOR_SIZES,
                 "body_channels": BODY_CHANNELS,
                 "parameters": sum(parameter.numel() for model in (self.mind, self.acoustic, self.actions)
                                   for parameter in model.parameters()),
                 "segment": self.segment, "metrics": self.metrics, "replayed": self.replayed,
                 "sound_checks": self.sound_checks,
                 "action_checks": self.action_checks, "actions_in_policy": self.actions_in_policy,
                 "contact_checks": contact_checks(list(self.history)[-512:]),
                 "action_updates": self.action_updates,
                 "architecture": {"width": self.mind.width, "depth": self.mind.depth, "context": self.mind.context},
                 "attention_heads": attention_heads(self.mind.width)}
        state["voice"] = {"updates": self.voice.steps, "attempts": self.voice.attempts,
                          "opportunities": self.voice.opportunities, "recalls": self.voice.recalls,
                          "imitations": self.voice.imitations, "babbles": self.voice.babbles,
                          "sequenced_vocals": self.voice.sequenced_vocals,
                          "last_sequenced_effort": self.voice.last_sequenced_effort,
                          "ear_feedback": self.voice.ear_feedback,
                          "perceived": self.audible.mixed,
                          "listening": self.listening.mixed,
                          "hearing_timing": self.hearing_timing,
                          "grounding": {"pairs": self.grounding.count, "updates": self.grounding.steps,
                                        "rehearsal": sum(len(group) for group in self.grounding.rehearsal),
                                        **self.grounding.metrics,
                                        "timed_views": self.grounding.timed_views,
                                        "listening_views": self.grounding.listening_views,
                                        "printed_listening": self.grounding.printed_listening,
                                        "recovered_listening": self.grounding.recovered_listening,
                                        "grasp_views": self.grounding.grasp_views,
                                        "recovered_grasps": self.grounding.recovered_grasps,
                                        "alignment": {"updates": self.grounding.alignment_steps,
                                                      **self.grounding.matches},
                                        "phrasing": {"updates": self.grounding.phrasing.steps,
                                                     **self.grounding.phrasing.metrics}}}
        self.voice.persist()
        self.grounding.persist()
        stage = self.checkpoint.with_suffix(".tmp")
        torch.save({"format": "ember-minecraft-v1", "weights": self.mind.state_dict(), "target": self.target.state_dict(),
                    "optimizer": self.optimizer.state_dict(), "acoustic_outcome": {
                        "weights": self.acoustic.state_dict(), "optimizer": self.acoustic_optimizer.state_dict(),
                    }, "action_outcome": {"version": 2, "weights": self.actions.state_dict(), "optimizer": self.action_optimizer.state_dict(),
                                          "updates": self.action_updates, "checks": self.action_checks}, **state}, stage)
        stage.replace(self.checkpoint)
        publish(self.directory / "status.json", state)
        print(json.dumps(state), flush=True)


def live(client: Path, learner: Learner, limit: int | None) -> None:
    sense_path = client / "sense.json"
    effort_path = client / "effort.json"
    first = json.loads(sense_path.read_text())
    initial_clip = int(first.get("heard_sequence", -1))
    ears = Ears(client, initial_clip)
    sequence = int(first.get("effort", -1))
    if effort_path.exists():
        sequence = max(sequence, int(json.loads(effort_path.read_text())["sequence"]))
    old_frames = learner.frames
    heard_at_start = learner.heard
    self_at_start = learner.heard_self
    last_packet = first["frame"], first["world_tick"]
    pending = None
    previous_drive = np.zeros(len(MOTOR_SIZES), dtype=np.int64)
    previous_ink = b""
    last_advance = monotonic()
    vision = deque()
    visible_print = deque()
    grasp_camera = GraspCamera()
    grasp_views = deque()
    vocal_efforts = deque(maxlen=4)
    heard_turn = None
    try:
        while limit is None or learner.frames - old_frames < limit:
            packet = json.loads(sense_path.read_text())
            frame, tick = packet["frame"], packet["world_tick"]
            previous_frame, previous_tick = last_packet
            if (frame, tick) == last_packet or tick == previous_tick:
                if learner.unwritten and monotonic() - last_advance > 2:
                    learner.save()
                sleep(0.012)
                continue
            if pending is not None and packet["effort"] < sequence and 0 < tick - pending.tick < 24:
                sleep(0.012)
                continue
            last_packet = frame, tick
            last_advance = monotonic()
            sense, ink = observe(packet, ears, previous_tick)
            learner.hearing_timing = {"delay_ticks": HEARING_DELAY, "packets": ears.clips + ears.own_clips,
                                      "late": ears.late, "expired": ears.expired}
            if not 0 < tick - previous_tick < 24:
                vision.clear()
                visible_print.clear()
                grasp_views.clear()
            vision.append((tick, sense["light"]))
            visible_print.append((tick, ink))
            while tick - vision[0][0] > VISION_MEMORY_TICKS:
                vision.popleft()
                visible_print.popleft()
            while grasp_views and tick - grasp_views[0].grasped > VISION_MEMORY_TICKS:
                grasp_views.popleft()
            learner.heard = heard_at_start + ears.clips
            learner.heard_self = self_at_start + ears.own_clips
            if pending is not None and packet["effort"] == sequence and 0 < tick - pending.tick < 24 and frame > previous_frame:
                learner.accept(pending, sense)
                if (grasp := grasp_camera.observe(pending, tick, sense)) is not None:
                    grasp_views.append(grasp)
                previous_drive = pending.drive
            else:
                learner.separate()
                grasp_camera.grasped = None
                previous_drive = np.zeros(len(MOTOR_SIZES), dtype=np.int64)
                previous_ink = b""
            pending = Moment(sense, previous_drive, previous_drive, 0, learner.segment, tick, bool(ink and ink != previous_ink))
            previous_ink = ink
            if limit is not None and learner.frames - old_frames >= limit:
                break
            pending.drive, pending.logp, context = learner.choose(pending)
            sequence += 1
            publish(effort_path, effort(pending.drive, sequence))
            audible = learner.audible
            block_ticks = ears.span_clock[::EAR_BLOCK] // SAMPLES_PER_TICK
            own_effort = np.zeros(len(block_ticks), dtype=np.bool_)
            for start, end in vocal_efforts:
                own_effort |= (block_ticks >= start) & (block_ticks <= end)
            audible.hear(ears.span, tick, own_effort, ears.span_clock)
            listening = learner.listening
            listening.hear(listening_pressure(ears.span, own_effort), tick, False, ears.span_clock)
            learner.voice.hear_attempt(audible.after_vocal_effort, audible.completed_onsets)
            arrivals, completed = listening.arrivals, listening.completed
            if listening.other in completed:
                heard_turn = listening.other
            recall = None
            can_recall = tick - learner.voice.last_heard > 100 and learner.grounding.speech_available(tick)
            if arrivals or completed or can_recall:
                _, view = scene_at(vision, tick)
                learner.grounding.observe(tick, view, arrivals, completed,
                                           clocks=listening.arrival_ticks, vision=vision, ink=visible_print,
                                           grasps=grasp_views,
                                           endings=listening.completed_ends)
                if can_recall and not completed:
                    recall = lambda: learner.grounding.speak(view, tick)
            utterance = learner.voice.decide(tick, context, heard_turn, float(sense["body"][HUNGER]),
                                             float(sense["body"][COMFORT]), recall,
                                             listening=listening.path is not None,
                                             explore=learner.grounding.phrasing.explore)
            if utterance is not None:
                vocal_efforts.append((tick, learner.voice.own_sound_until))
                publish(client / "voice.json", utterance)
    except KeyboardInterrupt:
        pass
    finally:
        resting = np.zeros(len(MOTOR_SIZES), dtype=np.int64)
        resting[-1] = 2
        publish(effort_path, effort(resting, sequence + 1))
        learner.save()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--client", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=181)
    parser.add_argument("--width", type=int, help="Feature width for a newly initialized model")
    parser.add_argument("--depth", type=int, help="Number of temporal attention layers in a new model")
    parser.add_argument("--context", type=int, help="Number of consecutive sensorimotor encounters in attention")
    parser.add_argument("--replay-from", type=Path, help="Warm up on raw encounters saved by another Hearth run")
    parser.add_argument("--replay-updates", type=int, default=0)
    args = parser.parse_args()
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be positive")
    if args.width is not None and (args.width < 64 or args.width % 4):
        parser.error("--width must be at least 64 and divisible by four")
    if args.depth is not None and args.depth < 1:
        parser.error("--depth must be positive")
    if args.context is not None and args.context <= max(HORIZONS[-1]):
        parser.error("--context must exceed the longest prediction horizon")
    if args.replay_updates < 0 or bool(args.replay_from) != bool(args.replay_updates):
        parser.error("Specify --replay-from and a positive --replay-updates together")
    torch.set_num_threads(2)
    if torch.device(args.device).type == "cuda":
        torch.set_float32_matmul_precision("high")
    with (args.client / "motor.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another Ember learner is already controlling this body")
        config = {key: getattr(args, key) for key in ("width", "depth", "context") if getattr(args, key) is not None}
        learner = Learner(args.out, torch.device(args.device), args.seed, config)
        if args.replay_from:
            if learner.checkpoint.exists():
                parser.error("Replay warmup requires a new run directory")
            learner.history.extend(experiences(args.replay_from))
            if not learner.history:
                parser.error("No recorded encounters were found for replay")
            learner.replayed = len(learner.history)
            learner.segment = learner.history[-1].segment + 1
            for _ in range(args.replay_updates):
                learner.train()
            if not learner.updates:
                parser.error("Recorded scenes are too short for the configured context")
            learner.save()
        elif not learner.checkpoint.exists():
            learner.save()
        if learner.rehearse_action_outcomes():
            learner.save()
        if not learner.grounding.phrasing.steps:
            learner.grounding.phrasing.fit(list(learner.grounding.history), steps=240)
            if learner.grounding.phrasing.steps:
                learner.save()
        live(args.client, learner, args.frames)


if __name__ == "__main__":
    main()
