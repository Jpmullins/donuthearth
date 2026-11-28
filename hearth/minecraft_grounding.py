"""Associate the view at a sound's onset with acoustic movements learned from hearing it."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from math import ceil
from pathlib import Path
import wave

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .minecraft_mind import native_resolution
from .minecraft_phrases import HOLDOUT_GAP, GroundedPhrases, training_before_holdout
from .minecraft_voice import HOP, MOTOR_STEPS, PHRASE_STEPS, RATE, STRIDE, Mouth, heard_bands


LOOKS = 3
RESERVED = 8
ALIGNMENT_RESERVED = 32
HISTORY = 256
REHEARSAL_EXCERPTS = 8
EXCERPT_LENGTH = 16
REHEARSAL_REFRESH_STEPS = 64


def scene_at(vision: Iterable[tuple[int, np.ndarray]], tick: int) -> tuple[int, np.ndarray] | None:
    """Recover camera glimpses already seen when sound reached the simulated ears."""
    glimpses = [(when, frame) for when, frame in vision if when <= tick][-LOOKS:]
    if not glimpses or tick - glimpses[-1][0] > 10:
        return None
    frames = [frame for _, frame in glimpses]
    return glimpses[-1][0], np.stack([frames[0]] * (LOOKS - len(frames)) + frames)


def scene_while_listening(vision: Iterable[tuple[int, np.ndarray]], onset: int,
                          finished: int) -> tuple[np.ndarray, np.ndarray] | None:
    glimpses = [(tick, frame) for tick, frame in vision if onset <= tick <= finished]
    if not glimpses or glimpses[0][0] - onset > 10 or finished - glimpses[-1][0] > 10:
        return None
    if any(later[0] - earlier[0] > 20 for earlier, later in zip(glimpses, glimpses[1:])):
        return None
    locations = np.rint(np.linspace(0, len(glimpses) - 1, min(len(glimpses), LOOKS))).astype(int)
    selected = [glimpses[index] for index in locations]
    return np.asarray([tick for tick, _ in selected]), np.stack([frame for _, frame in selected])


def print_while_listening(ink: Iterable[tuple[int, bytes]], onset: int, finished: int) -> bytes | None:
    glimpses = [(tick, text) for tick, text in ink if onset <= tick <= finished]
    if len(glimpses) < 2 or glimpses[0][0] - onset > 6 or finished - glimpses[-1][0] > 6:
        return None
    printed = glimpses[0][1]
    if not printed or any(text != printed for _, text in glimpses):
        return None
    if any(later[0] - earlier[0] > 10 for earlier, later in zip(glimpses, glimpses[1:])):
        return None
    return printed


@dataclass(eq=False)
class Encounter:
    view: np.ndarray
    sound: np.ndarray
    full_sound: np.ndarray | None = None
    onset: int = 0
    finished: int = 0
    listening: np.ndarray | None = None
    hearing_window: tuple[int, int] | None = None
    listening_print: bytes | None = None


def rehearsal_excerpts(paths: list[Path], rotation: int = 0) -> list[list[Path]]:
    """Choose short stretches from early through recent history outside the live window."""
    older = paths[:-HISTORY]
    if not older:
        return []
    count = min(REHEARSAL_EXCERPTS, max(1, len(older) // EXCERPT_LENGTH))
    boundaries = np.linspace(0, len(older), count + 1, dtype=int)
    excerpts = []
    for first, last in zip(boundaries, boundaries[1:]):
        length = min(EXCERPT_LENGTH, last - first)
        slots = max(1, (last - first) // length)
        start = first + ((slots // 2 + rotation) % slots) * length
        excerpts.append(older[start:start + length])
    return excerpts


def read_encounter(path: Path) -> Encounter:
    with np.load(path, allow_pickle=False) as record:
        full, listening = record.get("full_sound"), record.get("listening_view")
        onset = int(path.stem.split("-", 1)[0])
        finished = record.get("finished")
        if finished is None:
            frames = full.shape[-1] if full is not None else record["sound"].shape[-1]
            finished = onset + ceil(frames * HOP * 20 / RATE) + 4
        timing = ((int(record["physical_onset"]), int(record["physical_end"]))
                  if "physical_onset" in record and "physical_end" in record else None)
        printed = record.get("listening_print")
        return Encounter(native_resolution(record["view"]), record["sound"], full, onset, int(finished),
                     native_resolution(listening) if listening is not None else None, timing,
                     printed.tobytes() if printed is not None else None)


class SceneVoice(nn.Module):
    """Map a sequence of visual features into a sequence of the mouth's learned motor features."""

    def __init__(self, width: int, mouth_width: int):
        super().__init__()
        self.mouth_width = mouth_width
        self.associate = nn.Sequential(nn.Flatten(), nn.LayerNorm(LOOKS * width),
                                       nn.Linear(LOOKS * width, 256), nn.GELU(),
                                       nn.Linear(256, (MOTOR_STEPS // STRIDE) * mouth_width), nn.Tanh())

    def forward(self, seen: Tensor) -> Tensor:
        return self.associate(seen).unflatten(-1, (MOTOR_STEPS // STRIDE, self.mouth_width))


class SceneSound(nn.Module):
    """Score whether patches of a scene and short stretches of a sound belong together."""

    def __init__(self, mouth_width: int, width: int = 96, *, focus_on_spans: bool = False, visual_width: int = 64):
        super().__init__()
        self.focus_on_spans = focus_on_spans
        self.vision = nn.Sequential(nn.Linear(visual_width, width), nn.GELU(), nn.Linear(width, width))
        self.audio = nn.Sequential(nn.Conv1d(mouth_width, width, 5, padding=2), nn.GELU(),
                                   nn.Conv1d(width, width, 3, padding=1))

    def forward(self, regions: Tensor, sounds: Tensor, audible: Tensor, visible: Tensor | None = None) -> Tensor:
        visual = F.normalize(self.vision(regions), dim=-1)
        acoustic = F.normalize(self.audio(sounds.transpose(1, 2)).transpose(1, 2), dim=-1)
        matches = torch.einsum("ipd,jtd->ijpt", visual, acoustic)
        # Each stretch can align with its own region. Soft pooling lets more than one region contribute.
        logits = matches * 12
        if visible is not None:
            logits = logits.masked_fill(~visible[:, None, :, None], -torch.inf)
        local = logits.softmax(dim=2).mul(matches).sum(2)
        mean = (local * audible).sum(-1) / audible.sum(-1).clamp_min(1)
        span_length = 7
        if not self.focus_on_spans or local.size(-1) < span_length:
            return mean
        spans = local.unfold(-1, span_length, 1).mean(-1)
        heard_spans = audible.unfold(-1, span_length, 1).all(-1)
        logits = (spans * 12).masked_fill(~heard_spans, torch.finfo(spans.dtype).min)
        strongest = (logits.softmax(-1) * spans).sum(-1)
        # A named thing can correspond to a short part of an utterance. Keep the
        # whole utterance in the score so an isolated acoustic match cannot win alone.
        return torch.where(heard_spans.any(-1), 0.4 * mean + 0.6 * strongest, mean)


@torch.no_grad()
def recording_relationships(examples: list[Encounter], device: torch.device) -> tuple[Tensor, Tensor]:
    """Find ambiguous comparisons and short sounds that recur on separate occasions."""
    windows = [example.hearing_window for example in examples]
    starts, ends = torch.tensor([window or (-1, -1) for window in windows], device=device).unbind(1)
    known = starts.ge(0) & ends.ge(starts)
    overlaps = (known[:, None] & known
                & (starts[:, None].maximum(starts) <= ends[:, None].minimum(ends)))

    # Spectral contours retain temporal order while tolerating loudness and small duration changes.
    tracks = [example.full_sound if example.full_sound is not None else example.sound for example in examples]
    lengths = torch.tensor([track.shape[-1] for track in tracks], device=device)
    contours = torch.stack([F.adaptive_avg_pool2d(torch.from_numpy(track)[None].float(), (48, 24))[0]
                            for track in tracks]).to(device)
    contours = F.normalize((contours - contours.mean(-1, keepdim=True)).flatten(1), dim=1)
    similarity = contours @ contours.T
    agreement = similarity * lengths[:, None].minimum(lengths) / lengths[:, None].maximum(lengths).clamp_min(1)
    similar = agreement.ge(0.82)
    short = lengths.le(200)
    separate = known[:, None] & known & (starts[:, None] - starts).abs().ge(45) & ~overlaps
    recurrent = similar & short[:, None] & short & separate
    return (overlaps | similar).fill_diagonal_(False), recurrent


def ambiguous_pairs(examples: list[Encounter], device: torch.device) -> Tensor:
    """Find pairs for which the recordings give no reliable evidence of a mismatch."""
    return recording_relationships(examples, device)[0]


def alignment_loss(scores: Tensor, ambiguous: Tensor, recurrent: Tensor | None = None) -> Tensor:
    excluded = ambiguous if recurrent is None else ambiguous & ~recurrent
    logits = (scores * 12).masked_fill(excluded, -torch.inf)
    own_scenes = torch.arange(scores.size(0), device=scores.device)
    if recurrent is not None:
        loss = 0
        for values, repeats in ((logits, recurrent), (logits.T, recurrent.T)):
            log_probabilities = values.log_softmax(dim=1)
            matched = -log_probabilities.diag()
            count = repeats.sum(1)
            other_occurrences = -log_probabilities.masked_fill(~repeats, 0).sum(1) / count.clamp_min(1)
            loss += torch.where(count > 0, 0.75 * matched + 0.25 * other_occurrences, matched).mean()
        return 0.5 * loss
    return 0.5 * (F.cross_entropy(logits, own_scenes) + F.cross_entropy(logits.T, own_scenes))


def match_scores(scores: Tensor, ambiguous: Tensor | None = None) -> dict:
    count = scores.size(0)
    diagonal = torch.eye(count, dtype=torch.bool, device=scores.device)
    expected = torch.arange(count, device=scores.device)
    ranked = scores if ambiguous is None else scores.masked_fill(ambiguous, -torch.inf)
    negatives = ~diagonal if ambiguous is None else ~(diagonal | ambiguous)
    comparable = negatives.any(1)
    result = {"held": int(comparable.sum()),
              "scene_to_sound": int((ranked.argmax(1).eq(expected) & comparable).sum()),
              "sound_to_scene": int((ranked.argmax(0).eq(expected) & comparable).sum()),
              "margin": float(scores.diag()[comparable].mean() - scores[negatives].mean()) if comparable.any() else None}
    if ambiguous is not None:
        result.update(excluded_pairs=int(ambiguous.sum() // 2),
                      chance_hits=float((1 / (1 + negatives.sum(1)[comparable])).sum()))
    return result


@torch.no_grad()
def encode_scene_sound(examples: list[Encounter], eye: nn.Module, mouth: Mouth, device: torch.device,
                       include_listening: bool = False, *, preserve_detail: bool = False) -> tuple[Tensor, ...]:
    groups = [np.concatenate((example.view, example.listening))
              if include_listening and example.listening is not None else example.view for example in examples]
    counts = [len(group) for group in groups]
    longest = max(counts)
    view = np.stack([np.pad(group, ((0, longest - len(group)), (0, 0), (0, 0), (0, 0))) for group in groups])
    photos = torch.as_tensor(view, device=device).flatten(0, 1).float() / 255
    if preserve_detail:
        fine = eye[:2](photos)
        middle = eye[2:4](fine)
        coarse = eye[4:6](middle)
        # Small held objects can disappear in an average over the deeper features.
        regions = torch.cat((F.adaptive_avg_pool2d(coarse, (5, 8)),
                             F.adaptive_max_pool2d(middle, (5, 8)),
                             F.adaptive_max_pool2d(fine, (5, 8))), dim=1)
    else:
        regions = F.adaptive_avg_pool2d(eye[:6](photos), (5, 8))
    regions = regions.flatten(2).transpose(1, 2)
    seen = torch.arange(longest, device=device) < torch.tensor(counts, device=device)[:, None]
    visible = seen.repeat_interleave(regions.size(1), dim=1)
    regions = regions.reshape(len(examples), -1, regions.size(-1))
    tracks = [item.full_sound if item.full_sound is not None else item.sound for item in examples]
    length = max(track.shape[-1] for track in tracks)
    length += (-length) % STRIDE
    stacked = np.stack([np.pad(track, ((0, 0), (0, length - track.shape[-1]))) for track in tracks])
    spectrum = torch.as_tensor(stacked, device=device, dtype=torch.float32)
    sound = mouth.encode(spectrum)
    audible = spectrum.unflatten(-1, (-1, STRIDE)).amax(dim=(1, 3)) > 0
    return regions, sound * audible[..., None], audible, visible


class VocalGrounding:
    """Learn from Ember's causally paired retinal and acoustic recordings."""

    def __init__(self, directory: Path, eye: nn.Module, mouth: Mouth, width: int, device: torch.device,
                 remembered_vision: Iterable[tuple[int, np.ndarray]] = ()):
        self.directory = directory / "scenes"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.checkpoint = directory / "grounding.pt"
        self.eye = eye
        self.mouth = mouth
        self.device = device
        self.model = SceneVoice(width, mouth.start.size(-1)).to(device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=3e-4, fused=device.type == "cuda")
        self.alignment = SceneSound(mouth.start.size(-1)).to(device)
        self.alignment_optimizer = torch.optim.AdamW(self.alignment.parameters(), lr=3e-4, fused=device.type == "cuda")
        self.alignment_steps = 0
        self.matches = {}
        self.rng = np.random.default_rng(14)
        self.history: deque[Encounter] = deque(maxlen=HISTORY)
        self.rehearsal: list[list[Encounter]] = []
        self.last_rehearsal = -REHEARSAL_REFRESH_STEPS
        self.opened: dict[Path, tuple[int, np.ndarray, int | None, int | None]] = {}
        self.count = 0
        self.timed_views = 0
        self.listening_views = 0
        self.printed_listening = 0
        self.recovered_listening = 0
        self.steps = 0
        self.metrics = {}
        saved = sorted(self.directory.glob("*.npz"))
        self.count = len(saved)
        remembered = dict(remembered_vision)
        remembered_ticks = np.asarray(sorted(remembered))
        for path in saved[-HISTORY:]:
            episode = read_encounter(path)
            if episode.listening is None and remembered and episode.hearing_window is not None:
                began, ended = episode.hearing_window
                first, last = np.searchsorted(remembered_ticks, (began, ended + 1))
                recovered = scene_while_listening(((int(t), remembered[t]) for t in remembered_ticks[first:last]),
                                                 began, ended)
                if recovered is not None:
                    episode.listening = native_resolution(recovered[1])
                    self.recovered_listening += 1
            self.history.append(episode)
        if self.checkpoint.is_file():
            checkpoint = torch.load(self.checkpoint, map_location=device, weights_only=True)
            self.model.load_state_dict(checkpoint["model"])
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            self.steps = checkpoint["steps"]
            self.timed_views = checkpoint.get("timed_views", 0)
            self.listening_views = checkpoint.get("listening_views", 0)
            self.printed_listening = checkpoint.get("printed_listening", 0)
            self.metrics = checkpoint["metrics"]
            if "alignment" in checkpoint:
                self.alignment.load_state_dict(checkpoint["alignment"])
                self.alignment_optimizer.load_state_dict(checkpoint["alignment_optimizer"])
                self.alignment_steps = checkpoint["alignment_steps"]
                self.matches = checkpoint["matches"]
        self.phrasing = GroundedPhrases(directory, eye, mouth, width, LOOKS, device)

    def refresh_rehearsal(self) -> None:
        if self.steps - self.last_rehearsal < REHEARSAL_REFRESH_STEPS:
            return
        rotation = self.steps // REHEARSAL_REFRESH_STEPS
        self.rehearsal = [[read_encounter(path) for path in group]
                          for group in rehearsal_excerpts(sorted(self.directory.glob("*.npz")), rotation)]
        self.last_rehearsal = self.steps

    def training_batch(self, recent: list[Encounter], old: list[Encounter]) -> list[Encounter]:
        past = min(len(old), 4)
        return ([recent[i] for i in self.rng.choice(len(recent), min(16 - past, len(recent)), replace=False)]
                + [old[i] for i in self.rng.choice(len(old), past, replace=False)])

    def observe(self, tick: int, view: np.ndarray, arrivals: list[Path], completed: list[Path], *,
                clocks: dict[Path, int] | None = None, vision: Iterable[tuple[int, np.ndarray]] = (),
                ink: Iterable[tuple[int, bytes]] = (),
                endings: dict[Path, int] | None = None) -> None:
        vision = tuple(vision)
        ink = tuple(ink)
        for clip in arrivals:
            heard_at = clocks.get(clip) if clocks else None
            timed = scene_at(vision, heard_at) if heard_at is not None and heard_at <= tick else None
            self.opened[clip] = ((tick, timed[1], timed[0], heard_at) if timed is not None
                                 else (tick, view.copy(), None, heard_at))
        for clip in completed:
            episode = self.opened.pop(clip, None)
            if episode is None:
                continue
            try:
                full_sound = heard_bands(clip)[:, :PHRASE_STEPS]
            except (OSError, ValueError, wave.Error):
                continue
            onset, original_view, scene_tick, heard_at = episode
            physical_end = (endings or {}).get(clip)
            window = (heard_at, physical_end) if heard_at is not None and physical_end is not None else None
            listening = scene_while_listening(vision, *window) if window is not None else None
            printed = print_while_listening(ink, *window) if window is not None else None
            heard = full_sound[:, -MOTOR_STEPS:]
            target = F.pad(heard, (0, MOTOR_STEPS - heard.size(-1))).numpy().astype(np.float16)
            full = full_sound.numpy().astype(np.float16)
            name = self.directory / f"{onset:012d}-{clip.stem}.npz"
            if name.exists():
                continue
            stage = name.with_suffix(".tmp")
            with stage.open("wb") as stream:
                timing = {key: value for key, value in (("scene_tick", scene_tick), ("physical_onset", heard_at),
                                                        ("physical_end", physical_end)) if value is not None}
                if listening is not None:
                    timing.update(listening_ticks=listening[0], listening_view=listening[1])
                if printed is not None:
                    timing["listening_print"] = np.frombuffer(printed, dtype=np.uint8)
                np.savez_compressed(stream, view=original_view, sound=target, full_sound=full, finished=tick, **timing)
            stage.replace(name)
            self.history.append(Encounter(original_view, target, full, onset, tick,
                                          listening[1] if listening is not None else None, window, printed))
            self.count += 1
            self.timed_views += int(scene_tick is not None)
            self.listening_views += int(listening is not None)
            self.printed_listening += int(printed is not None)

    @torch.no_grad()
    def eyes(self, view: np.ndarray) -> Tensor:
        photos = torch.as_tensor(view, device=self.device).flatten(0, 1).float() / 255
        return self.eye(photos).unflatten(0, (len(view), LOOKS))

    @torch.no_grad()
    def batch(self, examples: list[Encounter]) -> tuple[Tensor, Tensor]:
        seen = self.eyes(np.stack([example.view for example in examples]))
        sound = torch.as_tensor(np.stack([example.sound for example in examples]),
                                device=self.device, dtype=torch.float32)
        return seen, self.mouth.encode(sound)

    @torch.no_grad()
    def scene_sound_inputs(self, examples: list[Encounter], include_listening: bool = False) -> tuple[Tensor, ...]:
        return encode_scene_sound(examples, self.eye, self.mouth, self.device, include_listening)

    def fit_alignment(self, reserve: list[Encounter], archived: list[Encounter]) -> None:
        if len(reserve) < ALIGNMENT_RESERVED + 16:
            return
        held = reserve[-ALIGNMENT_RESERVED:]
        training = training_before_holdout(reserve, ALIGNMENT_RESERVED)
        old = [episode for episode in archived if episode.finished < held[0].onset - HOLDOUT_GAP]
        if len(training) < 16:
            return
        for _ in range(4):
            batch = self.training_batch(training, old)
            scores = self.alignment(*self.scene_sound_inputs(batch, include_listening=True))
            loss = alignment_loss(scores, ambiguous_pairs(batch, self.device))
            self.alignment_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.alignment.parameters(), 1)
            self.alignment_optimizer.step()
            self.alignment_steps += 1
        with torch.no_grad():
            scores = self.alignment(*self.scene_sound_inputs(held, include_listening=True))
            self.matches = match_scores(scores)
            self.matches["distinct"] = match_scores(scores, ambiguous_pairs(held, self.device))
            observed = [episode for episode in held if episode.listening is not None]
            if len(observed) >= 8:
                self.matches["listening"] = {
                    "onset": match_scores(self.alignment(*self.scene_sound_inputs(observed))),
                    "with_listening": match_scores(self.alignment(*self.scene_sound_inputs(observed, include_listening=True))),
                }

    def fit(self) -> None:
        if len(self.history) < 2 * RESERVED:
            return
        reserve = sorted(self.history, key=lambda episode: (episode.onset, episode.finished))
        held = reserve[-RESERVED:]
        training = training_before_holdout(reserve, RESERVED)
        if not training:
            return
        self.refresh_rehearsal()
        archived = [episode for group in self.rehearsal for episode in group]
        old = [episode for episode in archived if episode.finished < held[0].onset - HOLDOUT_GAP]
        for _ in range(4):
            seen, heard = self.batch(self.training_batch(training, old))
            loss = F.smooth_l1_loss(self.model(seen), heard, beta=0.15)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1)
            self.optimizer.step()
            self.steps += 1
        self.metrics = self.evaluate(training[-32:], held)
        self.fit_alignment(reserve, archived)
        self.phrasing.fit(reserve, rehearsal=self.rehearsal)

    @torch.no_grad()
    def evaluate(self, training: list[Encounter], held: list[Encounter]) -> dict:
        seen, heard = self.batch(held)
        _, recordings = self.batch(training)
        expected = self.mouth.drive(heard)
        spoken = self.mouth.drive(self.model(seen))
        generic = self.mouth.drive(recordings.mean(0, keepdim=True))
        errors = ((spoken[:, None] - expected[None]).square() * (1 + expected[None])).mean((-1, -2))
        matched = errors.diag().mean().item()
        mask = torch.eye(len(held), dtype=torch.bool, device=self.device)
        shuffled = errors[~mask].mean().item()
        average = ((generic - expected).square() * (1 + expected)).mean().item()
        hits = int(errors.argmin(0).eq(torch.arange(len(held), device=self.device)).sum())
        return {"held": len(held), "matched": matched, "shuffled": shuffled, "average": average, "hits": hits,
                "helps": matched < 0.97 * min(shuffled, average) and hits >= 2}

    @torch.inference_mode()
    def speech_available(self, tick: int) -> bool:
        return bool(self.metrics.get("helps") or (self.phrasing.metrics.get("helps") and self.history
                    and tick - self.history[-1].finished <= 240))

    @torch.inference_mode()
    def speak(self, view: np.ndarray, tick: int) -> Tensor | None:
        phrase = self.phrasing.speak(view, tick, self.history[-1] if self.history else None)
        if phrase is not None:
            return phrase
        if self.metrics.get("helps"):
            return self.mouth.drive(self.model(self.eyes(view[None])))[0]
        return None

    def persist(self) -> None:
        self.phrasing.persist()
        stage = self.checkpoint.with_suffix(".tmp")
        torch.save({"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                    "steps": self.steps, "metrics": self.metrics, "timed_views": self.timed_views,
                    "listening_views": self.listening_views, "printed_listening": self.printed_listening,
                    "alignment": self.alignment.state_dict(), "alignment_optimizer": self.alignment_optimizer.state_dict(),
                    "alignment_steps": self.alignment_steps, "matches": self.matches}, stage)
        stage.replace(self.checkpoint)
