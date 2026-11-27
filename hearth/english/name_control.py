"""Keep what was heard together with what was seen, without keeping the teacher's words."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import Tensor
from torch.nn import functional as F

from .delivery_control import DeliveryControl
from .delivery_mind import DELIVER, PICK, SPEECH
from .name_hearing import NAME_WIDTH
from .name_lessons import FETCHING, HANDOVER, NAMING, QUIET
from .name_sight import NameSight


@dataclass
class NameMemory:
    sound: Tensor
    shape: Tensor
    observed: Tensor
    reference: Tensor
    confidence: Tensor

    @classmethod
    def start(cls, like: Tensor, capacity: int = 12) -> "NameMemory":
        atoms = like.new_zeros((len(like), capacity, NAME_WIDTH))
        when = like.new_zeros((len(like), capacity), dtype=torch.long)
        writing = torch.full_like(when[:, 0], -1)
        return cls(atoms, atoms.clone(), when, writing, like.new_zeros(len(like)))

    def load(self, path: Path) -> None:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state.get("format") != "hearth-name-memory-v1":
            raise ValueError("Expected a saved naming memory")
        for name in ("sound", "shape", "observed"):
            target = getattr(self, name)
            value = state.get(name)
            if not isinstance(value, Tensor) or value.size() != target.size() or value.dtype != target.dtype:
                raise ValueError("This naming memory does not fit the learner")
            target.copy_(value)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            torch.save({"format": "hearth-name-memory-v1", "sound": self.sound.cpu(), "shape": self.shape.cpu(),
                        "observed": self.observed.cpu()}, tmp)
        Path(tmp.name).replace(path)

    def keep(self, signal: Tensor, light: Tensor, eligible: Tensor, accuracy: Tensor, clock: int) -> bool:
        self.reference[~eligible] = -1
        self.confidence[~eligible] = 0
        update = eligible & ((self.reference < 0) | (accuracy > self.confidence + 0.004))
        if not bool(update.any()):
            return False
        earliest = self.observed.argmin(dim=1)
        stored = torch.where(self.reference < 0, earliest, self.reference)
        self.reference[update] = stored[update]
        self.confidence[update] = accuracy[update]
        target = stored[update]
        self.sound[update, target] = signal[update]
        self.shape[update, target] = light[update]
        self.observed[update, target] = clock
        return True

    def retrieve(self, ear, signal: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        familiar = torch.einsum("bnd,bd->bn", self.sound, signal)
        keys = familiar.masked_fill(self.observed == 0, -10)
        likeness, remembered = keys.max(1)
        confidence = ear.matches(likeness).sigmoid()
        value = self.shape.gather(1, remembered[:, None, None].expand(-1, 1, NAME_WIDTH)).squeeze(1)
        return value, confidence, remembered


class NamingControl(DeliveryControl):
    def __init__(self, learner, mind, body, beginning, ear, sight, memory_path: Path | None = None):
        super().__init__(learner, mind, body, beginning)
        self.name_ear, self.name_sight = ear, sight
        self.names = NameMemory.start(beginning)
        self.active_name = beginning.new_zeros((len(beginning), NAME_WIDTH))
        self.using_name = beginning.new_zeros(len(beginning), dtype=torch.bool)
        self.previous_hearing = beginning.new_zeros(len(beginning), dtype=torch.long)
        self.last_recognition = beginning.new_full((len(beginning),), -1, dtype=torch.long)
        self.last_wrote = beginning.new_zeros(len(beginning), dtype=torch.bool)
        self.optics = None
        self.memory_path = memory_path
        if memory_path is not None and memory_path.is_file():
            self.names.load(memory_path)
        self.elapsed = int(self.names.observed.max())

    @staticmethod
    def forced(logits: Tensor, desired: Tensor, override: Tensor) -> Tensor:
        choice = F.one_hot(desired, logits.size(-1))
        return torch.where(override[:, None], 20 * choice.to(logits.dtype), logits)

    def act(self, physical: Tensor, heard: Tensor, speaking: Tensor | None = None, *, camera: Tensor | None = None):
        if camera is not None:
            self.optics = (camera[:, None].expand(-1, 3, -1, -1) if self.optics is None
                           else torch.cat((self.optics[:, 1:], camera[:, None]), dim=1))
        return super().act(physical, heard, speaking)

    def prepare_direction(self, heard: Tensor, intended: Tensor, logits: Tensor, finished: Tensor):
        self.elapsed += 1
        name, context = self.name_ear(heard)
        confident, cue = context.softmax(-1).max(1)
        cue = torch.where(confident > 0.72, cue, QUIET)
        self.scene, bright, lamp = self.name_sight(self.optics if self.optics is not None else self.history)
        beam = lamp.sigmoid()
        seeing = (cue == NAMING) & (beam > 0.78)
        self.last_wrote = seeing & (self.names.reference < 0)
        changed = self.names.keep(name, NameSight.saw(self.scene, bright), seeing, confident * beam, self.elapsed)
        if changed and self.memory_path is not None:
            self.names.save(self.memory_path)

        calling = (cue == FETCHING) | (cue == HANDOVER)
        anchor, agreement, trace = self.names.retrieve(self.name_ear, name)
        recognized = calling & (agreement >= self.name_ear.recall_threshold) & ~finished
        self.last_recognition = torch.where(recognized & (self.previous_hearing != cue), trace, -1)
        self.previous_hearing = cue
        self.active_name[recognized] = anchor[recognized]
        self.using_name = (self.using_name | recognized) & ~(finished | seeing)
        legal = torch.where(recognized & (cue == FETCHING), PICK, SPEECH)
        legal = torch.where(recognized & (cue == HANDOVER), DELIVER, legal)
        return intended, self.forced(logits, legal, calling | (cue == NAMING)), calling | (cue == NAMING)

    def focus(self, appearance: Tensor) -> Tensor:
        ordinary = super().focus(appearance)
        named = NameSight.motor_focus(NameSight.find(self.scene, self.active_name).softmax(-1))
        spool = torch.where(self.using_name[:, None], named, ordinary[:, 0])
        return torch.stack((spool, ordinary[:, 1]), dim=1)
