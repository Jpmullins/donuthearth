"""Listen for two visual roles in a request and remember how the handover went."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from hearth.embodied.world import BODY_END, LIGHT_CHANNELS, LIGHT_END, RAYS
from .experience import WIDTH
from .hearing_stream import HISTORY_TICKS


SPEECH, DELIVER, PICK, PLACE, ASK_SPOOL, ASK_TRAY = range(6)


class DeliveryMind(nn.Module):
    def __init__(self, width: int = 256, depth: int = 4) -> None:
        super().__init__()
        self.width, self.depth = width, depth
        self.from_sound = nn.Sequential(nn.Linear(WIDTH, width), nn.LayerNorm(width))
        self.order = nn.Parameter(torch.randn(HISTORY_TICKS, width) * 0.04)
        self.requests = nn.Parameter(torch.randn(3, width) * 0.04)
        block = nn.TransformerEncoderLayer(width, 4, width * 3, 0.05, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.discourse = nn.TransformerEncoder(block, depth, norm=nn.LayerNorm(width), enable_nested_tensor=False)
        self.kind = nn.Linear(width, 6)
        self.concepts = nn.ModuleList(nn.Linear(width, width) for _ in range(2))
        self.camera = nn.Sequential(nn.Conv1d(3 * LIGHT_CHANNELS, 96, 3, padding=1), nn.GELU(),
                                    nn.Conv1d(96, width, 3, padding=1), nn.GELU())
        self.object_view = nn.Conv1d(width, width, 1)
        self.tray_view = nn.Conv1d(width, width, 1)
        self.answer = nn.Sequential(nn.Linear(3 * width, width), nn.GELU(), nn.Linear(width, WIDTH))
        self.witness = None
        self.questions = None
        self.public_witness = False

    def add_recorder(self) -> None:
        device = self.order.device
        features = 3 * (3 * LIGHT_CHANNELS + BODY_END - LIGHT_END)
        self.witness = nn.ModuleList(nn.Sequential(nn.Linear(features, self.width), nn.GELU(),
                                                   nn.Linear(self.width, self.width)) for _ in range(2)).to(device)
        self.questions = nn.Sequential(nn.Linear(8 * WIDTH + self.width, self.width), nn.LayerNorm(self.width), nn.GELU(),
                                       nn.Linear(self.width, 3)).to(device)

    def listen_to_groups(self, groups: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        sound = self.from_sound(groups) + self.order[-groups.size(1):]
        slots = self.requests.expand(len(sound), -1, -1)
        grasp, place, encounter = self.discourse(torch.cat((slots, sound), dim=1))[:, :3].unbind(1)
        aim = torch.stack((self.concepts[0](grasp), self.concepts[1](place)), dim=1)
        return aim, self.kind(encounter), encounter

    def sound_groups(self, learner, hearing: Tensor) -> Tensor:
        return learner.local_groups(learner.ear(hearing.transpose(1, 2))).transpose(1, 2)

    def listen(self, learner, hearing: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return self.listen_to_groups(self.sound_groups(learner, hearing))

    def see(self, view: Tensor) -> Tensor:
        light = view[..., :LIGHT_END].unflatten(-1, (RAYS, LIGHT_CHANNELS))
        features = torch.cat((light[:, -1], light.mean(1), light.amax(1) - light.amin(1)), dim=-1)
        surface = self.camera(features.transpose(1, 2))
        return torch.stack((self.object_view(surface), self.tray_view(surface)), dim=1)

    def locate(self, appearance: Tensor, asked: Tensor) -> Tensor:
        return 11 * torch.einsum("bscr,bsc->bsr", F.normalize(appearance, dim=2), F.normalize(asked, dim=2))

    def compose(self, remembered: Tensor, heard: Tensor) -> tuple[Tensor, Tensor]:
        context = self.answer(torch.cat((remembered.flatten(1), heard), dim=-1))
        return context[:, None], context.new_zeros((len(context), 1), dtype=torch.bool)

    def witness_view(self, view: Tensor, appearance: Tensor | None = None) -> Tensor:
        if self.witness is None:
            return appearance[..., RAYS // 2]
        light = view[..., :LIGHT_END].unflatten(-1, (RAYS, LIGHT_CHANNELS))
        seen = light[..., RAYS // 2 - 1:RAYS // 2 + 2, :].flatten(2)
        bodily = view[..., LIGHT_END:BODY_END]
        cue = torch.cat((seen, bodily), dim=-1).flatten(1)
        return torch.stack([track(cue) for track in self.witness], dim=1)

    def spoken_questions(self, groups: Tensor, event: Tensor) -> Tensor:
        return self.question_impression(groups, event)[0]

    def question_impression(self, groups: Tensor, event: Tensor) -> tuple[Tensor, Tensor]:
        sound = F.adaptive_avg_pool1d(groups.transpose(1, 2), 8).flatten(1)
        combined = torch.cat((sound, event), dim=1)
        projection, normal, activation, readout = self.questions
        impression = activation(normal(projection(combined)))
        return readout(impression), impression


@dataclass
class SharedWork:
    targets: Tensor
    available: Tensor
    remembered: Tensor
    witnessed: Tensor
    previous: Tensor
    had_contact: Tensor
    held_steady: Tensor

    @classmethod
    def start(cls, like: Tensor, width: int) -> "SharedWork":
        empty = like.new_zeros((len(like), 2, width))
        flags = like.new_zeros((len(like), 2), dtype=torch.bool)
        return cls(empty, flags, empty.clone(), flags.clone(), like.new_zeros(len(like), dtype=torch.long),
                   flags[:, 0].clone(), flags[:, 0].clone())

    def experience(self, witnessed: Tensor, contact: Tensor, clink: Tensor, *, remember_pickup: bool = False) -> None:
        approached = contact & ~self.had_contact
        steady = contact & self.had_contact
        looking = approached | (steady & ~self.held_steady) if remember_pickup else contact
        self.remembered[looking, 0] = witnessed[looking, 0]
        self.witnessed[:, 0] |= approached
        self.witnessed[approached, 1] = False
        self.remembered[clink, 1] = witnessed[clink, 1]
        self.witnessed[:, 1] |= clink
        self.available[clink] = False
        self.had_contact = contact
        self.held_steady = steady

    def interpret(self, aim: Tensor, logits: Tensor, finished: Tensor) -> Tensor:
        certainty, kind = logits.softmax(-1).max(-1)
        turn = torch.where(certainty >= 0.79, kind, SPEECH)
        taking = ((turn == DELIVER) | (turn == PICK)) & ~finished & ~self.had_contact
        toward = ((turn == DELIVER) | (turn == PLACE)) & ~finished
        self.targets[:, 0] = torch.where(taking[:, None], aim[:, 0], self.targets[:, 0])
        self.targets[:, 1] = torch.where(toward[:, None], aim[:, 1], self.targets[:, 1])
        self.available[:, 0] |= taking
        self.available[:, 1] |= toward
        self.available[finished] = False
        transition = torch.where(turn != self.previous, turn, SPEECH)
        self.previous = turn
        return transition

    def focus(self, mind: DeliveryMind, appearance: Tensor) -> Tensor:
        return mind.locate(appearance, self.targets).softmax(-1) * self.available[..., None]


def load_delivery_mind(path: Path, device: torch.device) -> tuple[DeliveryMind, dict]:
    stored = torch.load(path, map_location="cpu", weights_only=True)
    if stored.get("format") != "hearth-delivery-mind-v1":
        raise ValueError("Expected a mind trained in the handover room")
    model = DeliveryMind(stored["width"], stored["depth"]).to(device)
    if stored.get("recorder", False):
        model.add_recorder()
    model.public_witness = stored.get("public_witness", False)
    model.load_state_dict(stored["weights"])
    return model.eval(), stored
