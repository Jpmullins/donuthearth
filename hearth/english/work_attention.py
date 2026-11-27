"""Ground an audible invitation to work in a part of Ember's current view."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from hearth.embodied.world import LIGHT_CHANNELS
from .experience import WIDTH


WORK_WIDTH = 64
TALK, NAMED, SHARED, RELEASE = range(4)


class WorkAttention(nn.Module):
    def __init__(self, *, local_evidence: bool = False) -> None:
        super().__init__()
        self.local_evidence = local_evidence
        acoustic = (nn.Conv1d(WIDTH, WIDTH, 5, padding=2), nn.GELU(),
                    nn.Conv1d(WIDTH, WIDTH, 7, stride=2, padding=3), nn.GELU())
        if local_evidence:
            self.passages = nn.Sequential(*acoustic)
            self.turn = nn.Sequential(nn.Linear(16 * WIDTH, WIDTH), nn.LayerNorm(WIDTH), nn.GELU())
        else:
            self.turn = nn.Sequential(*acoustic, nn.AdaptiveAvgPool1d(15), nn.Flatten(1),
                                      nn.Linear(15 * WIDTH, WIDTH), nn.LayerNorm(WIDTH), nn.GELU())
        self.readiness = nn.Linear(WIDTH, 4)
        self.naming = nn.Linear(WIDTH, WORK_WIDTH)
        self.reply = None
        self.recollection = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, WORK_WIDTH))
        self.surface = nn.Sequential(nn.Conv1d(3 * LIGHT_CHANNELS, WIDTH, 5, padding=2), nn.GELU(),
                                     nn.Conv1d(WIDTH, WIDTH, 3, padding=1), nn.GELU(),
                                     nn.Conv1d(WIDTH, WORK_WIDTH, 1))

    def add_reply_gate(self) -> None:
        if self.reply is None:
            self.reply = nn.Sequential(nn.Linear(2 * WIDTH, WIDTH), nn.LayerNorm(WIDTH), nn.GELU(),
                                       nn.Linear(WIDTH, 1)).to(self.readiness.weight.device)

    def hear_turn(self, learner, hearing: Tensor) -> Tensor:
        short = learner.local_groups(learner.ear(hearing.transpose(1, 2)))
        if self.local_evidence:
            segments = self.passages(short)
            arranged = F.adaptive_avg_pool1d(segments, 15).flatten(1)
            salient = segments[:, :, -17:].amax(-1)
            short = torch.cat((arranged, salient), dim=-1)
        return self.turn(short)

    def listen(self, learner, hearing: Tensor) -> tuple[Tensor, Tensor]:
        heard = self.hear_turn(learner, hearing)
        return self.naming(heard), self.readiness(heard)

    def reply_to(self, work: Tensor, conversation: Tensor) -> Tensor:
        return self.reply(torch.cat((work, conversation), dim=-1)).squeeze(-1)

    def detail(self, learner, physical: Tensor) -> Tensor:
        light = learner.survey_navigation.lights(physical)
        return self.surface(light)

    def aim(self, surface: Tensor, query: Tensor) -> Tensor:
        return 10 * torch.einsum("bcr,bc->br", F.normalize(surface, dim=1), F.normalize(query, dim=1))


@dataclass
class WorkIntent:
    query: Tensor
    active: Tensor
    previous: Tensor
    after_completion: Tensor

    @classmethod
    def start(cls, like: Tensor) -> "WorkIntent":
        empty = like.new_zeros(len(like), dtype=torch.bool)
        return cls(like.new_zeros((len(like), WORK_WIDTH)), empty, like.new_zeros(len(like), dtype=torch.long),
                   empty.clone())

    def hear(self, policy: WorkAttention, sensed: Tensor, logits: Tensor, held: Tensor, available: Tensor,
             finished: Tensor) -> Tensor:
        certainty, kind = logits.softmax(-1).max(-1)
        current = torch.where(certainty >= 0.78, kind, TALK)
        current = torch.where((current == SHARED) & ~available, TALK, current)
        self.after_completion = (self.after_completion | finished) & (current != TALK)
        named = (current == NAMED) & ~self.after_completion
        shared = (current == SHARED) & ~self.after_completion
        self.active = (self.active | named | shared) & ~((current == RELEASE) | finished)
        self.query = torch.where(named[:, None], sensed, self.query)
        self.query = torch.where(shared[:, None], policy.recollection(held), self.query)
        transition = torch.where((current != self.previous) & (named | shared | (current == RELEASE)), current, TALK)
        self.previous = current
        return transition

    def focus(self, policy: WorkAttention, learner, physical: Tensor) -> Tensor:
        near = policy.aim(policy.detail(learner, physical), self.query)
        return near.softmax(-1) * self.active[:, None]


def load_work_attention(path: Path, device: torch.device) -> WorkAttention:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("format") != "hearth-work-attention-v1":
        raise ValueError("Expected Ember's learned attention for work")
    model = WorkAttention(local_evidence=saved.get("local_evidence", False)).to(device)
    if saved.get("reply_gate", False):
        model.add_reply_gate()
    model.load_state_dict(saved["weights"])
    return model.eval()
