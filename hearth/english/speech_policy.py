"""Choose whether to try speaking from remembered sensations and motor history."""

from pathlib import Path

import torch
from torch import Tensor, nn

from .experience import WIDTH


class SpeechDrive:
    """Translate a newly issued drive into one movement of the voice."""

    def __init__(self) -> None:
        self.active = False

    def advance(self, active: bool) -> bool:
        start = active and not self.active
        self.active = active
        return start


class SpeechPolicy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cutoff = 0.0
        self.answer_aware = False
        self.listen = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
        self.query = nn.Parameter(torch.randn(1, 1, WIDTH) * 0.05)
        self.value = nn.Sequential(nn.Linear(2 * WIDTH + 1, 96), nn.LayerNorm(96), nn.SiLU(), nn.Linear(96, 1))

    def forward(self, memory: Tensor, mask: Tensor, recent_speaking: Tensor) -> Tensor:
        query = self.query.expand(len(memory), -1, -1) + memory[:, :1]
        context, _ = self.listen(query, memory, memory, key_padding_mask=mask, need_weights=False)
        evidence = torch.cat((memory[:, 0], context[:, 0], recent_speaking[:, None]), dim=1)
        return self.value(evidence).squeeze(-1)


def load_speech_policy(path: Path, device: torch.device) -> SpeechPolicy:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != "hearth-speech-policy-v1":
        raise ValueError("Expected a learned speech decision policy")
    policy = SpeechPolicy().to(device)
    policy.load_state_dict(checkpoint["weights"])
    policy.cutoff = float(checkpoint.get("cutoff", 0.0))
    policy.answer_aware = bool(checkpoint.get("answer_aware", False))
    return policy.eval()
