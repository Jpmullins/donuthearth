"""Learn a written convention from English encountered through text sense."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from hearth.embodied.world import FRAME_SIZE

END, BEGIN, PAD = 256, 257, 258
CONTEXT = 8
MAX_LENGTH = 60


def encode(utterances: list[bytes], device: torch.device) -> Tensor:
    samples = []
    for utterance in utterances:
        if len(utterance) > MAX_LENGTH:
            raise ValueError("The workshop's text channel accepts at most 60 bytes per utterance")
        sequence = [BEGIN, *utterance, END]
        samples.append(sequence + [PAD] * (MAX_LENGTH + 2 - len(sequence)))
    return torch.tensor(samples, dtype=torch.long, device=device)


class Speaker(nn.Module):
    """The learned sensory representation conditions a newly initialized byte decoder."""

    def __init__(self) -> None:
        super().__init__()
        self.perception = nn.Sequential(nn.Linear(FRAME_SIZE, 96), nn.SiLU(), nn.Linear(96, 96))
        self.context = nn.GRU(96, 112, batch_first=True)
        self.characters = nn.Embedding(PAD + 1, 48, padding_idx=PAD)
        self.expression = nn.GRU(48 + 112, 112, batch_first=True)
        self.voice = nn.Linear(112, END + 1)

    def belief(self, encounters: Tensor) -> Tensor:
        _, hidden = self.context(self.perception(encounters))
        return hidden

    def forward(self, encounters: Tensor, bytes_so_far: Tensor) -> Tensor:
        context = self.belief(encounters)
        state = context[0, :, None].expand(-1, bytes_so_far.size(1), -1)
        values, _ = self.expression(torch.cat((self.characters(bytes_so_far), state), dim=-1), context)
        return self.voice(values)

    def utter(self, encounters: Tensor, *, sample: bool = False) -> tuple[list[bytes], Tensor]:
        context = self.belief(encounters)
        B = encounters.size(0)
        hidden, form = context, context[0, :, None]
        previous = torch.full((B, 1), BEGIN, device=encounters.device, dtype=torch.long)
        output = torch.full((B, MAX_LENGTH), END, device=encounters.device, dtype=torch.long)
        total = torch.zeros(B, device=encounters.device)
        active = torch.ones(B, device=encounters.device, dtype=torch.bool)
        for i in range(MAX_LENGTH):
            value, hidden = self.expression(torch.cat((self.characters(previous), form), dim=-1), hidden)
            logp = self.voice(value[:, 0]).log_softmax(-1)
            action = torch.multinomial(logp.exp(), 1).squeeze(-1) if sample else logp.argmax(-1)
            total = total + active * logp.gather(-1, action[:, None]).squeeze(-1)
            output[:, i] = torch.where(active, action, END)
            active = active & (action != END)
            previous = action[:, None]
            if not active.any():
                break
        lines = []
        for line in output.tolist():
            first_end = line.index(END) if END in line else len(line)
            lines.append(bytes(line[:first_end]))
        return lines, total

    def listening_loss(self, encounters: Tensor, observed: Tensor) -> Tensor:
        spoken = self(encounters, observed[:, :-1])
        expected = observed[:, 1:]
        return F.cross_entropy(spoken.flatten(0, 1), expected.flatten(), ignore_index=PAD)
