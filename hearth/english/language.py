"""Train Ember's general English from raw bytes and randomly initialized weights."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Shape:
    context: int = 384
    width: int = 512
    depth: int = 10
    heads: int = 8


class Block(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.attention_norm = nn.LayerNorm(width)
        self.feed_norm = nn.LayerNorm(width)
        self.query_key_value = nn.Linear(width, 3 * width, bias=False)
        self.mix = nn.Linear(width, width, bias=False)
        self.feed = nn.Sequential(nn.Linear(width, 4 * width, bias=False), nn.GELU(approximate="tanh"),
                                  nn.Linear(4 * width, width, bias=False))

    def forward(self, hidden: Tensor) -> Tensor:
        batch, length, width = hidden.shape
        stacked = self.query_key_value(self.attention_norm(hidden))
        query, key, value = stacked.reshape(batch, length, 3, self.heads, width // self.heads).permute(2, 0, 3, 1, 4).unbind()
        read = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        hidden = hidden + self.mix(read.transpose(1, 2).reshape(batch, length, width))
        return hidden + self.feed(self.feed_norm(hidden))


class Language(nn.Module):
    def __init__(self, shape: Shape):
        super().__init__()
        self.shape = shape
        self.byte = nn.Embedding(256, shape.width)
        self.position = nn.Parameter(torch.empty(shape.context, shape.width))
        self.layers = nn.Sequential(*(Block(shape.width, shape.heads) for _ in range(shape.depth)))
        self.readout = nn.LayerNorm(shape.width)
        nn.init.normal_(self.position, std=0.02)
        for layer in self.modules():
            if isinstance(layer, (nn.Embedding, nn.Linear)):
                nn.init.normal_(layer.weight, std=0.02)

    def forward(self, raw: Tensor, perception: Tensor | None = None) -> Tensor:
        words = self.byte(raw)
        visual = 0 if perception is None else perception.size(1)
        combined = words if perception is None else torch.cat((perception, words), dim=1)
        hidden = combined + self.position[:combined.size(1)]
        return F.linear(self.readout(self.layers(hidden)[:, visual:]), self.byte.weight)

    @torch.inference_mode()
    def continue_writing(self, prompt: str, length: int, device: torch.device) -> str:
        prefix = list(prompt.encode()) or [10]
        emitted = bytearray()
        for _ in range(length):
            context = torch.tensor([prefix[-self.shape.context:]], device=device)
            last = self(context)[0, -1]
            scores, bytes_ = last.topk(24)
            byte = bytes_[torch.multinomial((scores / 0.75).softmax(-1), 1)].item()
            prefix.append(byte)
            emitted.append(byte)
            if emitted.endswith(b"\n\n") or emitted.endswith(b"\nPartner:"):
                break
        return emitted.decode("utf-8", errors="replace").split("\nPartner:")[0].strip()


class ByteSource:
    def __init__(self, path: Path, context: int):
        self.data = np.memmap(path, dtype=np.uint8, mode="r")
        if len(self.data) <= context:
            raise ValueError(f"Too little material in {path}")
        self.offsets = np.arange(context + 1)

    def sample(self, amount: int, random: np.random.Generator, device: torch.device) -> Tensor:
        start = random.integers(0, len(self.data) - len(self.offsets), size=amount)
        return torch.from_numpy(self.data[start[:, None] + self.offsets].astype(np.int64)).to(device)


def loss(model: Language, context: Tensor) -> Tensor:
    logits = model(context[:, :-1])
    return F.cross_entropy(logits.flatten(0, 1), context[:, 1:].reshape(-1))


@torch.inference_mode()
def validation(model, sources, device, amount: int) -> dict:
    random = np.random.default_rng(331017)
    model.eval()
    result = {key: sum(loss(model, source.sample(amount, random, device)).item() for _ in range(8)) / (8 * math.log(2))
              for key, source in sources.items()}
    model.train()
    return result


def train(args):
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    if args.width % args.heads:
        raise ValueError("The width must be divisible by the number of attention heads")
    device = torch.device(args.device)
    shape = Shape(args.context, args.width, args.depth, args.heads)
    random = np.random.default_rng(args.seed)
    train = {source: ByteSource(args.corpus / f"{source}-train.bytes", shape.context)
             for source in ("reading", "conversation")}
    held = {source: ByteSource(args.corpus / f"{source}-held_out.bytes", shape.context) for source in train}
    model = Language(shape).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, betas=(0.9, 0.95),
                                  weight_decay=0.10, fused=device.type == "cuda")
    completed = 0
    previous_bytes = 0
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out / "language.pt"
    if args.resume:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        if saved["shape"] != vars(shape):
            raise ValueError("Resume with the original model shape")
        model.load_state_dict(saved["weights"])
        optimizer.load_state_dict(saved["optimizer"])
        random.bit_generator.state = saved["random"]
        completed = saved["updates"]
        previous_bytes = saved["training_bytes"]
        del saved

    def save(update):
        path = checkpoint.with_suffix(".tmp")
        torch.save({"format": "ember-general-byte-v1", "shape": vars(shape), "weights": model.state_dict(),
                    "optimizer": optimizer.state_dict(), "random": random.bit_generator.state, "updates": update,
                    "training_bytes": previous_bytes + (update - completed) * args.batch * shape.context,
                    "batch": args.batch}, path)
        path.replace(checkpoint)

    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        first = validation(model, held, device, min(8, args.batch))
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters, starting held-out bits per byte {first}", flush=True)
    start = monotonic()
    running_loss = 0.0
    observed = 0
    for step in range(completed + 1, args.steps + 1):
        batch = train["conversation" if random.random() < 0.18 else "reading"].sample(args.batch, random, device)
        progress = min(step / args.decay_at, 1)
        lr = args.learning_rate * min(step / 300, 1) * (0.20 + 0.80 * (1 + math.cos(math.pi * progress)) / 2)
        for group in optimizer.param_groups:
            group["lr"] = lr
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            objective = loss(model, batch)
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        running_loss += objective.detach().item()
        observed += 1
        if step % 100 == 0:
            throughput = (step - completed) * args.batch * shape.context / (monotonic() - start)
            print(f"{step} updates, training {running_loss/(observed*math.log(2)):.3f} bits/byte, {throughput:,.0f} bytes/s",
                  flush=True)
            running_loss, observed = 0.0, 0
        if step % args.checkpoint_every == 0 or step == args.steps:
            save(step)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                measured = validation(model, held, device, min(8, args.batch))
            print(f"{step} held-out bits per byte {measured}", flush=True)
            with (args.out / "learning.jsonl").open("a") as records:
                records.write(json.dumps({"updates": step, "bits_per_byte": measured}) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--context", type=int, default=384)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--depth", type=int, default=10)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument("--decay-at", type=int, default=24000)
    parser.add_argument("--learning-rate", type=float, default=0.00050)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=7124055)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.batch, args.context, args.width, args.depth, args.heads, args.checkpoint_every,
           args.decay_at, args.learning_rate) <= 0:
        parser.error("Training counts and model dimensions must be positive")
    train(args)


if __name__ == "__main__":
    main()
