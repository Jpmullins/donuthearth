"""Associate the caregiver's audible expressions with impressions learned through text."""

from __future__ import annotations

import argparse
from functools import lru_cache, partial
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .converse import Conversation, evaluate, load_conversation
from .listen import WIDTH, ListeningWorld
from .speak import TalkingBody, hear_caregiver
from .voice import analyze


TIME, BANDS = 48, 48


def auditory_encoder() -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(BANDS, 96, 5, stride=2, padding=2), nn.GELU(),
        nn.Conv1d(96, 96, 5, stride=2, padding=2), nn.GELU(), nn.Flatten(),
        nn.Linear(96 * 12, 192), nn.LayerNorm(192), nn.GELU(), nn.Linear(192, 80),
    )


def auditory_impression(encoder: nn.Module, samples: Tensor) -> Tensor:
    flat = samples.reshape(-1, TIME, BANDS).transpose(1, 2)
    heard = encoder(flat).reshape(*samples.shape[:-1], 80)
    return heard * samples.ne(0).any(-1, keepdim=True)


class CaregiverVoice:
    def __init__(self, synthesizer: str, speed: int = 159) -> None:
        self.synthesizer, self.speed = synthesizer, speed

    @lru_cache(maxsize=128)
    def report(self, content: bytes) -> tuple[bytes, np.ndarray]:
        waveform = hear_caregiver(self.synthesizer, content, self.speed)
        sound, _ = analyze(waveform)
        sample = F.adaptive_avg_pool2d(sound[None, None], (TIME, BANDS))[0, 0]
        return waveform, sample.reshape(-1).numpy()


class AuditoryWorld(ListeningWorld):
    def __init__(self, count: int, seed: int, *, caregiver: CaregiverVoice, **conditions) -> None:
        self.caregiver_voice = caregiver
        self.audible = np.zeros((count, TIME * BANDS), dtype=np.float32)
        self.recorded: dict[int, bytes] = {}
        super().__init__(count, seed, **conditions)

    def _partner_speech(self) -> None:
        super()._partner_speech()
        self.recorded = {}
        if not self.quiet:
            for i, heard in enumerate(self.delivered):
                if heard is not None:
                    self.recorded[i], self.audible[i] = self.caregiver_voice.report(heard.content)
        self.audible[self.clock - self.hearing_time > 23] = 0

    def observe(self) -> np.ndarray:
        # At deployment the text buffer belongs to the caregiver. Ember receives waves only.
        return np.concatenate((self.physical_view(), self.audible), axis=1)


class AuditoryConversation(Conversation):
    def __init__(self) -> None:
        super().__init__()
        self.ear = auditory_encoder()

    def hearing_context(self, samples: Tensor) -> Tensor:
        return auditory_impression(self.ear, samples)


def load_auditory(path: Path, device: torch.device) -> tuple[AuditoryConversation, dict]:
    trained = torch.load(path, map_location="cpu", weights_only=True)
    if trained.get("format") != "hearth-auditory-v1":
        raise ValueError("Expected an auditory conversation checkpoint")
    model = AuditoryConversation().to(device)
    model.load_state_dict(trained["weights"])
    return model.eval(), trained


@torch.no_grad()
def observe(actor: Conversation, waves: list[CaregiverVoice], device: torch.device, seed: int) -> tuple[Tensor, Tensor]:
    world = ListeningWorld(96, seed, hold=False, access="mixed")
    body = TalkingBody(actor, world, device)
    content = set()
    for _ in range(160):
        body.step()
        content.update(event.content for event in world.delivered if event is not None)
    samples = []
    impressions = []
    for sentence in sorted(content):
        raw = np.zeros((1, WIDTH), dtype=np.uint8)
        raw[0, :len(sentence)] = np.frombuffer(sentence, dtype=np.uint8)
        expected = actor.hearing_context(torch.from_numpy(raw).to(device))[0]
        for speaker in waves:
            samples.append(speaker.report(sentence)[1])
            impressions.append(expected)
    return torch.as_tensor(np.stack(samples), device=device), torch.stack(impressions)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conversation", type=Path, default=Path("runs/english-supply-curriculum/ember.pt"))
    parser.add_argument("--teacher-voice", default=shutil.which("espeak-ng"))
    parser.add_argument("--out", type=Path, default=Path("runs/english-auditory"))
    parser.add_argument("--steps", type=int, default=850)
    parser.add_argument("--worlds", type=int, default=160)
    parser.add_argument("--seed", type=int, default=85371)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not args.teacher_voice or min(args.steps, args.worlds) <= 0:
        parser.error("Supply eSpeak NG for the caregiver and positive training counts")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    actor, checkpoint = load_conversation(args.conversation, device)
    voice = CaregiverVoice(args.teacher_voice)
    alternatives = [voice, CaregiverVoice(args.teacher_voice, 147), CaregiverVoice(args.teacher_voice, 173)]
    heard, expected = observe(actor, alternatives, device, args.seed)
    learner = AuditoryConversation().to(device)
    learner.load_state_dict(actor.state_dict(), strict=False)
    frozen = learner.requires_grad_(False)
    frozen.ear.requires_grad_(True)
    optim = torch.optim.AdamW(frozen.ear.parameters(), lr=0.0015)
    history = []
    for step in range(args.steps):
        ids = torch.randint(len(heard), (32,), device=device)
        raw = heard[ids]
        raw = raw + torch.randn_like(raw) * 0.025
        inferred = learner.hearing_context(raw)
        loss = F.mse_loss(inferred, expected[ids])
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        if step == 0 or (step + 1) % 150 == 0 or step + 1 == args.steps:
            history.append(float(loss.detach()))
            print(f"{step + 1:4} listening updates  error {loss.item():.5f}", flush=True)
    mode = checkpoint.get("manual_supply", False)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"format": "hearth-auditory-v1", "weights": learner.state_dict(), "manual_supply": mode,
                "ticks": checkpoint["ticks"], "ear_updates": args.steps}, args.out / "ember.pt")
    learner.eval()
    familiar = evaluate(learner, args.worlds, 322019, jobs=1, manual_supply=mode,
                        workshop=partial(AuditoryWorld, caregiver=voice))
    changed = evaluate(learner, args.worlds, 322019, jobs=1, manual_supply=mode, controls=False,
                       workshop=partial(AuditoryWorld, caregiver=CaregiverVoice(args.teacher_voice, 166)))
    familiar["caregiver_audio_blocked"] = familiar.pop("caregiver_text_blocked")
    report = {"trained_on_recordings": len(heard), "loss": history, "familiar_speech": familiar,
              "unheard_tempo": changed}
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print((args.out / "metrics.json").resolve())


if __name__ == "__main__":
    main()
