"""Open a playable recording of the fresh learner following Mara's sound."""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path

import numpy as np
import torch

from hearth.embodied.model import muscle_drives
from hearth.embodied.world import FRAME_SIZE, LIGHT_CHANNELS, RAYS
from hearth.english.air import CaregiverEar, SoundLink
from hearth.english.ear import BANDS, TIME, CaregiverVoice
from hearth.english.experience import load_experience
from hearth.english.experience_data import HISTORY
from hearth.english.experience_motor import load_motor
from hearth.english.experience_trials import GuidedLife
from hearth.english.inventory import SIZES
from hearth.english.mara import MaraBench, MaraCaregiver
from hearth.english.voice import load_voice
from .__main__ import recording
from .session import ConversationSession, EnglishSession


class GuidedRecording(EnglishSession):
    def __init__(self, life: GuidedLife, steps: int, speech: bytes, waveform: bytes, seed: int) -> None:
        self.life = life
        self.world = life.world
        self.senses, self.drives = life.senses, life.drives
        self.title = "Fresh Ember"
        self.origin = f"Guided rack · seed {seed}"
        self.trained_frames = steps
        self.revision = 0
        self._begin()
        self._spoken("caregiver", speech)
        self.waveforms = {1: waveform}
        self.messages["caregiver"]["audio"] = 1

    def _move(self) -> tuple[bytes, dict]:
        audit = self.life.step()
        self.senses, self.drives = self.life.senses, self.life.drives
        return b"", audit

    def frame(self) -> dict:
        frame = super().frame()
        for i, fitting in enumerate(frame["canisters"]):
            fitting["size"] = SIZES[self.world.sizes[0, i]]
        frame["observer"]["hose"] = int(self.world.connected[0])
        frame["anticipatedCamera"] = self.life.anticipated_light().reshape(RAYS, LIGHT_CHANNELS).tolist()
        return frame

    def info(self) -> dict:
        return {**super().info(), "emberHearsAudio": True, "caregiverName": "Mara"}


class ReportingRecording(ConversationSession):
    """Give the speaker one opportunity to report, then let the repair play out."""

    def __init__(self, model, body, steps: int, seed: int, voice, ear: CaregiverEar,
                 caregiver_voice: CaregiverVoice, mara: MaraCaregiver) -> None:
        self.model, self.motor = model, body
        self.voice, self.ear, self.caregiver_voice = voice, ear, caregiver_voice
        self.world = MaraBench(1, seed, access="ember", caregiver=caregiver_voice, decision_model=mara)
        self.sound_link = SoundLink(voice, ear.hear, self.world)
        self.memory = body.start(1)
        self.drives = torch.full((1, 5), -1, dtype=torch.long)
        self.senses = self.world.observe()
        self.recent = deque([self.senses[0, :FRAME_SIZE].copy()], maxlen=HISTORY)
        self.waveforms = {}
        self.title, self.origin = "Fresh Ember", f"Spoken report trial · seed {seed}"
        self.trained_frames = steps
        self.revision = 0
        self._begin()

    def _move(self) -> tuple[bytes, dict]:
        emitted = b""
        if self.world.clock == HISTORY - 1:
            physical = torch.from_numpy(np.stack(self.recent)[None])
            memory, mask = self.model.remember(physical, physical.new_zeros((1, TIME * BANDS)))
            emitted = self.model.write(memory, mask)[0]
            if emitted:
                self.sound_link.send([emitted])
        latest = torch.from_numpy(self.senses[:, :FRAME_SIZE])
        scores, _, _, self.memory = self.motor(latest[None], self.drives[None], self.memory)
        self.drives = muscle_drives(scores[0].argmax(-1))
        self.senses, _, audit = self.world.step(self.drives.numpy())
        self.recent.append(self.senses[0, :FRAME_SIZE].copy())
        return emitted, audit

    def frame(self) -> dict:
        frame = super().frame()
        for i, fitting in enumerate(frame["canisters"]):
            fitting["size"] = SIZES[self.world.sizes[0, i]]
        frame["observer"].update(hose=int(self.world.connected[0]), caregiverGoal=self.world.goals[0],
                                 caregiverActivity=self.world.activities[0], caregiverError=self.world.errors[0],
                                 caregiverHeard=self.world.latest[0])
        return frame

    def info(self) -> dict:
        return {**super().info(), "caregiverName": "Mara", "caregiverModel": self.world.decision_model.model}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--episodes", type=Path, help="Replay a caregiver recording while Ember grips a fitting")
    mode.add_argument("--report", type=Path, help="Test Ember's spoken report with this learned voice checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--body", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--row", type=int, default=0)
    parser.add_argument("--seed", type=int, default=676123)
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--runtime", type=Path, default=Path("runs/hearth-audio-runtime"))
    parser.add_argument("--key", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device("cpu")
    model, _ = load_experience(args.checkpoint, device)
    body, steps = load_motor(args.body, device)
    teacher = CaregiverVoice(args.teacher_voice)
    if args.report:
        ear = CaregiverEar(args.runtime / "whisper-cli", args.runtime / "ggml-base.en.bin")
        session = ReportingRecording(model, body, steps, args.seed, load_voice(args.report, device), ear,
                                     teacher, MaraCaregiver(key_file=args.key))
    else:
        with np.load(args.episodes) as data:
            if not 0 <= args.row < len(data["said"]):
                parser.error("Choose a row from the recorded encounters")
            row = slice(args.row, args.row + 1)
            speech = bytes(data["said"][args.row])
            life = GuidedLife(model, body, torch.as_tensor(data["sound"][row], device=device), data["traits"][row], args.seed)
        waveform, _ = teacher.report(speech)
        session = GuidedRecording(life, steps, speech, waveform, args.seed)
    # Stop the recording as soon as the first job resolves.
    recording(session, args.out, int(session.world.deadline[0]), until=lambda: any(session.tallies.values()))


if __name__ == "__main__":
    main()
