"""A private observer session around the same policy and physics used for training."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from hearth.embodied.__main__ import freeze
from hearth.embodied.model import muscle_drives
from hearth.embodied.world import BODY_END, FRAME_SIZE, HEARING_END, LIGHT_END, LIGHT_CHANNELS, RAYS, Conditions, Workshop
from hearth.english.__main__ import load_speaker
from hearth.english.air import CaregiverEar, SoundLink
from hearth.english.anticipation import load_anticipation
from hearth.english.caregiver import CaregiverModel, ModelCaregiverBench
from hearth.english.converse import TextMotor, load_conversation
from hearth.english.ear import AuditoryWorld, CaregiverVoice, load_auditory
from hearth.english.interaction import Body
from hearth.english.inventory import AudibleInventoryBench, InventoryBench, SIZES
from hearth.english.inventory_audio import load_audible_inventory
from hearth.english.inventory_caregiver import LunaInventoryBench
from hearth.english.inventory_training import load_inventory
from hearth.english.listen import ListeningWorld, load_listener
from hearth.english.mara import MaraBench, MaraCaregiver
from hearth.english.reference import ReferenceBench
from hearth.english.reference_voice import AudibleReferenceBench, load_auditory_reference
from hearth.english.report_voice import AudibleReportingBench, load_auditory_reporter
from hearth.english.reporting import ReportingBench, load_reporting
from hearth.english.voice import load_voice, pcm
from hearth.english.world import EnglishWorkshop


ACCESS = ("Shared view", "Only Ember can see the fault", "Only the caregiver can see the fault",
          "The caregiver needs a location", "The caregiver needs a diagnosis")
EFFECT = ("leaking", "jammed")
FREQUENCIES = (260, 330, 420, 530)
CUE_CONDITIONS = {"original": {}, "muted": {"quiet": True}, "word": {"word_swap": True},
                  "lamp": {"light_swap": True}, "both": {"word_swap": True, "light_swap": True}}


class Session:
    def __init__(self, checkpoint_path: Path, seed: int, access: str, life: int | None) -> None:
        self.device = torch.device("cpu")
        self.model, checkpoint = freeze(checkpoint_path, self.device)
        self.title = checkpoint_path.parent.name
        self.trained_frames = checkpoint["frames"]
        if life is None:
            world = Workshop(1, seed, checkpoint["workshop"]["language"])
            world.configure(Conditions(access=access, spacing=0.87, held_pair=True, timeout=60), opening=True)
            self.initial = world.snapshot()
            self.initial_memory = self.model.start(1)
            self.initial_drives = torch.full((1, 5), -1, device=self.device, dtype=torch.long)
            self.origin = f"Fresh workshop · seed {seed}"
        else:
            data = checkpoint["workshop"]
            arrays = data["arrays"]
            if not 0 <= life < len(arrays["jaw"]):
                raise ValueError("Saved life index is outside this checkpoint")
            self.initial = {
                **data,
                "arrays": {
                    name: value if name in {"lexicon", "offsets"} else value[life:life + 1]
                    for name, value in arrays.items()
                },
            }
            self.initial_memory = tuple(layer[:, life:life + 1] for layer in checkpoint["memory"])
            self.initial_drives = checkpoint["previous"][life:life + 1]
            self.origin = f"Continued saved workshop · life {life}"
        self.revision = 0
        self.restart()

    def restart(self) -> None:
        self.world = Workshop.restore(self.initial)
        self.memory = tuple(layer.clone() for layer in self.initial_memory)
        self.drives = self.initial_drives.clone()
        self.senses = self.world.observe()
        self.tallies = {"repairs": 0, "timeouts": 0}
        self.events: list[dict] = []
        self.revision += 1
        self._event("work", ACCESS[self.world.access[0]])

    def _event(self, kind: str, text: str) -> None:
        self.events.append({"tick": self.world.clock, "kind": kind, "text": text})
        self.events = self.events[-28:]

    @torch.inference_mode()
    def step(self) -> None:
        world = self.world
        job = int(world.job[0])
        report_count = int(world.received[0])
        logits, _, _, self.memory = self.model(
            torch.as_tensor(self.senses, device=self.device)[None], self.drives[None], self.memory,
        )
        self.drives = muscle_drives(logits[0].argmax(-1))
        self.senses, _, audit = world.step(self.drives.cpu().numpy())
        if world.done[0]:
            if audit["finished"][0]:
                self.tallies["repairs"] += 1
                self._event("repair", "Canister repaired")
            else:
                self.tallies["timeouts"] += 1
                self._event("timeout", "Repair window ended")
        if world.job[0] != job:
            self._event("work", ACCESS[world.access[0]])
        elif world.received[0] > report_count:
            part = "red" if world.colors[0, world.partner_site[0]] == 0 else "blue"
            self._event("report", f"Caregiver responds to Ember’s report and goes to the {part} canister")
        if world.pump_contact[0]:
            self._event("body", "Replenishment made contact")
        self.revision += 1

    def frame(self) -> dict:
        world = self.world
        site, fault = int(world.fault_site[0]), int(world.fault[0])
        light = self.senses[0, :LIGHT_END].reshape(RAYS, LIGHT_CHANNELS)
        canisters = [
            {
                "position": float(world.centers[0, index]),
                "color": "red" if world.colors[0, index] == 0 else "blue",
                "effect": EFFECT[fault] if index == site and world.active[0] else None,
                "marked": bool(world.marked[0, index]),
            }
            for index in range(world.centers.shape[1])
        ]
        return {
            "revision": self.revision,
            "tick": world.clock,
            "job": int(world.job[0]),
            "age": int(world.age[0]),
            "access": ACCESS[world.access[0]],
            "active": bool(world.active[0]),
            "canisters": canisters,
            "caregiver": {
                "position": float(world.partner_x[0]), "target": int(world.partner_site[0]),
                "tool": int(world.tool[0]),
            },
            "ember": {
                "feet": world.feet[0].tolist(), "pads": world.pad[0].tolist(), "jaw": float(world.jaw[0]),
                "load": float(world.load[0]), "sensation": float(world.sensation[0]),
                "drive": self.drives[0].tolist(),
            },
            "camera": light.tolist(),
            "heard": self.senses[0, BODY_END:HEARING_END].tolist(),
            "sounds": self.senses[0, HEARING_END:FRAME_SIZE].tolist(),
            "voice": {
                "caregiver": _frequency(world.other_voice[0]), "ember": _frequency(world.own_voice[0]),
            },
            "observer": {
                "reserve": float(world.reserve[0]), "work": float(world.work[0]),
                "supply": float(world.dispenser_x[0]) if world.conditions.manual_supply else None,
                "inContact": bool(world.pump_contact[0]),
            },
            "tallies": dict(self.tallies),
            "events": self.events[:],
        }

    def info(self) -> dict:
        return {"checkpoint": self.title, "origin": self.origin, "trainingFrames": self.trained_frames}


def _frequency(bands: np.ndarray) -> int | None:
    return FREQUENCIES[int(np.argmax(bands))] if bands.any() else None


class EnglishSession(Session):
    def __init__(self, speaker_path: Path, seed: int, access: str, listener: Path | None = None) -> None:
        self.device = torch.device("cpu")
        self.speaker, trained = load_speaker(speaker_path, self.device)
        self.model, checkpoint = freeze(Path(trained["motor_checkpoint"]), self.device)
        self.use_listener = listener is not None
        if listener is not None:
            self.model = load_listener(listener, self.device)
        self.title = speaker_path.parent.name
        self.trained_frames = checkpoint["frames"]
        self.origin = f"English workshop · seed {seed}"
        self.seed = seed
        self.access = access
        self.revision = 0
        self.restart()

    def restart(self) -> None:
        world_type = ListeningWorld if self.use_listener else EnglishWorkshop
        self.world = world_type(1, self.seed, access=self.access)
        self.body = Body(self.model, self.world, self.device)
        self.senses = self.body.view
        self.drives = self.body.motor
        self._begin()

    def _begin(self) -> None:
        self.messages = {"caregiver": None, "ember": None}
        self.tallies = {"repairs": 0, "timeouts": 0}
        self.events = []
        self.in_contact = False
        self.revision += 1
        self._event("work", ACCESS[self.world.access[0]])
        if self.world.delivered[0] is not None:
            self._spoken("caregiver", self.world.delivered[0].content)

    def _move(self) -> tuple[bytes, dict]:
        emitted = b""
        if self.world.clock % 9 == 5:
            lines, _ = self.speaker.utter(torch.as_tensor(self.body.recent()[..., :FRAME_SIZE], device=self.device))
            self.world.receive_from_ember(lines)
            emitted = lines[0]
        _, audit = self.body.step()
        self.drives, self.senses = self.body.motor, self.body.view
        return emitted, audit

    @torch.inference_mode()
    def step(self) -> None:
        world = self.world
        job = int(world.job[0])
        emitted, audit = self._move()
        if emitted:
            self._spoken("ember", emitted)
        if world.delivered[0] is not None:
            self._spoken("caregiver", world.delivered[0].content)
        if world.done[0]:
            if audit["finished"][0]:
                self.tallies["repairs"] += 1
                self._event("repair", "Canister repaired")
            else:
                self.tallies["timeouts"] += 1
                self._event("timeout", "Repair window ended")
        if world.job[0] != job:
            self._event("work", ACCESS[world.access[0]])
        if world.pump_contact[0] and not self.in_contact:
            self._event("body", "Replenishment port made contact" if world.conditions.manual_supply
                        else "Replenishment made contact")
        self.in_contact = bool(world.pump_contact[0])
        self.revision += 1

    def _spoken(self, source: str, content: bytes) -> None:
        text = content.decode("utf-8", errors="replace")
        self.messages[source] = {"tick": self.world.clock, "text": text}
        self._event("speech", f"{source.capitalize()} · {text}")

    def frame(self) -> dict:
        return {**super().frame(), "messages": dict(self.messages)}


class ConversationSession(EnglishSession):
    def __init__(self, checkpoint_path: Path, seed: int, access: str, voice_path: Path | None = None,
                 ear: CaregiverEar | None = None, caregiver_voice: CaregiverVoice | None = None) -> None:
        self.device = torch.device("cpu")
        loader = load_auditory if caregiver_voice else load_conversation
        self.model, checkpoint = loader(checkpoint_path, self.device)
        self.title = checkpoint_path.parent.name
        self.trained_frames = checkpoint["ticks"]
        self.manual_supply = checkpoint.get("manual_supply", False)
        self.voice = load_voice(voice_path, self.device) if voice_path else None
        self.ear = ear
        self.caregiver_voice = caregiver_voice
        self.origin = f"English workshop · seed {seed}"
        self.seed, self.access = seed, access
        self.revision = 0
        self.restart()

    def restart(self) -> None:
        options = {"access": self.access, "hold": False, "manual_supply": self.manual_supply}
        self.world = (AuditoryWorld(1, self.seed, caregiver=self.caregiver_voice, **options)
                      if self.caregiver_voice else ListeningWorld(1, self.seed, **options))
        self.sound_link = SoundLink(self.voice, self.ear.hear, self.world) if self.ear and self.voice else None
        self.text_motor = TextMotor(self.model.writer, self.world, self.device,
                                    self.sound_link.send if self.sound_link else None)
        self._start_body()

    def _start_body(self) -> None:
        self.senses = self.world.observe()
        self.drives = torch.full((1, 5), -1, dtype=torch.long, device=self.device)
        self.memory = self.model.start(1)
        self.waveforms: dict[int, bytes] = {}
        self._begin()

    def _move(self) -> tuple[bytes, dict]:
        logits, _, _, self.memory = self.model(
            torch.as_tensor(self.senses, device=self.device)[None], self.drives[None], self.memory,
        )
        self.drives = muscle_drives(logits[0].argmax(-1))
        if self.text_motor is None:
            self.senses, _, audit = self.world.step(self.drives.cpu().numpy())
            emitted = b""
        else:
            self.senses, _, audit = self.text_motor.advance(self.drives)
            emitted = self.text_motor.emitted[0]
        old_tick = self.world.clock - 2048
        self.waveforms.pop(2 * old_tick, None)
        self.waveforms.pop(2 * old_tick + 1, None)
        return emitted, audit

    def _spoken(self, source: str, content: bytes) -> None:
        super()._spoken(source, content)
        if self.voice is not None and source == "ember":
            clip = self.sound_link.last_emitted[0] if self.sound_link else pcm(self.voice.express([content])[0])
        elif self.caregiver_voice is not None and source == "caregiver" and 0 in self.world.recorded:
            clip = self.world.recorded[0]
        else:
            return
        sound_id = 2 * self.world.clock + int(source == "caregiver")
        self.waveforms[sound_id] = clip
        self.messages[source]["audio"] = sound_id

    def info(self) -> dict:
        return {**super().info(), "learnedVoice": self.voice is not None, "caregiverHearsAudio": self.ear is not None,
                "emberHearsAudio": self.caregiver_voice is not None}


class ReferenceSession(ConversationSession):
    def __init__(self, checkpoint_path: Path, seed: int, access: str, *, reporting: bool = False,
                 voice_path: Path | None = None, ear: CaregiverEar | None = None,
                 caregiver_voice: CaregiverVoice | None = None,
                 llm_caregiver: CaregiverModel | MaraCaregiver | None = None,
                 inventory: bool = False) -> None:
        self.device = torch.device("cpu")
        if inventory:
            loader = load_audible_inventory if caregiver_voice else load_inventory
        elif reporting:
            loader = load_auditory_reporter if caregiver_voice else load_reporting
        else:
            loader = load_auditory_reference if caregiver_voice else load_anticipation
        self.model, checkpoint = loader(checkpoint_path, self.device)
        self.title = checkpoint_path.parent.name
        self.trained_frames = checkpoint["ticks"]
        self.origin = f"{'Four-fitting rack' if inventory else 'Pointing bench'} · seed {seed}"
        self.question_rate = checkpoint.get("question_rate", 0.84 if inventory else 0.0)
        self.manual_supply = checkpoint.get("manual_supply", False)
        self.reporting, self.caregiver_voice = reporting or inventory, caregiver_voice
        self.inventory = inventory
        self.cue = "original"
        self.voice = load_voice(voice_path, self.device) if voice_path else None
        self.ear = ear
        self.llm_caregiver = llm_caregiver
        self.seed, self.access, self.revision = seed, access, 0
        self.restart()

    def restart(self) -> None:
        self.text_motor, self.sound_link = None, None
        if self.reporting:
            options = {"access": self.access, "question_rate": self.question_rate, "manual_supply": self.manual_supply}
            if self.llm_caregiver:
                bench = LunaInventoryBench if self.inventory else ModelCaregiverBench
                if isinstance(self.llm_caregiver, MaraCaregiver):
                    bench = MaraBench
                self.world = bench(1, self.seed, caregiver=self.caregiver_voice, decision_model=self.llm_caregiver,
                                   **options)
            elif self.caregiver_voice:
                bench = AudibleInventoryBench if self.inventory else AudibleReportingBench
                self.world = bench(1, self.seed, caregiver=self.caregiver_voice, **options)
            else:
                bench = InventoryBench if self.inventory else ReportingBench
                self.world = bench(1, self.seed, **options)
            if self.ear and self.voice:
                self.sound_link = SoundLink(self.voice, self.ear.hear, self.world)
            self.text_motor = TextMotor(self.model.writer, self.world, self.device,
                                        self.sound_link.send if self.sound_link else None)
        elif self.caregiver_voice:
            self.world = AudibleReferenceBench(1, self.seed, caregiver=self.caregiver_voice,
                                               **CUE_CONDITIONS[self.cue])
        else:
            self.world = ReferenceBench(1, self.seed, **CUE_CONDITIONS[self.cue])
        self._start_body()

    def change_cue(self, cue: str) -> None:
        self.cue = cue
        self.restart()

    def _spoken(self, source: str, content: bytes) -> None:
        if source != "caregiver" or not self.world.quiet:
            super()._spoken(source, content)

    def info(self) -> dict:
        return {**super().info(), "cue": None if self.reporting else self.cue,
                "caregiverModel": self.llm_caregiver.model if self.llm_caregiver else None,
                "caregiverName": self.llm_caregiver.name if isinstance(self.llm_caregiver, MaraCaregiver) else None}

    @torch.inference_mode()
    def frame(self) -> dict:
        frame = super().frame()
        if self.inventory:
            for i, fitting in enumerate(frame["canisters"]):
                fitting["size"] = SIZES[self.world.sizes[0, i]]
        else:
            frame["caregiver"]["lamp"] = (float(self.world.lamp[0])
                                           if self.world.active[0] and self.world.connected[0] < 0 else None)
        frame["observer"]["hose"] = int(self.world.connected[0])
        if self.llm_caregiver:
            frame["observer"]["caregiverError"] = self.world.errors[0]
            frame["observer"]["caregiverHeard"] = self.world.latest[0]
        if isinstance(self.world, MaraBench):
            frame["observer"]["caregiverGoal"] = self.world.goals[0]
            frame["observer"]["caregiverActivity"] = self.world.activities[0] if self.world.active[0] else ""
            frame["caregiver"]["openCover"] = int(self.world.partner_site[0]) if self.world._open_covers()[0] else None
        imagined = self.model.imagine(torch.as_tensor(self.senses, device=self.device))
        frame["anticipatedCamera"] = imagined.reshape(RAYS, LIGHT_CHANNELS).tolist()
        return frame
