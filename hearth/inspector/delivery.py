"""Inspect a live handover exercise with a learned body, listener, and voice."""

from __future__ import annotations

import argparse
from ipaddress import IPv4Address
import json
from pathlib import Path

import numpy as np
import torch

from hearth.embodied.world import RAYS
from hearth.english.air import CaregiverEar
from hearth.english.delivery_body import load_carry_body
from hearth.english.delivery_control import DeliveryControl
from hearth.english.delivery_dialogue import SPOOL_COLORS, TRAY_COLORS
from hearth.english.delivery_mind import DELIVER, PICK, PLACE, load_delivery_mind
from hearth.english.delivery_training import load_writer
from hearth.english.delivery_world import DeliveryCaregiver, DeliveryRack
from hearth.english.ear import CaregiverVoice
from hearth.english.hearing_stream import TICK_SECONDS, read_wave
from hearth.english.inventory import SIZES
from hearth.english.name_control import NamingControl
from hearth.english.name_hearing import load_name_hearing
from hearth.english.name_sight import load_name_sight
from hearth.english.name_world import NamingCaregiver, NamingRail
from hearth.english.stream_experience import load_stream
from hearth.english.voice import load_voice, pcm
from .__main__ import recording, serve
from .session import EnglishSession


class DeliverySession(EnglishSession):
    def __init__(self, args, *, mara=None) -> None:
        device = torch.device("cpu")
        self.model, _ = load_stream(args.ear, device)
        self.mind, checkpoint = load_delivery_mind(args.mind, device)
        load_writer(self.model, checkpoint)
        self.motor = load_carry_body(args.body, device)
        self.voice = load_voice(args.voice, device)
        self.listener = CaregiverEar(args.runtime / "whisper-cli", args.runtime / "ggml-base.en.bin")
        self.teacher_voice = CaregiverVoice(args.teacher_voice)
        self.naming = getattr(args, "name_hearing", None) is not None
        self.memory_path = getattr(args, "name_memory", None)
        self.lesson_names = None
        if self.naming:
            self.name_ear = load_name_hearing(args.name_hearing, device)
            self.name_sight = load_name_sight(args.name_sight, device)
            if args.name_lessons:
                candidates = json.loads(args.name_lessons.read_text())["assessment"]
                ordered = np.random.default_rng(args.seed + 64).choice(candidates, size=2, replace=False)
                self.lesson_names = tuple(map(str, ordered))
        person = NamingCaregiver if self.naming else DeliveryCaregiver
        self.mara = person(key_file=args.key) if mara is None else mara
        self.origin, self.title = f"Handover rail · seed {args.seed}", "Ember and Mara"
        self.seed, self.revision, self.trained_frames = args.seed, 0, checkpoint["updates"]
        self.restart()

    def restart(self) -> None:
        space = NamingRail if self.naming else DeliveryRack
        extra = {"names": self.lesson_names} if self.naming else {}
        self.world = space(1, self.seed, decision_model=self.mara, caregiver=self.teacher_voice,
                           recognize=self.listener.hear, held_pairs=True, **extra)
        self.senses = self.world.observe()
        beginning = torch.from_numpy(self.senses)
        if self.naming:
            self.control = NamingControl(self.model, self.mind, self.motor, beginning, self.name_ear, self.name_sight,
                                         memory_path=self.memory_path)
        else:
            self.control = DeliveryControl(self.model, self.mind, self.motor, beginning)
        self.drives = self.control.drives
        self.waveforms = {}
        self.aim = (None, None)
        self._begin()
        self.events[0]["text"] = "Mara and Ember are sorting spools on the rail"
        self.tallies["matched"] = 0

    @torch.inference_mode()
    def step(self) -> None:
        room = self.world
        before_job = room.job[0]
        audio = torch.from_numpy(room.microphones[0].history)[None]
        speaking = torch.tensor([room.ember_voice[0].speaking])
        physical = torch.from_numpy(self.senses)
        if self.naming and self.name_sight.samples > RAYS:
            optic = torch.from_numpy(room.detail_view())
            drives, words, act, aim = self.control.act(physical, audio, speaking, camera=optic)
        else:
            drives, words, act, aim = self.control.act(physical, audio, speaking)
        self.drives = drives
        self.aim = tuple(int(mark.argmax()) if mark.any() else None for mark in aim[0])
        if words[0]:
            room.speak(0, self.voice.express(words)[0])
        self.senses, _, audit = room.step(drives.numpy())
        if words[0]:
            self._spoken("ember", words[0])
        if room.delivered[0]:
            self._spoken("caregiver", room.delivered[0].content)
        if int(act[0]) in (DELIVER, PICK, PLACE):
            self._event("body", "Ember heard a direction about the handover")
        if self.naming and self.control.last_wrote[0]:
            self._event("memory", "Ember linked a sound with the spool she saw")
        if self.naming and self.control.last_recognition[0] >= 0:
            self._event("memory", "Ember recalled a spool from a spoken name")
        if room.just_picked[0] >= 0:
            self._event("body", "Ember lifted a spool")
        if room.placed_at[0] == room.clock:
            self.tallies["repairs"] += 1
            matches = room.placed_spool[0] == room.fault_site[0] and room.placed_tray[0] == room.wanted_tray[0]
            self.tallies["matched"] += int(matches)
            self._event("repair", "A spool landed in a tray")
        if audit["done"][0] and not audit["finished"][0]:
            self.tallies["timeouts"] += 1
            self._event("timeout", "Handover window ended")
        if room.job[0] != before_job:
            self._event("work", "A fresh set of spools is on the rail")
        if np.max(np.abs(room.sound_slice[0])) > 0.001:
            self.waveforms[room.clock] = pcm(room.sound_slice[0])
        self.waveforms.pop(room.clock - 2048, None)
        self.revision += 1

    def speak_to_ember(self, text: str) -> None:
        content = text.encode()
        pressure, _ = self.teacher_voice.report(content)
        self.world.human_turns = True
        self.world.mara_voice[0].enqueue(read_wave(pressure))
        self._spoken("caregiver", content)
        self.revision += 1

    def show_spool(self, spool: int | None) -> None:
        if not self.naming or (spool is not None and not 0 <= spool < self.world.fitting_count):
            raise ValueError("Choose a spool on the naming rail")
        self.world.human_turns = True
        self.world.show(0, spool)
        self.senses = self.world.observe()
        self._event("work", "The lamp goes out" if spool is None else "You shine the lamp on a spool")
        self.revision += 1

    def rearrange_spools(self) -> None:
        if not self.naming or self.world.carrying[0] >= 0 or self.world.placed_spool[0] >= 0:
            raise ValueError("Put the spool down before rearranging the rail")
        self.world.human_turns = True
        self.world.rearrange(np.ones(1, dtype=bool))
        self.senses = self.world.observe()
        self._event("work", "You draw the blind to rearrange the spools")
        self.revision += 1

    @torch.inference_mode()
    def frame(self) -> dict:
        frame = super().frame()
        room = self.world
        frame["access"] = "Ember moves spools between the rail and colored trays"
        for i, spool in enumerate(frame["canisters"]):
            spool.update(color=SPOOL_COLORS[room.colors[0, i]], size=SIZES[room.sizes[0, i]], effect=None,
                         carried=room.carrying[0] == i, deposited=i in room.tray_spool[0])
            spool["carried"] = bool(spool["carried"])
        frame["trays"] = [{"position": float(x), "color": color, "occupied": bool(room.tray_spool[0, i] >= 0)}
                           for i, (x, color) in enumerate(zip(room.trays[0], TRAY_COLORS, strict=True))]
        frame["observer"].update(deliveryOrder=room._observation(0).request, deliveryAim=list(self.aim),
                                 humanTurn=room.human_turns,
                                 caregiverGoal=room.goals[0], caregiverHeard=room.latest[0], caregiverError=room.errors[0])
        if self.naming:
            lamp = room.show_light[0]
            frame["observer"].update(lamp=None if np.isnan(lamp) else float(lamp),
                                     blind=bool(room.put_away[0]), rememberedNames=int((self.control.names.observed > 0).sum()),
                                     canRearrange=bool(room.carrying[0] < 0 and room.placed_spool[0] < 0))
            if self.name_sight.samples > RAYS:
                frame["namingCamera"] = room.detail_view()[0].tolist()
        if room.placed_tray[0] >= 0:
            description = room.spool_name(0, int(room.placed_spool[0]))
            frame["observer"]["deliveryResult"] = f"{description.capitalize()} in the {TRAY_COLORS[room.placed_tray[0]]} tray"
        frame["soundHistory"] = (room.microphones[0].history.reshape(30, -1, 12, 4).max(axis=(1, 3)) * 145).clip(0, 255).astype(np.uint8).tolist()
        if room.clock in self.waveforms:
            frame["audioSlice"] = room.clock
        return frame

    def info(self) -> dict:
        return {**super().info(), "task": "delivery", "humanSpeech": True, "humanNaming": self.naming,
                "emberHearsAudio": True, "learnedVoice": True,
                "caregiverHearsAudio": True, "audioTickSeconds": TICK_SECONDS,
                "caregiverName": self.mara.name, "caregiverModel": self.mara.model}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ear", type=Path, required=True)
    parser.add_argument("--mind", type=Path, required=True)
    parser.add_argument("--body", type=Path, required=True)
    parser.add_argument("--voice", type=Path, required=True)
    parser.add_argument("--name-hearing", type=Path)
    parser.add_argument("--name-sight", type=Path)
    parser.add_argument("--name-lessons", type=Path, help="Let Mara demonstrate new names from an unseen set")
    parser.add_argument("--name-memory", type=Path, help="Keep name experiences across visits")
    parser.add_argument("--key", type=Path)
    parser.add_argument("--runtime", type=Path, default=Path("runs/hearth-audio-runtime"))
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--seed", type=int, default=2930309)
    parser.add_argument("--host", type=IPv4Address, default=IPv4Address("127.0.0.1"))
    parser.add_argument("--port", type=int, default=8822)
    parser.add_argument("--record", type=Path)
    parser.add_argument("--ticks", type=int, default=195)
    args = parser.parse_args()
    if not 1 <= args.ticks <= 2000 or not 1 <= args.port <= 65535:
        parser.error("Choose 1–2000 recording ticks and a valid TCP port")
    if bool(args.name_hearing) != bool(args.name_sight) or ((args.name_lessons or args.name_memory) and not args.name_hearing):
        parser.error("Naming requires both a learned ear and a learned view")
    torch.set_num_threads(2)
    session = DeliverySession(args)
    if args.record:
        recording(session, args.record, args.ticks)
    else:
        serve(session, args.host, args.port)


if __name__ == "__main__":
    main()
