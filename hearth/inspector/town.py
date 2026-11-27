"""Watch Hearth's town, its residents, and Ember's learned walking policy."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from ipaddress import IPv4Address
from pathlib import Path
from subprocess import SubprocessError

import numpy as np
import torch

from hearth.english.air import CaregiverEar
from hearth.english.caregiver import OpenAICaregiver
from hearth.english.ear import CaregiverVoice
from hearth.english.hearing_stream import TICK_SECONDS
from hearth.english.voice import load_voice, pcm
from hearth.town import ITEM_LIGHT, PALETTE, PLACES, Inscription, Town, cell
from hearth.town_hearing import Utterance, load_town_ear
from hearth.town_motor import BODY_CASES, arrange_case, drive, restore_motor
from hearth.town_people import Neighbors
from hearth.town_reading import load_reader
from hearth.town_walking import Walker
from .__main__ import serve


class TownSession:
    def __init__(self, args, *, actor=None, quiet=False):
        self.seed = args.seed
        self.revision = 0
        motor = getattr(args, "motor", None)
        self.body_lab = getattr(args, "body_lab", False)
        self.development = getattr(args, "development", False)
        self.body_case = "nearby"
        self.motor = None
        if motor:
            stored = torch.load(motor, map_location="cpu", weights_only=True)
            self.motor = restore_motor(stored)
            self.trained = stored.get("frames", 0)
        else:
            stored = torch.load(args.walker, map_location="cpu", weights_only=True)
            if stored.get("format") != "hearth-town-walker-v1":
                raise ValueError("Expected a town walking checkpoint")
            self.walker = Walker().eval()
            self.walker.load_state_dict(stored["weights"])
            self.trained = stored["moves"]
        self.voice = CaregiverVoice(args.teacher_voice)
        self.actor = None if quiet or self.body_lab else actor or OpenAICaregiver(key_file=args.key)
        path = getattr(args, "reader", None)
        self.reader = load_reader(path) if path else None
        self.reader_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ember-reading") if self.reader else None
        ear = getattr(args, "ear", None)
        self.ear = load_town_ear(ear) if ear else None
        self.ear_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ember-listening") if self.ear else None
        self.organ = load_voice(args.voice, torch.device("cpu")) if getattr(args, "voice", None) else None
        self.listener = CaregiverEar(args.runtime / "whisper-cli", args.runtime / "ggml-base.en.bin") if self.organ else None
        self.restart()

    def restart(self):
        if hasattr(self, "neighbors"):
            self.neighbors.close()
        self.world = Town(self.seed)
        self.neighbors = Neighbors(self.world, self.actor, self.voice, development=self.development)
        if self.body_lab:
            self.neighbors.residents.clear()
            arrange_case(self.world, self.body_case)
        self.waveforms = {}
        if getattr(self, "answering", None) is not None:
            self.answering.cancel()
        self.answering = None
        self.medium = None
        if getattr(self, "listening", None) is not None:
            self.listening.cancel()
        self.listening = None
        self.inferred_speech = None
        self.utterance = Utterance() if self.ear else None
        self.witness = None
        self.written = None
        self.arrivals = 0
        self.bites = 0
        self.motor_command = 0
        self.lit = False
        self.moving = False
        self.last_keeper = None
        self.neighbors.event("arrival", "Ember is in the square.", actor="Ember")
        self.revision += 1

    def choose_body_case(self, case):
        if not self.body_lab or case not in BODY_CASES:
            raise ValueError("Choose a supported case in the Body lab")
        self.body_case = case
        self.restart()

    def speak_to_ember(self, text):
        self.neighbors.speak("You", self.world.ember, text)
        self.revision += 1

    def guide_light(self, position):
        self.neighbors.light(position, owner="Visitor")
        self.lit = False
        self.neighbors.event("light", "You move the practice lantern." if position is not None else "You put out the lantern.")
        self.revision += 1

    def write_to_ember(self, text):
        if self.reader is None or self.answering is not None:
            raise ValueError("Ember needs time to finish the current note")
        spot = tuple(map(int, cell(self.world.ember)))
        self.world.signs.append(Inscription(spot, text))
        current = self.world.observe(self.neighbors.figures())
        if text.encode() in current.writing:
            self.answer(text.encode(), current.light, "writing")
        self.neighbors.event("writing", f"You leave a note: {text}")
        self.revision += 1

    def answer(self, text, current, medium):
        prior = current if self.witness is None else self.witness
        self.witness = current
        self.medium = medium
        self.answering = self.reader_worker.submit(self.compose_answer, text, np.stack((prior, current)))

    def follow_sound(self, own_voice):
        if self.ear is None:
            return
        if self.listening is not None and self.listening.done():
            task, sight = self.listening, self.listening_sight
            self.listening = None
            heard = task.result()
            sentence = heard.transcription.strip()
            wants_reply = heard.invitation >= 0.67
            self.inferred_speech = {"words": sentence.decode(errors="replace"), "tick": self.world.clock,
                                    "invitation": round(heard.invitation, 3)}
            if wants_reply and len(sentence) >= 6 and self.answering is None:
                room = self.reader.language.shape.context - 87
                if len(sentence) < room:
                    self.neighbors.event("hearing", f"Ember heard “{self.inferred_speech['words']}”.", actor="Ember")
                    self.answer(sentence.capitalize() + b"?", sight, "sound")
        if own_voice:
            if self.utterance.chunks or not self.utterance.wait_for_quiet:
                self.utterance = Utterance()
                self.utterance.wait_for_quiet = True
            return
        signal = self.utterance.listen(self.world.microphone.history)
        if signal is not None and self.listening is None:
            self.listening_sight = self.world.observe(self.neighbors.figures()).light
            self.listening = self.ear_worker.submit(self.ear.hear, signal)

    def compose_answer(self, text, sight):
        answer = self.reader.reply(text, sight)
        if answer and self.organ:
            audio = self.organ.express([answer])[0]
            heard = self.listener.hear(pcm(audio)).decode(errors="replace")
            return answer.decode(errors="replace"), audio, heard
        return answer.decode(errors="replace"), None, None

    def step(self):
        world = self.world
        if self.answering is not None and self.answering.done():
            try:
                words, audio, heard = self.answering.result()
                self.written = {"words": words, "heard": heard, "tick": world.clock, "source": self.medium}
                if words and self.medium == "writing":
                    spot = tuple(map(int, cell(world.ember)))
                    world.signs.append(Inscription(spot, f"Ember wrote: {words}"))
                    self.neighbors.event("writing", f"Ember writes: {words}", actor="Ember")
                if audio is not None:
                    self.neighbors.play("Ember", world.ember, heard, audio)
            except (OSError, RuntimeError, ValueError, SubprocessError) as failure:
                self.written = {"words": "", "heard": None, "error": type(failure).__name__}
            finally:
                self.answering = None
        own_voice = any(turn.speaker == "Ember" and turn.begin <= world.clock + 1 for turn in self.neighbors.turns)
        listening = self.neighbors.advance()
        seen = world.observe(self.neighbors.figures())
        if self.motor is None:
            action, pressure = self.walker.act(seen), 0.0
        else:
            self.motor_command = self.motor.choose(seen, self.motor_command)
            action, pressure = drive(self.motor_command)
        held, taste = world.held, world.taste
        world.step(action, pressure, listening)
        if self.motor is not None:
            if world.taste > taste + 0.14:
                self.bites += 1
                self.neighbors.event("eat", "Ember takes a bite.", actor="Ember")
            elif world.held != held:
                text = "Ember grips an object." if world.held is not None else "Ember releases the object."
                self.neighbors.event("grip", text, actor="Ember")
        self.follow_sound(own_voice)
        moving = np.linalg.norm(world.velocity[0]) > 0.05
        if moving != self.moving:
            if moving:
                if self.neighbors.carrier is not None:
                    text = f"Ember moves with {self.neighbors.carrier.person.name}."
                else:
                    text = "Ember walks toward the lantern." if seen.glow.any() else "Ember starts walking."
            else:
                text = "Ember stops walking."
            self.neighbors.event("walk", text, actor="Ember")
            self.moving = moving
        if self.neighbors.lamp_owner != self.last_keeper:
            self.lit = False
            self.last_keeper = self.neighbors.lamp_owner
        reached = world.lamp is not None and np.linalg.norm(world.lamp - world.ember) < 0.69
        if reached and not self.lit:
            self.arrivals += 1
            self.neighbors.event("work", "Ember reaches the lantern.", actor="Ember")
            self.lit = True
        if np.abs(world.sound).max() > 0.001:
            self.waveforms[world.clock] = pcm(world.sound)
        self.waveforms.pop(world.clock - 1600, None)
        self.revision += 1

    def frame(self):
        world = self.world
        seen = world.observe(self.neighbors.figures())
        named = self.neighbors.latest
        speech = next((turn for turn in self.neighbors.turns if turn.speaker == "Ember"), None)
        activity = "Walking" if self.moving else "Standing still"
        if speech is not None:
            activity = "Speaking" if speech.begin <= world.clock else "Waiting to speak"
        elif self.answering is not None:
            activity = "Answering speech" if self.medium == "sound" else "Answering a note"
        elif self.listening is not None:
            activity = "Listening"
        if self.neighbors.carrier is not None and activity in ("Standing still", "Walking"):
            activity = f"Held by {self.neighbors.carrier.person.name}"
        town = {"tiles": world.streets.tiles.tolist(), "palette": PALETTE.tolist(),
                "places": [{"name": place.name, "bounds": place.bounds, "door": place.door} for place in PLACES],
                "people": [{"name": r.person.name, "at": r.position.tolist(), "color": r.person.color, "goal": r.goal,
                            "thinking": r.future is not None, "unavailable": r.error} for r in self.neighbors.residents],
                "items": [{"name": item.name, "at": item.position.tolist(), "color": ITEM_LIGHT[item.name],
                           "holder": item.holder} for item in world.items if not item.eaten],
                "gestures": [[origin.tolist(), target.tolist()] for origin, target, expiry in world.gestures.values()
                             if world.clock < expiry],
                "lantern": None if world.lamp is None else world.lamp.tolist()}
        frame = {"revision": self.revision, "tick": world.clock, "town": town, "camera": seen.light.tolist(),
                 "writing": [line.decode() for line in seen.writing],
                 "ember": {"position": world.ember.tolist(), "jaw": world.jaw, "load": float(world.held is not None),
                           "sensation": world.sensation, "bump": world.bump, "support": seen.support},
                 "observer": {"reserve": float(world.reserve[0]), "place": world.streets.name_at(world.ember)},
                 "tallies": {"repairs": self.arrivals, "timeouts": 0}, "events": list(self.neighbors.events),
                 "emberEvents": list(self.neighbors.ember_events), "activity": activity,
                 "dialogue": named, "response": self.written, "answering": self.answering is not None,
                 "inferredSpeech": self.inferred_speech,
                 "soundHistory": (seen.hearing.reshape(30, -1, 12, 4).max(axis=(1, 3)) * 145)
                 .clip(0, 255).astype(np.uint8).tolist()}
        if world.clock in self.waveforms:
            frame["audioSlice"] = world.clock
        if self.motor is not None:
            axis, pressure = drive(self.motor_command)
            frame["motor"] = {"movement": ("Rest", "Left", "Right", "Up", "Down")[axis],
                              "pressure": pressure, "bites": self.bites, "case": self.body_case}
        return frame

    def info(self):
        checkpoint = "Town movement and grip" if self.motor is not None else "Town walking"
        place = "Body lab" if self.body_lab else "Hearth town"
        return {"task": "town", "checkpoint": checkpoint, "origin": f"{place} · seed {self.seed}",
                "trainingFrames": self.trained, "humanSpeech": not self.body_lab, "emberHearsAudio": True,
                "audioTickSeconds": TICK_SECONDS, "townReading": self.reader is not None,
                "townListening": self.ear is not None, "bodyCases": BODY_CASES if self.body_lab else None,
                "development": self.development}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    locomotion = parser.add_mutually_exclusive_group(required=True)
    locomotion.add_argument("--walker", type=Path)
    locomotion.add_argument("--motor", type=Path)
    parser.add_argument("--body-lab", action="store_true")
    parser.add_argument("--development", action="store_true", help="Let Mara carry Ember and point at visible objects")
    parser.add_argument("--reader", type=Path)
    parser.add_argument("--ear", type=Path)
    parser.add_argument("--voice", type=Path)
    parser.add_argument("--runtime", type=Path, default=Path("runs/hearth-audio-runtime"))
    parser.add_argument("--seed", type=int, default=935603)
    parser.add_argument("--key", type=Path)
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--host", type=IPv4Address, default=IPv4Address("127.0.0.1"))
    parser.add_argument("--port", type=int, default=8827)
    args = parser.parse_args()
    if (args.voice or args.ear) and not args.reader:
        parser.error("Supply a reader checkpoint alongside Ember's voice or hearing")
    if args.body_lab and not args.motor:
        parser.error("The Body lab requires the learned movement and grip policy")
    torch.set_num_threads(2)
    serve(TownSession(args), args.host, args.port)


if __name__ == "__main__":
    main()
