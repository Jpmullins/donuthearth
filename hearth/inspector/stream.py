"""Inspect a workshop in which speech takes time to reach Ember."""

from __future__ import annotations

import argparse
from collections import deque
from ipaddress import IPv4Address
import json
from pathlib import Path

import numpy as np
import torch

from hearth.embodied.model import muscle_drives
from hearth.embodied.world import HEARING_END, LIGHT_CHANNELS, LIGHT_END, RAYS
from hearth.english.air import CaregiverEar
from hearth.english.ear import CaregiverVoice
from hearth.english.care_world import CaregiverAtSupply, CareRack, WorkshopCaregiver, WorkshopRack
from hearth.english.experience_data import HISTORY
from hearth.english.experience import WIDTH
from hearth.english.experience_motor import load_motor
from hearth.english.followup_memory import Referent
from hearth.english.followup_world import FollowUpCaregiver, FollowUpRack
from hearth.english.hearing_stream import TICK_SECONDS
from hearth.english.inventory import SIZES
from hearth.english.mara import MaraCaregiver
from hearth.english.speech_policy import SpeechDrive, load_speech_policy
from hearth.english.split_view import DETAILS, InspectionCaregiver, InspectionRack
from hearth.english.stream_experience import DialogueExperience, GroupedExperience, load_stream
from hearth.english.stream_mara import StreamMaraBench
from hearth.english.stream_motor import ReleasePolicy, drives_for, load_timing
from hearth.english.survey_data import DIRECTIONS
from hearth.english.survey_world import PLATES, SurveyCaregiver, SurveyRack
from hearth.english.voice import load_voice, pcm
from hearth.english.work_attention import RELEASE, WorkIntent, load_work_attention
from hearth.english.work_body import load_work_body
from .__main__ import recording, serve
from .session import EnglishSession


class StreamSession(EnglishSession):
    def __init__(self, args: argparse.Namespace, *, mara: MaraCaregiver | None = None,
                 practice_at: tuple[int, ...] = ()) -> None:
        device = torch.device("cpu")
        self.model, stats = load_stream(args.checkpoint, device)
        self.motor, _ = load_motor(args.body, device)
        work_body = getattr(args, "work_body", None)
        work_attention = getattr(args, "work_attention", None)
        self.work_body = load_work_body(work_body, device) if work_body else None
        self.work_policy = load_work_attention(work_attention, device) if work_attention else None
        if bool(self.work_body) != bool(self.work_policy):
            raise ValueError("The working body needs its learned attention")
        if self.work_policy and getattr(self.model, "survey_navigation", None) is None:
            raise ValueError("The working body uses the learned camera and ear from the survey learner")
        self.timing = load_timing(args.timing, device) if args.timing else None
        self.caregiver_voice = CaregiverVoice(args.teacher_voice)
        self.inspection = getattr(args, "inspection", None)
        self.care = getattr(args, "care", None)
        self.survey = getattr(args, "survey", False)
        self.survey_held = getattr(args, "survey_held", False)
        self.releasable_hose = self.work_policy is not None or getattr(args, "releasable_hose", False)
        followup = getattr(args, "followup_lesson", None)
        self.followup_lesson = json.loads(followup.read_text()) if followup else None
        self.followup_speech = getattr(args, "followup_speech", True)
        self.adaptive_followup = getattr(args, "adaptive_followup", False)
        if self.followup_lesson and getattr(self.model, "followup", None) is None:
            raise ValueError("This lesson requires a learner trained on delayed follow-up questions")
        self.screened_port = getattr(args, "screened_port", False)
        self.near_port = getattr(args, "near_port", False)
        if self.followup_lesson:
            caregiver = FollowUpCaregiver
        elif self.survey:
            caregiver = SurveyCaregiver
        elif self.care and self.inspection:
            caregiver = WorkshopCaregiver
        else:
            caregiver = CaregiverAtSupply if self.care else InspectionCaregiver if self.inspection else MaraCaregiver
        self.mara = mara if mara is not None else caregiver(key_file=args.key)
        self.voice = load_voice(args.voice, device) if args.voice else None
        self.ear = CaregiverEar(args.runtime / "whisper-cli", args.runtime / "ggml-base.en.bin") if self.voice else None
        self.speech_policy = load_speech_policy(args.speech_policy, device) if args.speech_policy else None
        request = getattr(args, "request_policy", None)
        self.request_policy = load_speech_policy(request, device) if request else None
        self.seed, self.access, self.revision = args.seed, args.access, 0
        self.practice_at = practice_at if args.rehearse_at is None else (args.rehearse_at,)
        self.origin = f"Continuous hearing · seed {self.seed}"
        self.title = args.checkpoint.parent.name
        self.trained_frames = stats["steps"]
        self.history_span = int(stats.get("body_history_span", HISTORY))
        self.restart()

    def restart(self) -> None:
        if self.followup_lesson:
            room, options = FollowUpRack, {"held_out": self.survey_held, "lesson": self.followup_lesson,
                                          "adaptive": self.adaptive_followup}
        elif self.survey:
            room, options = SurveyRack, {"held_out": self.survey_held}
        elif self.care and self.inspection:
            room, options = WorkshopRack, {"assisted": self.care == "assisted", "inspection": self.inspection}
        elif self.care:
            room, options = CareRack, {"assisted": self.care == "assisted", "access": self.access}
        elif self.inspection:
            room, options = InspectionRack, {"inspection": self.inspection}
        else:
            room, options = StreamMaraBench, {"access": self.access}
        if self.survey and self.releasable_hose:
            options["releasable_hose"] = True
        if self.care:
            options["screened_port"] = self.screened_port
            options["near_port"] = self.near_port
        self.world = room(1, self.seed, **options, decision_model=self.mara, caregiver=self.caregiver_voice,
                          recognize=self.ear.hear if self.ear else None)
        self.senses = self.world.observe()
        body = self.work_body if self.work_body else self.motor
        self.memory = body.start(1)
        self.started = torch.zeros(1, dtype=torch.bool)
        self.drives = torch.full((1, 5), -1, dtype=torch.long)
        self.recent = deque([self.senses[0].copy()], maxlen=self.history_span)
        self.last_reward = 0.0
        self.recent_speaking = 0.0
        self.was_transferring = False
        self.speech_drive = SpeechDrive()
        self.request_drive = SpeechDrive()
        self.referent = Referent.start(torch.from_numpy(self.senses), WIDTH) if self.followup_lesson else None
        self.work_referent = WorkIntent.start(torch.from_numpy(self.senses)) if self.work_policy else None
        self.work_gaze = None
        self.last_remembered = None
        self.held_gaze = None
        self.reference_writing = False
        self.last_voice_drive = None
        self.waveforms: dict[int, bytes] = {}
        self._begin()

    def _forecast(self) -> tuple[torch.Tensor, torch.Tensor]:
        hearing = torch.from_numpy(self.world.microphones[0].history)[None]
        return self.model.look_ahead(torch.from_numpy(self.senses), hearing)

    def _sensory_history(self) -> tuple[torch.Tensor, torch.Tensor]:
        physical = np.stack(self.recent)
        if len(physical) < self.history_span:
            physical = np.concatenate((np.repeat(physical[:1], self.history_span - len(physical), axis=0), physical))
        sampled = np.linspace(0, self.history_span - 1, HISTORY, dtype=int)
        camera = torch.from_numpy(physical[sampled])[None]
        audio = torch.from_numpy(self.world.microphones[0].history)[None]
        return camera, audio

    def speech_context(self, *, answer: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        camera, audio = self._sensory_history()
        memory, mask = self.model.remember_for_answer(camera, audio) if answer else self.model.remember(camera, audio)
        return memory, mask, memory.new_tensor([self.recent_speaking])

    def _followup_reply(self) -> bytes:
        camera, audio = self._sensory_history()
        heard, gates = self.model.followup_listen(audio)
        if self.work_policy and self.work_policy.reply is not None:
            self.work_heard = self.work_policy.hear_turn(self.model, audio)
            asking = self.work_policy.reply_to(self.work_heard, heard)
            gates = torch.stack((gates[:, 0], asking), dim=1)
        storing, recalling = self.referent.openings(gates)
        if bool(storing[0]):
            appearance, gaze = self.model.followup_view(camera, audio)
            self.referent.keep(storing, appearance)
            self.held_gaze = {"reference": int(gaze[0, 0]), "neighbor": int(gaze[0, 1])}
            self.last_remembered = self.world.clock
            if not self.reference_writing:
                self._event("memory", "Ember held onto part of what she saw")
        self.reference_writing = bool(storing[0])
        if self.followup_speech and self.voice and bool(recalling[0]) and not self.world.ember_voice[0].speaking:
            memory, mask = self.model.followup.retrieve(self.referent.held, heard)
            return self.model.write(memory, mask)[0]
        return b""

    def _work(self, sensed: torch.Tensor) -> None:
        camera, hearing = self._sensory_history()
        if self.work_heard is None:
            sound, gates = self.work_policy.listen(self.model, hearing)
        else:
            sound = self.work_policy.naming(self.work_heard)
            gates = self.work_policy.readiness(self.work_heard)
        available = self.referent.available if self.referent else self.started
        held = self.referent.held if self.referent else sensed.new_zeros((len(sensed), WIDTH))
        ended = (sensed[:, HEARING_END] >= 1) | (sensed[:, HEARING_END + 2] >= 1)
        accepted = self.work_referent.hear(self.work_policy, sound, gates, held, available, ended)
        aim = self.work_referent.focus(self.work_policy, self.model, camera)
        self.work_gaze = int(aim[0].argmax()) if bool(self.work_referent.active[0]) else None
        if int(accepted[0]) == RELEASE:
            self._event("body", "Ember heard a request to let go")
        elif int(accepted[0]):
            self._event("body", "Ember heard a request to hold a fitting")
        self.drives, self.memory = self.work_body.drive(sensed, aim, self.drives, self.memory)

    def _move(self) -> tuple[bytes, dict]:
        content = b""
        self.last_voice_drive = None
        self.work_heard = None
        rehearsal = self.world.clock in self.practice_at
        if self.referent:
            content = self._followup_reply()
            if content:
                self.world.speak(0, self.voice.express([content])[0])
                self.recent_speaking = 1.0
                self.last_voice_drive = "remembered reply"
        elif self.voice and (rehearsal or self.speech_policy or self.request_policy):
            answer_aware = self.speech_policy is not None and self.speech_policy.answer_aware
            memory, mask, recent = self.speech_context(answer=answer_aware)
            reply = self.speech_policy is not None and self.speech_drive.advance(
                bool(self.speech_policy(memory, mask, recent)[0] > self.speech_policy.cutoff))
            request = self.request_policy is not None and self.request_drive.advance(
                bool(self.request_policy(memory, mask, recent)[0] > self.request_policy.cutoff))
            if (rehearsal or reply or request) and not self.world.ember_voice[0].speaking:
                if not answer_aware and isinstance(self.model, DialogueExperience):
                    memory, mask, _ = self.speech_context(answer=True)
                if request and isinstance(self.model, GroupedExperience):
                    memory = self.model.intend_to_ask(memory)
                content = self.model.write(memory, mask)[0]
                if content:
                    self.world.speak(0, self.voice.express([content])[0])
                    self.recent_speaking = 1.0
                    self.last_voice_drive = "practice" if rehearsal else "request" if request else "reply"

        sensed = torch.from_numpy(self.senses)
        if self.work_policy:
            self._work(sensed)
        elif self.care or self.survey:
            scores, _, _, self.memory = self.motor(sensed[None], self.drives[None], self.memory)
            self.drives = muscle_drives(scores[0].argmax(-1))
        else:
            history = torch.from_numpy(self.world.microphones[0].history)[None]
            prediction, trust, features = self.model.consider(sensed, history)
            if isinstance(self.timing, ReleasePolicy):
                ended = (sensed[:, HEARING_END] >= 1) | (sensed[:, HEARING_END + 2] >= 1)
                self.started = (self.started | self.timing(features).ge(0)) & ~ended
                light = torch.lerp(sensed[:, :LIGHT_END], prediction, trust[:, None])
                self.drives, self.memory = drives_for(self.motor, sensed, light, 2 * self.started.long(),
                                                      self.drives, self.memory)
            elif self.timing:
                choices, _ = self.timing(features)
                self.drives, self.memory = drives_for(self.motor, sensed, prediction, choices.argmax(-1),
                                                      self.drives, self.memory)
            else:
                light = torch.lerp(sensed[:, :LIGHT_END], prediction, trust[:, None])
                view = torch.cat((light, sensed[:, LIGHT_END:]), dim=-1)
                scores, _, _, self.memory = self.motor(view[None], self.drives[None], self.memory)
                self.drives = muscle_drives(scores[0].argmax(-1))
        self.senses, reward, audit = self.world.step(self.drives.numpy())
        self.last_reward = float(reward[0])
        if self.care:
            flowing = self.world.transferred[0] > 0
            if flowing and not self.was_transferring:
                self._event("body", "Supply flowed into Ember’s port")
            self.was_transferring = flowing
        self.recent_speaking *= 0.969
        self.recent.append(self.senses[0].copy())
        if np.max(np.abs(self.world.sound_slice[0])) > 0.001:
            self.waveforms[self.world.clock] = pcm(self.world.sound_slice[0])
        self.waveforms.pop(self.world.clock - 2048, None)
        return content, audit

    @torch.inference_mode()
    def frame(self) -> dict:
        frame = super().frame()
        for i, fitting in enumerate(frame["canisters"]):
            fitting["size"] = SIZES[self.world.sizes[0, i]]
        if self.world.clock in self.waveforms:
            frame["audioSlice"] = self.world.clock
        recent_sound = self.world.microphones[0].history.reshape(30, -1, 12, 4).max(axis=(1, 3))
        frame["soundHistory"] = (recent_sound * 145).clip(0, 255).astype(np.uint8).tolist()
        frame["observer"].update(hose=int(self.world.connected[0]), caregiverGoal=self.world.goals[0],
                                 caregiverActivity=self.world.activities[0], caregiverError=self.world.errors[0],
                                 caregiverHeard=self.world.latest[0])
        if self.inspection:
            frame["access"] = "Mara’s inspection window is missing one detail"
            frame["observer"]["inspectionWindow"] = " · ".join(cue for _, cue in self.world.window(0))
        if self.survey:
            side = DIRECTIONS[self.world.relative_side[0]]
            frame["access"] = "Mara sees the plate list without its spatial order"
            frame["observer"]["surveyTask"] = f"Immediately {side} of the {self.world.reference(0)}"
            frame["observer"]["surveyPlates"] = [PLATES[plate] for plate in self.world.plate_at[0]]
            if self.work_policy:
                frame["observer"]["workGaze"] = self.work_gaze
            navigation = getattr(self.model, "survey_navigation", None)
            if self.referent:
                frame["access"] = "Mara and Ember talk about a fitting across a pause"
                frame["observer"]["rememberedTick"] = self.last_remembered
                frame["observer"]["followupLesson"] = True
                if self.reference_writing:
                    frame["observer"]["surveyGaze"] = self.held_gaze
            elif navigation is not None:
                camera, ear = self._sensory_history()
                remembered, _ = self.model.remember(camera, ear)
                if navigation.activate(remembered[:, 0]).item() > 0:
                    reference = self.model.where_to_look(remembered, camera.size(1))[..., 0].softmax(-1)
                    _, neighbor = navigation.attended_view(camera, ear, reference)
                    frame["observer"]["surveyGaze"] = {"reference": int(reference.argmax()),
                                                      "neighbor": int(neighbor.argmax())}
        if self.care:
            open_valve = self.world.supply_open()
            frame["observer"]["supplyOpen"] = bool(open_valve[0]) if isinstance(open_valve, np.ndarray) else open_valve
            frame["observer"]["supplyFlowing"] = bool(self.world.transferred[0] > 0)
        if self.screened_port:
            frame["observer"]["supplyScreen"] = float(self.world.supply_screen()[0])
            frame["observer"]["maraSeesPort"] = bool(self.world.port_visible()[0])
        if isinstance(self.model, GroupedExperience):
            spans = self.model.pooling_spans(torch.from_numpy(self.world.microphones[0].history)[None])
            frame["observer"]["soundSpans"] = [span[0].tolist() for span in spans]
        light, _ = self._forecast()
        frame["anticipatedCamera"] = light.reshape(RAYS, LIGHT_CHANNELS).tolist()
        return frame

    def info(self) -> dict:
        return {**super().info(), "emberHearsAudio": True, "learnedVoice": self.voice is not None,
                "caregiverHearsAudio": self.ear is not None, "audioTickSeconds": TICK_SECONDS,
                "caregiverName": self.mara.name, "caregiverModel": self.mara.model}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--body", type=Path, required=True)
    parser.add_argument("--work-body", type=Path, help="Body practiced on visually attended fittings")
    parser.add_argument("--work-attention", type=Path, help="Reactions learned from heard work requests")
    parser.add_argument("--timing", type=Path, help="Policy trained to hold still or act on heard speech")
    parser.add_argument("--voice", type=Path)
    parser.add_argument("--speech-policy", type=Path, help="Learned policy for when to speak")
    parser.add_argument("--request-policy", type=Path, help="Learned drive to ask for help")
    parser.add_argument("--key", type=Path)
    parser.add_argument("--record", type=Path)
    parser.add_argument("--rehearse-at", type=int, help="Give the learner one speaking opportunity in a recorded trial")
    parser.add_argument("--ticks", type=int, default=125)
    parser.add_argument("--seed", type=int, default=712936)
    parser.add_argument("--access", default="partner", choices=("partner", "ember", "shared", "mixed"))
    parser.add_argument("--inspection", choices=(*DETAILS, "mixed"), help="Detail missing from Mara's inspection window")
    parser.add_argument("--care", choices=("manual", "assisted"), help="Add a supply port Ember has to use physically")
    parser.add_argument("--survey", action="store_true", help="Work with spatial references on the inspection rack")
    parser.add_argument("--survey-held", action="store_true", help="Open surveys with held-out reference and direction combinations")
    parser.add_argument("--followup-lesson", type=Path, help="Use the delayed-question lesson on the survey rack")
    parser.add_argument("--adaptive-followup", action="store_true", help="Let Mara generate her practice turns live")
    parser.add_argument("--screened-port", action="store_true", help="Obscure the port from Mara's work side")
    parser.add_argument("--near-port", action="store_true", help="Start Ember within a step of the port")
    parser.add_argument("--host", type=IPv4Address, default=IPv4Address("127.0.0.1"))
    parser.add_argument("--port", type=int, default=8810)
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--runtime", type=Path, default=Path("runs/hearth-audio-runtime"))
    args = parser.parse_args()
    if args.rehearse_at is not None and (not args.record or not args.voice or not 0 <= args.rehearse_at < args.ticks):
        parser.error("A speaking rehearsal needs --record, --voice and a tick in the recorded interval")
    if (args.speech_policy or args.request_policy) and (not args.voice or args.rehearse_at is not None):
        parser.error("A learned speech policy needs --voice and chooses its own opportunities")
    if (args.screened_port or args.near_port) and not args.care:
        parser.error("Supply station options need a port")
    if args.survey_held and not args.survey:
        parser.error("Held-out references need a survey")
    if bool(args.work_body) != bool(args.work_attention) or (args.work_body and not args.survey):
        parser.error("Use both work checkpoints with a survey rack")
    if args.followup_lesson and (not args.survey or not args.voice or args.rehearse_at is not None
                                 or args.speech_policy or args.request_policy):
        parser.error("The delayed-question lesson uses the survey rack, a trained voice and its own speaking drive")
    if args.adaptive_followup and not args.followup_lesson:
        parser.error("Adaptive teaching needs a delayed-question lesson")
    if args.survey and (args.inspection or args.care):
        parser.error("Choose the survey rack or the inspection and supply workshop")
    if not 1 <= args.ticks <= 2000 or not 1 <= args.port <= 65535:
        parser.error("Choose 1–2000 recording ticks and a valid TCP port")
    torch.set_num_threads(2)
    session = StreamSession(args)
    if args.record:
        recording(session, args.record, args.ticks)
    else:
        serve(session, args.host, args.port)


if __name__ == "__main__":
    main()
