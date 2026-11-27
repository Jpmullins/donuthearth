import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest import TestCase
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from http.server import ThreadingHTTPServer

import numpy as np
import torch

from hearth.embodied.__main__ import save
from hearth.embodied.train import Training
from hearth.embodied.world import FRAME_SIZE, LIGHT_END
from hearth.english.air import SoundLink
from hearth.english.care_data import try_port
from hearth.english.care_world import CareRack, WorkshopRack
from hearth.english.caregiver import CaregiverTurn, ModelCaregiverBench
from hearth.english.converse import Conversation, TextMotor
from hearth.english.delivery_body import QuietDelivery
from hearth.english.delivery_mind import SharedWork
from hearth.english.ear import AuditoryWorld, BANDS, TIME
from hearth.english.experience import Experience
from hearth.english.followup_memory import Referent
from hearth.english.followup_world import FollowUpRack
from hearth.english.hearing_stream import BANDS as STREAM_BANDS, HISTORY_TICKS, HOP, SLICES, TICK_SAMPLES, WINDOW
from hearth.english.hearing_stream import Microphone, Mouth, spectrum
from hearth.english.inventory import InventoryBench
from hearth.english.inventory_caregiver import rack_view
from hearth.english.listen import ListeningWorld
from hearth.english.mara import MaraBench, MaraTurn
from hearth.english.model import BEGIN
from hearth.english.name_control import NameMemory
from hearth.english.name_hearing import NAME_WIDTH, NameHearing
from hearth.english.name_sight import QuietNaming
from hearth.english.reference import ReferenceBench
from hearth.english.reporting import ReportingBench
from hearth.english.speech_policy import SpeechDrive
from hearth.english.split_view import InspectionRack
from hearth.english.stream_experience import GroupedExperience, SoundGroups, StreamExperience
from hearth.english.stream_mara import StreamMaraBench
from hearth.english.stream_motor import HoseRack
from hearth.english.survey_data import HELD, scenes
from hearth.english.survey_world import PLATES, SurveyRack
from hearth.english.voice import pcm
from hearth.english.work_attention import NAMED, RELEASE, SHARED, WorkAttention, WorkIntent
from hearth.english.world import EnglishWorkshop, interpret
from hearth.inspector.__main__ import handler, recording
from hearth.inspector.session import Session


class EnglishChannelTests(TestCase):
    def test_name_memory_reloads_associations_without_a_transcript(self):
        blank = torch.zeros(1, FRAME_SIZE)
        saved = NameMemory.start(blank)
        heard = torch.eye(NAME_WIDTH)[:2]
        visual = torch.eye(NAME_WIDTH)[2:4]
        yes, no = torch.tensor([True]), torch.tensor([False])
        trust = torch.tensor([0.98])
        saved.keep(heard[:1], visual[:1], yes, trust, 3)
        saved.keep(heard[:1], visual[:1], no, trust, 4)
        saved.keep(heard[1:], visual[1:], yes, trust, 5)
        with TemporaryDirectory() as directory:
            at = Path(directory) / "names.pt"
            saved.save(at)
            fields = torch.load(at, weights_only=True)
            self.assertEqual(set(fields), {"format", "sound", "shape", "observed"})
            restarted = NameMemory.start(blank)
            restarted.load(at)
        ear = NameHearing().eval()
        for i in (0, 1):
            recovered, score, _ = restarted.retrieve(ear, heard[i:i+1])
            torch.testing.assert_close(recovered, visual[i:i+1])
            self.assertGreater(score.item(), 0.68)
        unheard = torch.eye(NAME_WIDTH)[4:5]
        self.assertLess(restarted.retrieve(ear, unheard)[1].item(), 0.68)

    def test_naming_rail_changes_visible_light_then_hides_the_permutation(self):
        world = QuietNaming(1, 429167, decision_model=None, caregiver=None)
        camera = world.observe().copy()
        original = world.centers.copy()
        world.show(0, 1)
        beam = world.observe()
        self.assertTrue((beam[0, :LIGHT_END] > camera[0, :LIGHT_END]).any())
        np.testing.assert_array_equal(beam[:, LIGHT_END:], camera[:, LIGHT_END:])
        world.rearrange(np.ones(1, dtype=bool))
        self.assertTrue(np.isnan(world.show_light[0]))
        self.assertGreater(world.put_away[0], 0)
        self.assertLess(world.observe()[0, :LIGHT_END].max(), 0.15)
        for _ in range(16):
            world.step(np.array([[0, 0, 0, 0, 0]]))
        self.assertFalse(world.put_away.any())
        self.assertTrue((abs(world.centers - original) > 0.2).all())

    def test_delivery_tray_accepts_a_spool_on_release_independent_of_the_order(self):
        world = QuietDelivery(1, 72919, decision_model=None, caregiver=None)
        spool = (int(world.fault_site[0]) + 1) % 4
        tray = 1 - int(world.wanted_tray[0])
        initial_camera = world.observe()
        world.wanted_tray[0] ^= 1
        np.testing.assert_array_equal(initial_camera, world.observe())
        world.wanted_tray[0] ^= 1

        world.feet += world.centers[:, spool] - world.body_position
        grip = np.array([[0, 0, 0, 2, 0]])
        release = np.array([[0, 0, 0, 0, 0]])
        world.step(grip)
        world.step(grip)
        self.assertEqual(world.carrying[0], spool)
        world.feet += world.trays[:, tray] - world.body_position
        world.step(grip)
        self.assertAlmostEqual(world.centers[0, spool], world.body_position[0])
        for _ in range(4):
            world.step(release)
            if world.placed_at[0] >= 0:
                break
        self.assertEqual(world.placed_spool[0], spool)
        self.assertEqual(world.placed_tray[0], tray)
        self.assertEqual(world.tray_spool[0, tray], spool)
        self.assertEqual(world.carrying[0], -1)
        self.assertTrue(world.microphones[0].history.any())

    def test_handover_memory_retains_both_physical_observations(self):
        memory = SharedWork.start(torch.zeros(1, FRAME_SIZE), 6)
        nothing = torch.tensor([False])
        occurred = torch.tensor([True])
        holding = torch.randn_like(memory.remembered)
        landing = torch.randn_like(memory.remembered)
        memory.experience(holding, occurred, nothing)
        memory.experience(landing, nothing, occurred)
        torch.testing.assert_close(memory.remembered[:, 0], holding[:, 0])
        torch.testing.assert_close(memory.remembered[:, 1], landing[:, 1])
        self.assertTrue(memory.witnessed.all().item())

    def test_public_handover_memory_keeps_the_first_steady_view_until_the_next_pickup(self):
        memory = SharedWork.start(torch.zeros(1, FRAME_SIZE), 4)
        yes, no = torch.tensor([True]), torch.tensor([False])
        contact, steady, near_tray, landing, new_pickup = (torch.rand_like(memory.remembered) for _ in range(5))
        for view in (contact, steady, near_tray):
            memory.experience(view, yes, no, remember_pickup=True)
        memory.experience(landing, no, yes, remember_pickup=True)
        torch.testing.assert_close(memory.remembered[:, 0], steady[:, 0])
        torch.testing.assert_close(memory.remembered[:, 1], landing[:, 1])
        memory.experience(new_pickup, yes, no, remember_pickup=True)
        torch.testing.assert_close(memory.remembered[:, 0], new_pickup[:, 0])
        self.assertFalse(memory.witnessed[:, 1].item())

    def test_work_intent_can_follow_a_shared_view_or_let_go(self):
        attention = WorkAttention()
        context = torch.zeros(1, FRAME_SIZE)
        intent = WorkIntent.start(context)
        named = torch.randn_like(intent.query)
        held = torch.randn(1, 96)
        unknown = torch.zeros(1, dtype=torch.bool)
        available = ~unknown

        def confidence(kind):
            score = torch.full((1, 4), -10.)
            score[0, kind] = 10
            return score

        intent.hear(attention, named, confidence(SHARED), held, unknown, unknown)
        self.assertFalse(intent.active.item())
        intent.hear(attention, named, confidence(SHARED), held, available, unknown)
        self.assertTrue(intent.active.item())
        torch.testing.assert_close(intent.query, attention.recollection(held))
        intent.hear(attention, named, confidence(NAMED), held, available, unknown)
        torch.testing.assert_close(intent.query, named)
        intent.hear(attention, named, confidence(NAMED), held, available, available)
        self.assertFalse(intent.active.item())
        intent.hear(attention, named, confidence(NAMED), held, available, unknown)
        self.assertFalse(intent.active.item())
        intent.hear(attention, named, confidence(RELEASE), held, available, unknown)
        self.assertFalse(intent.active.item())

    def test_releasable_survey_hose_tracks_actual_grip_after_a_correction(self):
        class Caregiver:
            def decide(self, view):
                return MaraTurn("", "stay", "keep", "keep", "Wait for Ember to hold it", "work")

        room = SurveyRack(1, 72995, releasable_hose=True, decision_model=Caregiver(), caregiver=None)
        correct = int(room.fault_site[0])
        wrong = (correct + 1) % 4
        room.partner_site[0] = correct
        room.pending_tool[0] = room.fault[0]
        room.feet += room.centers[0, wrong] - room.body_position[0]
        close = np.array([[0, 0, 0, 2, 0]])
        open_jaw = np.array([[0, 0, 0, 0, 0]])
        room.step(close)
        room.step(close)
        self.assertEqual(room.connected[0], wrong)
        self.assertEqual(room.first_grip[0], 0)
        self.assertEqual(room.tool[0], -1)
        room.step(open_jaw)
        room.step(open_jaw)
        self.assertEqual(room.connected[0], -1)
        room.feet += room.centers[0, correct] - room.body_position[0]
        room.step(close)
        room.step(close)
        self.assertEqual(room.connected[0], correct)
        self.assertEqual(room.first_grip[0], 0)
        self.assertEqual(room.tool[0], room.fault[0])

    def test_followup_keeps_an_appearance_until_a_new_one_draws_attention(self):
        reference = Referent.start(torch.zeros(1, FRAME_SIZE), 3)
        quiet = torch.tensor([[-10., -10.]])
        write = torch.tensor([[10., -10.]])
        read = torch.tensor([[-10., 10.]])
        self.assertFalse(reference.openings(read)[1].item())
        field, _ = reference.openings(write)
        reference.keep(field, torch.tensor([[0.2, 0.4, 0.6]]))
        for _ in range(HISTORY_TICKS + 12):
            self.assertFalse(reference.openings(quiet)[1].item())
        self.assertTrue(reference.openings(read)[1].item())
        self.assertFalse(reference.openings(read)[1].item())
        torch.testing.assert_close(reference.held, torch.tensor([[0.2, 0.4, 0.6]]))
        field, _ = reference.openings(write)
        reference.keep(field, torch.tensor([[0.6, 0.4, 0.2]]))
        self.assertTrue(reference.openings(read)[1].item())
        torch.testing.assert_close(reference.held, torch.tensor([[0.6, 0.4, 0.2]]))

    def test_followup_question_arrives_after_the_reference_leaves_the_ear(self):
        class TutorVoice:
            def report(self, content):
                signal = 0.1 * np.sin(0.44 * np.arange(3 * TICK_SAMPLES, dtype=np.float32))
                return pcm(signal), np.zeros(TIME * BANDS, dtype=np.float32)

        lesson = {"reference": ["Look <side> of the <size> <color> one."],
                  "aside": ["I will wait here."], "description": ["What was it like?"]}
        room = FollowUpRack(1, 27419, lesson=lesson, decision_model=object(), caregiver=TutorVoice())
        delivered = [(room.clock, room.delivered[0].content)]
        command = np.zeros((1, 5), dtype=int)
        for _ in range(124):
            sensed, _, _ = room.step(command)
            if room.delivered[0]:
                delivered.append((room.clock, room.delivered[0].content))
        reference, aside, question = delivered
        self.assertGreater(question[0] - reference[0] - 3, HISTORY_TICKS)
        self.assertEqual(aside[1], b"I will wait here.")
        self.assertEqual(question[1], b"What was it like?")
        self.assertEqual(sensed.shape, (1, FRAME_SIZE))
        self.assertTrue(room.microphones[0].history.any())
        self.assertFalse(room.microphones[0].history[-2 * SLICES:].any())

    def test_survey_reorders_plate_view_and_translates_maras_actual_move(self):
        class Caregiver:
            def decide(self, view):
                return MaraTurn("", "stay", "keep", "none", "Survey the neighbors", "wait")

        room = SurveyRack(1, 1925, held_out=True, decision_model=Caregiver(), caregiver=None)
        view = room._observation(0)
        self.assertEqual(tuple(item.plate for item in view.rack.fittings), PLATES)
        self.assertEqual(len({item.signs for item in view.rack.fittings}), 1)
        source = room.anchor_site[0]
        anchor = 2 * room.sizes[0, source] + room.colors[0, source]
        self.assertIn((anchor, room.relative_side[0]), HELD)
        neighbor = source + 2 * room.relative_side[0] - 1
        self.assertEqual(room.fault_site[0], neighbor)
        plate = PLATES[room.plate_at[0, neighbor]]
        room._apply_turn(0, view, MaraTurn("", plate, "keep", "none", "Open that cover", "show"))
        self.assertEqual(room.partner_site[0], neighbor)
        self.assertFalse(view.rack.awaiting_report)

    def test_survey_pairs_swap_actual_neighbors_and_reserve_the_requested_combinations(self):
        visits = scenes(249, 16, held=True)
        self.assertEqual(set(zip(visits["anchor"], visits["direction"], strict=True)), HELD)
        self.assertTrue((visits["target"] != visits["other"]).all())
        self.assertTrue((visits["visible"] != visits["rearranged"]).any(axis=(1, 2)).all())
        self.assertTrue((visits["flashes"].sum(1) > 0).all())

    def test_supply_handle_opens_only_when_mara_reaches_it(self):
        observed = []

        class Caregiver:
            def decide(self, view):
                observed.append(view)
                return MaraTurn("", "stay", "keep", "none", "Help at the port", "supply")

        room = CareRack(1, 1887, assisted=True, access="ember", decision_model=Caregiver(), caregiver=None)
        room.feet += room.dispenser_x[0] - room.body_position[0]
        room.jaw[:] = 0.9
        command = np.array([[0, 0, 0, 2, 0]])
        room.step(command)
        self.assertTrue(room.pump_contact[0])
        self.assertFalse(room.supply_open()[0])
        self.assertEqual(room.transferred[0], 0)
        for _ in range(12):
            room.step(command)
            if room.transferred[0] > 0:
                break
        self.assertTrue(room.supply_open()[0])
        self.assertGreater(room.transferred[0], 0)
        self.assertFalse(hasattr(observed[-1], "reserve"))

    def test_matched_port_experiences_differ_in_private_sensation(self):
        opened, relief = try_port(1745, blocked=False)
        closed, change = try_port(1745, blocked=True)
        sensation = LIGHT_END + 6
        np.testing.assert_array_equal(np.delete(opened, sensation, axis=1), np.delete(closed, sensation, axis=1))
        self.assertGreater(relief, 0.25)
        self.assertLess(change, 0.04)

    def test_screen_hides_port_contact_and_its_turn_event_from_mara(self):
        class Caregiver:
            def decide(self, view):
                return MaraTurn("", "stay", "keep", "none", "Work beside the screen", "wait")

        room = WorkshopRack(1, 1887, inspection="size", assisted=True, screened_port=True,
                            decision_model=Caregiver(), caregiver=None)
        room.feet += room.dispenser_x[0] - room.body_position[0]
        before = room._turn_event(0)
        room.pump_contact[0] = 1
        unseen = room._observation(0)
        self.assertIsNone(unseen.ember_at_port)
        self.assertIsNone(unseen.ember_contacting_port)
        self.assertIsNone(unseen.supply_moving)
        self.assertEqual(room._turn_event(0), before)
        room.partner_x[:] = room.dispenser_x
        seen = room._observation(0)
        self.assertTrue(seen.ember_contacting_port)
        self.assertIn("gripping the supply port", seen.ember_activity)

    def test_inspection_and_supply_share_a_world_without_disclosing_bodily_state(self):
        class Caregiver:
            def decide(self, view):
                return MaraTurn("", "stay", "keep", "none", "Help at the port", "supply")

        room = WorkshopRack(1, 1887, inspection="color", assisted=True, decision_model=Caregiver(), caregiver=None)
        initial = room._observation(0)
        self.assertEqual({detail for detail, _ in initial.inspection_window}, {"size", "condition"})
        self.assertTrue(initial.assisted_port)
        self.assertFalse(initial.holding_handle)
        self.assertNotIn("sensation", vars(initial))
        self.assertNotIn("reserve", vars(initial))
        room.feet += room.dispenser_x[0] - room.body_position[0]
        room.jaw[:] = 0.9
        for _ in range(12):
            room.step(np.array([[0, 0, 0, 2, 0]]))
            if room.transferred[0] > 0:
                break
        drawing = room._observation(0)
        self.assertTrue(drawing.holding_handle and drawing.supply_moving)
        self.assertIn("supply port", drawing.ember_activity)
        self.assertEqual(drawing.inspection_window, initial.inspection_window)

    def test_inspection_window_keeps_one_detail_and_the_fault_position_hidden(self):
        observed = []

        class Caregiver:
            def decide(self, view):
                observed.append(view)
                return MaraTurn("", "stay", "keep", "none", "Ask for a missing detail", "wait")

        world = InspectionRack(1, 1871, inspection="color", decision_model=Caregiver(), caregiver=None)
        view = observed[0]
        self.assertEqual({name for name, _ in view.inspection_window}, {"size", "condition"})
        self.assertTrue(view.rack.awaiting_report)
        self.assertEqual({fitting.signs for fitting in view.rack.fittings}, {"details hidden by divider"})
        self.assertEqual(world.partner_site[0], -1)

    def test_sustained_voice_drive_starts_only_one_utterance(self):
        drive = SpeechDrive()
        commands = [False, True, True, True, False, True]
        self.assertEqual([drive.advance(active) for active in commands], [False, True, False, False, False, True])

    @torch.inference_mode()
    def test_stream_experience_uses_only_the_received_sound_history(self):
        actor = StreamExperience().eval()
        camera = torch.zeros(1, FRAME_SIZE)
        sound = torch.zeros(1, 2 * SLICES, STREAM_BANDS)
        light, confidence = actor.look_ahead(camera, sound)
        self.assertEqual(tuple(light.shape), (1, LIGHT_END))
        self.assertEqual(tuple(confidence.shape), (1,))
        self.assertTrue(0 <= confidence.item() <= 1)

    @torch.no_grad()
    def test_sound_group_can_shift_with_the_received_samples(self):
        pool = SoundGroups(4, 4, adaptive=True)
        pool.focus.weight[0, 0, 1] = 1
        sound = torch.zeros(2, pool.focus.in_channels, 13)
        sound[0, 0, 4] = -2
        sound[1, 0, 4] = 2
        weights = pool.weights(sound)
        self.assertLess(weights[0, 1].argmax().item(), weights[1, 1].argmax().item())
        self.assertEqual(weights[:, 0, :4].count_nonzero().item(), 0)
        torch.testing.assert_close(weights.sum(-1), torch.ones(2, 4))

    @torch.inference_mode()
    def test_grouped_ear_accepts_silence_and_continuous_sound_at_two_scales(self):
        actor = GroupedExperience().eval()
        camera = torch.zeros(2, FRAME_SIZE)
        sound = torch.zeros(2, 60 * SLICES, STREAM_BANDS)
        sound[1, -4 * SLICES:, 10:20] = 0.5
        short, long = actor.group_sound(sound)
        self.assertEqual(short.size(1), 50)
        self.assertEqual(long.size(1), 17)
        self.assertFalse(torch.equal(short[0], short[1]))
        self.assertFalse(torch.equal(long[0], long[1]))
        fine_spans, broad_spans = actor.pooling_spans(sound)
        self.assertEqual(fine_spans.shape, (2, 50, 2))
        self.assertEqual(broad_spans.shape, (2, 17, 2))
        fixed = GroupedExperience(adaptive=False).eval()
        self.assertEqual(fixed.pooling_spans(sound)[1].shape, (2, 17, 2))
        light, confidence = actor.look_ahead(camera, sound)
        self.assertEqual(light.shape, (2, LIGHT_END))
        self.assertTrue(light.isfinite().all() and confidence.isfinite().all())

    @torch.no_grad()
    def test_request_intent_changes_expression_context_without_changing_sensory_memory(self):
        actor = GroupedExperience()
        remembered = torch.zeros(2, 4, actor.summary.size(-1))
        self.assertIs(actor.intend_to_ask(remembered), remembered)
        actor.add_request_intent()
        asking = actor.intend_to_ask(remembered)
        self.assertEqual(asking.shape, remembered.shape)
        self.assertGreater(asking.count_nonzero().item(), 0)
        self.assertEqual(remembered.count_nonzero().item(), 0)

    def test_hose_routing_depends_on_the_fitting_ember_grips(self):
        scenes = np.array([[0, 0, 0], [1, 1, 1]])
        room = HoseRack(232, scenes)
        self.assertTrue(np.all(room.tool == -1))
        grip = room.partner_site.copy()
        grip[0] = (grip[0] + 1) % 4
        room._on_first_grip(np.ones(2, dtype=bool), grip)
        np.testing.assert_array_equal(room.tool, [-1, 1])

    def test_microphone_advances_through_sound_and_silence_in_order(self):
        speaker, ear = Mouth(), Microphone()
        samples = np.sin(np.arange(TICK_SAMPLES + 100, dtype=np.float32) / 8)
        speaker.enqueue(samples)
        self.assertFalse(ear.history.any())
        first = speaker.advance()
        np.testing.assert_array_equal(first, samples[:TICK_SAMPLES])
        instant = ear.advance(first)[-SLICES:].copy()
        second = speaker.advance()
        self.assertFalse(speaker.speaking)
        np.testing.assert_array_equal(second[:100], samples[-100:])
        np.testing.assert_array_equal(second[100:], 0)
        expected = spectrum(np.concatenate((np.zeros(WINDOW - HOP, dtype=np.float32), first, second)))
        observed = ear.advance(second)
        np.testing.assert_allclose(observed[-2 * SLICES:], expected)
        np.testing.assert_array_equal(observed[-2 * SLICES:-SLICES], instant)

    def test_streaming_mara_receives_a_report_after_its_sound_arrives(self):
        class Caregiver:
            def decide(self, view):
                return MaraTurn("", "stay", "keep", "none", "Listen", "wait")

        received = []

        def recognize(audio):
            received.append(audio)
            return b"A small red fitting is leaking."

        world = StreamMaraBench(1, 2076, access="ember", decision_model=Caregiver(), caregiver=None,
                                recognize=recognize)
        wave = np.full(TICK_SAMPLES * 2 + 40, 0.25, dtype=np.float32)
        world.speak(0, wave)
        drives = np.array([[0, 0, 0, 1, 0]])
        for _ in range(2):
            world.step(drives)
            self.assertFalse(received)
            self.assertEqual(world.latest[0], "")
        world.step(drives)
        self.assertEqual(world.latest[0], "A small red fitting is leaking.")
        self.assertEqual(len(received), 1)
        self.assertTrue(received[0].startswith(b"RIFF"))

    @torch.inference_mode()
    def test_experience_writer_cannot_read_future_bytes(self):
        torch.set_num_threads(1)
        model = Experience().eval()
        frame = torch.zeros(1, 3, FRAME_SIZE)
        acoustic = torch.zeros(1, TIME * BANDS)
        remembered, hidden = model.remember(frame, acoustic)
        first = torch.tensor([[BEGIN, *b"hel"]])
        changed = torch.tensor([[BEGIN, *b"hew"]])
        normal = model.write_logits(remembered, hidden, first)
        alternate = model.write_logits(remembered, hidden, changed)
        torch.testing.assert_close(normal[:, :3], alternate[:, :3])
        self.assertFalse(torch.equal(normal[:, 3], alternate[:, 3]))

    def test_mara_reveals_a_selected_fitting_after_reaching_it(self):
        class Demonstrator:
            def decide(self, view):
                fittings = view.rack.fittings
                target = next(fitting for fitting in fittings if fitting.signs != "still and dry")
                if view.present_utterance:
                    target = next(fitting for fitting in fittings if fitting != target)
                return MaraTurn("Watch this fitting.", target.plate, "keep", "seal", "Show a sign", "show")

        with patch("hearth.english.ear.CaregiverVoice", autospec=True) as voice:
            voice.report.return_value = b"recording", np.zeros(TIME * BANDS, dtype=np.float32)
            world = MaraBench(1, 130, decision_model=Demonstrator(), caregiver=voice, access="partner")
            self.assertFalse(world._visible_faults()[0])
            rest = np.array([[0, 0, 0, 1, 0]])
            for _ in range(9):
                world.step(rest)
            self.assertTrue(world._visible_faults()[0])
            self.assertTrue(world._visible_partner()[0])
            self.assertEqual(world.tool[0], -1)
            world.receive_from_ember([b"Can you show me another one?"])
            for _ in range(17):
                world.step(rest)
                if world._open_covers()[0]:
                    break
            self.assertTrue(world._open_covers()[0])
            self.assertFalse(world._visible_faults()[0])

    def test_mara_remembers_a_job_without_receiving_the_hidden_fault(self):
        seen = []

        class Companion:
            def decide(self, view):
                seen.append(view)
                return MaraTurn("Can you tell me what you see?", "stay", "keep", "none", "Listen to Ember", "wait")

        with patch("hearth.english.ear.CaregiverVoice", autospec=True) as voice:
            voice.report.return_value = b"recording", np.zeros(TIME * BANDS, dtype=np.float32)
            world = MaraBench(1, 130, decision_model=Companion(), caregiver=voice, access="ember")
            world.receive_from_ember([b"I can see a leak."])
            rest = np.array([[0, 0, 0, 1, 0]])
            first_job = world.job[0]
            for _ in range(int(world.deadline[0]) + 6):
                world.step(rest)
                if world.job[0] != first_job:
                    break
            self.assertGreater(world.job[0], first_job)
        self.assertEqual(seen[0].rack.heard, "")
        self.assertEqual(seen[1].heard, "I can see a leak.")
        self.assertEqual(seen[-1].goal, "Listen to Ember")
        self.assertEqual(seen[-1].rack.heard, "")
        self.assertTrue(seen[-1].earlier_jobs[0].heard_at_end.startswith("The pump stopped"))
        self.assertTrue(all(f.signs == "details hidden by divider" for f in seen[-1].rack.fittings))

    def test_four_fittings_require_size_and_color_to_identify(self):
        room = InventoryBench(12, 981083, access="ember")
        self.assertTrue(all(len(set(zip(sizes, colors, strict=True))) == 4
                            for sizes, colors in zip(room.sizes, room.colors, strict=True)))
        view = rack_view(room, 0)
        self.assertTrue(all(fitting.signs == "details hidden by divider" for fitting in view.fittings))
        self.assertIsNone(room._read_report(0, b"The red fitting is leaking."))
        self.assertIsNone(room._read_report(0, b"The small red fitting is not leaking."))
        site, tool = room._read_report(0, b"The small red fitting is leaking.")
        self.assertEqual((room.sizes[0, site], room.colors[0, site], tool), (0, 0, 0))

    def test_inventory_language_can_be_swapped_without_altering_sight(self):
        usual = InventoryBench(8, 6482, access="partner", withheld_only=True)
        swapped = InventoryBench(8, 6482, access="partner", withheld_only=True, size_swap=True)
        self.assertTrue(np.all(usual.fault == 1))
        slots = np.arange(usual.count), usual.fault_site
        self.assertTrue(np.all(usual.sizes[slots] == 1) and np.all(usual.colors[slots] == 0))
        np.testing.assert_array_equal(usual.physical_view(), swapped.physical_view())
        np.testing.assert_array_equal(usual.fault_site, swapped.fault_site)
        self.assertFalse(np.array_equal(usual.heard, swapped.heard))

    def test_llm_caregiver_acts_on_audible_report_with_no_view_of_fault(self):
        model = type("Adult", (), {})()
        seen = []

        def decide(view):
            seen.append(view)
            if not view.heard:
                return CaregiverTurn("Which one is rattling?", "this", "keep", "free")
            return CaregiverTurn("I'll check the unlit one.", "other", "keep", "free")

        model.decide = decide
        with patch("hearth.english.ear.CaregiverVoice", autospec=True) as voice:
            voice.report.return_value = b"recording", np.zeros(TIME * BANDS, dtype=np.float32)
            world = ModelCaregiverBench(1, 130, decision_model=model, caregiver=voice, access="ember")
            self.assertEqual(world.partner_site[0], -1)
            self.assertEqual(world.tool[0], -1)
            self.assertEqual(seen[0].left, "details hidden by divider")
            self.assertEqual(seen[0].right, "details hidden by divider")
            self.assertEqual(seen[0].heard, "")
            world.receive_from_ember([b"The one the lamp overlooks is making a racket."])
            world.step(np.array([[0, 0, 0, 1, 0]]))
        self.assertEqual(seen[1].heard, "The one the lamp overlooks is making a racket.")
        self.assertEqual(world.partner_site[0], 1 - world.pointed[0])
        self.assertEqual(world.tool[0], 1)

    def test_words_and_pointing_light_can_change_independently(self):
        normal = ReferenceBench(12, 421)
        swapped_words = ReferenceBench(12, 421, word_swap=True)
        swapped_lamp = ReferenceBench(12, 421, light_swap=True)
        np.testing.assert_array_equal(normal.fault_site, swapped_words.fault_site)
        np.testing.assert_array_equal(normal.fault_site, swapped_lamp.fault_site)
        np.testing.assert_array_equal(normal.physical_view(), swapped_words.physical_view())
        np.testing.assert_array_equal(normal.heard, swapped_lamp.heard)
        self.assertFalse(np.array_equal(normal.heard, swapped_words.heard))
        self.assertFalse(np.array_equal(normal.physical_view(), swapped_lamp.physical_view()))

    def test_inspection_reveals_the_fault_only_after_the_caregiver_reaches(self):
        closed = ReferenceBench(8, 723)
        teaching = ReferenceBench(8, 723, open_inspection=True)
        np.testing.assert_array_equal(closed.observe(), teaching.observe())
        rest = np.broadcast_to((0, 0, 0, 1, 0), (8, 5))
        for _ in range(8):
            still_hidden, _, _ = closed.step(rest)
            inspected, _, _ = teaching.step(rest)
        self.assertFalse(np.array_equal(still_hidden[:, :LIGHT_END], inspected[:, :LIGHT_END]))

    def test_same_report_refers_to_whichever_fitting_is_lit(self):
        world = ReportingBench(2, 514, access="ember")
        world.pointed[:] = [1, 0]
        world.receive_from_ember([b"This one is leaking.", b"This one is leaking."])
        np.testing.assert_array_equal(world.partner_site, [1, 0])
        self.assertTrue(np.all(world.work == 0))

    def test_question_gives_no_answer_or_motion_to_the_caregiver(self):
        quiet = ReportingBench(8, 432, access="ember")
        asks = ReportingBench(8, 432, access="ember", question_rate=1)
        np.testing.assert_array_equal(quiet.physical_view(), asks.physical_view())
        np.testing.assert_array_equal(quiet.fault_site, asks.fault_site)
        self.assertTrue(all(question is not None and question.content.endswith(b"?") for question in asks.delivered))
        self.assertTrue(np.all(asks.partner_site == -1))

    def test_words_change_listener_without_changing_the_world_fact(self):
        first = ListeningWorld(5, 14)
        altered = ListeningWorld(5, 14, swapped=True)
        quiet = ListeningWorld(5, 14, quiet=True)
        for alternate in (quiet, altered):
            np.testing.assert_array_equal(first.observe()[:, :FRAME_SIZE], alternate.observe()[:, :FRAME_SIZE])
            np.testing.assert_array_equal(first.fault_site, alternate.fault_site)
            self.assertFalse(np.array_equal(first.heard, alternate.heard))

    def test_recognized_literal_report_affects_caregiver_without_refilling_canister(self):
        ordinary = EnglishWorkshop(1, 35, access="ember")
        blocked = EnglishWorkshop(1, 35, access="ember", muted=True)
        self.assertIsNone(interpret(b"The red canister is not jammed."))
        self.assertIsNone(interpret(b"red blue jammed canister"))
        for world in (ordinary, blocked):
            world.receive_from_ember([b"The red canister is jammed."])
            self.assertTrue(world.active[0])
            self.assertEqual(world.work[0], 0)
        self.assertEqual(ordinary.partner_site[0], int(ordinary.colors[0, 0] != 0))
        self.assertEqual(ordinary.tool[0], 1)
        self.assertEqual(blocked.partner_site[0], -1)

    def test_text_motor_waits_for_the_policy_and_preserves_movement(self):
        device = torch.device("cpu")
        policy = Conversation()
        world = ListeningWorld(1, 42, access="ember")
        control = ListeningWorld(1, 42, access="ember")
        motor = TextMotor(policy.writer, world, device)
        rest = torch.tensor([[0, 0, 0, 1, 0]])
        writing = rest.clone()
        writing[0, 4] = 1
        phrase = b"The red canister is leaking."
        with patch.object(policy.writer, "utter", return_value=([phrase], None)) as express:
            for _ in range(8):
                motor.advance(rest)
                control.step(rest.numpy())
            express.assert_not_called()
            self.assertEqual(motor.emitted, [b""])
            motor.advance(writing)
            control.step(rest.numpy())
            express.assert_called_once()
            self.assertEqual(motor.emitted, [phrase])
            self.assertEqual(world.received[0], 1)
            np.testing.assert_array_equal(world.feet, control.feet)

    def test_caregiver_receives_only_what_its_acoustic_ear_recognizes(self):
        utterance = b"The red canister is leaking."
        heard = b"The blue canister is jammed."
        world = ListeningWorld(1, 42, access="ember")
        with patch("hearth.english.air.Voice", autospec=True) as voice, patch.object(world, "receive_from_ember") as accept:
            voice.express.return_value = [np.zeros(512)]

            def recognize(audio):
                self.assertTrue(audio.startswith(b"RIFF"))
                self.assertNotIn(utterance, audio)
                return heard

            channel = SoundLink(voice, recognize, world)
            channel.send([utterance])
            accept.assert_called_once_with([heard])

    def test_ember_hears_sound_without_receiving_the_caregiver_words(self):
        levels = np.linspace(0, 1, TIME * BANDS, dtype=np.float32)
        with patch("hearth.english.ear.CaregiverVoice", autospec=True) as voice:
            voice.report.return_value = b"recording", levels
            audible = AuditoryWorld(3, 35, caregiver=voice)
            quiet = AuditoryWorld(3, 35, caregiver=voice, quiet=True)
        self.assertTrue(audible.heard.any())
        self.assertEqual(audible.observe().shape, (3, FRAME_SIZE + TIME * BANDS))
        np.testing.assert_array_equal(audible.observe()[:, FRAME_SIZE:], np.tile(levels, (3, 1)))
        self.assertFalse(quiet.observe()[:, FRAME_SIZE:].any())
        np.testing.assert_array_equal(audible.observe()[:, :FRAME_SIZE], quiet.observe()[:, :FRAME_SIZE])

    def test_supply_can_fail_without_a_change_in_what_the_body_touches(self):
        active = ListeningWorld(1, 42, manual_supply=True)
        blocked = ListeningWorld(1, 42, manual_supply=True, blocked_supply=True)
        for world in (active, blocked):
            world.reserve[:] = 31
            world.sensation[:] = 0.85
            world.feet[:] = world.dispenser_x[0] + np.array([-0.13, 0.13])
            world.jaw[:] = 0.8
        np.testing.assert_array_equal(active.observe(), blocked.observe())
        for world in (active, blocked):
            world.step(np.array([[0, 0, 0, 1, 0]]))
            self.assertEqual(world.pump_contact[0], 1)
        self.assertGreater(active.reserve[0], blocked.reserve[0])
        self.assertLess(active.sensation[0], blocked.sensation[0])

    def test_inspector_continues_saved_state_and_ignores_duplicate_controls(self):
        torch.set_num_threads(1)
        trainer = Training(3, 18, 127, torch.device("cpu"))
        trainer.gather(5)
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "ember.pt"
            save(checkpoint, trainer)
            session = Session(checkpoint, 0, "mixed", life=1)
            original = session.frame()
            self.assertEqual(original["tick"], trainer.world.clock)
            self.assertEqual(original["ember"]["feet"], trainer.world.feet[1].tolist())
            with ThreadingHTTPServer(("127.0.0.1", 0), handler(session, "observer-test")) as server:
                thread = Thread(target=server.serve_forever, daemon=True)
                thread.start()
                url = f"http://127.0.0.1:{server.server_port}"
                try:
                    with self.assertRaises(HTTPError) as unauthorized:
                        urlopen(f"{url}/state", timeout=3)
                    self.assertEqual(unauthorized.exception.code, 401)
                    headers = {"Content-Type": "application/json", "Authorization": "Bearer observer-test"}
                    payload = json.dumps({"op": "step", "revision": original["revision"]}).encode()
                    for _ in range(2):
                        with urlopen(Request(f"{url}/control", payload, headers), timeout=3) as response:
                            current = json.load(response)["frame"]
                        self.assertEqual(current["tick"], original["tick"] + 1)
                finally:
                    server.shutdown()
                    thread.join()
            destination = Path(directory) / "replay.html"
            recording(session, destination, 3)
            self.assertIn('id="recording"', destination.read_text())
            self.assertNotIn('src="/app.js"', destination.read_text())
