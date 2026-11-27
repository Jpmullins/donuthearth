import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from hearth.__main__ import load_checkpoint, save_checkpoint
from hearth.learning import FRAME_SIZE, SPEECH_START, TEXT_BYTES, experienced_value, sensory_frame
from hearth.training import Training
from hearth.workshop import ACROSS, CALL, READY, Action, Layout, Workshop


class WorkshopTests(unittest.TestCase):
    def test_same_view_and_bearing_can_come_with_different_words(self):
        here = Workshop(4, opening=Layout(0, 2, 1, True, True, 2, False))
        across = Workshop(4, opening=Layout(0, -2, 1, True, True, 2, False, True))
        first, second = here.observe(), across.observe()
        self.assertEqual(first.speech.payload, CALL)
        self.assertEqual(second.speech.payload, ACROSS)
        self.assertEqual(first.speech.bearing, second.speech.bearing)
        self.assertEqual(replace(first, speech=None), replace(second, speech=None))
        across.step(Action.LEFT)
        arrival = across.step(Action.LEFT)
        self.assertTrue(arrival.across[2])

    def test_premature_claim_does_not_move_the_load(self):
        opening = Layout(0, 1, 1, True, True, 3, True)
        early = Workshop(13, opening=opening)
        received = early.step(Action.RIGHT)
        self.assertEqual(received.speech.payload, READY)
        self.assertEqual(received.load, 4)
        self.assertEqual(early.step(Action.RELEASE).sound, 1)
        self.assertEqual(early.last_result.outcome, "spill")

        careful = Workshop(13, opening=opening)
        careful.step(Action.RIGHT)
        for _ in range(3):
            received = careful.step(Action.WAIT)
        self.assertEqual(received.load, 2)
        self.assertEqual(careful.step(Action.RELEASE).sound, 2)
        self.assertEqual(careful.last_result.outcome, "handoff")

    def test_as_receiver_ember_changes_the_partner_through_its_utterance(self):
        receiver = Workshop(13, opening=Layout(0, 1, 1, False, True, 3, False))
        receiver.step(Action.RIGHT)
        shared = receiver.step(Action.GRIP)
        self.assertEqual(shared.speech.payload, READY)
        self.assertEqual(shared.load, 2)
        self.assertEqual(receiver.step(Action.WAIT).load, 2)
        self.assertEqual(receiver.step(Action.SPEAK).load, 4)
        self.assertEqual(receiver.step(Action.RELEASE).sound, 2)
        self.assertEqual(receiver.last_result.outcome, "handoff")

    def test_hidden_reserve_is_absent_from_identical_delivered_observations(self):
        full, low = Workshop(51), Workshop(51)
        low.reserve = 55.0
        self.assertEqual(full.observe(), low.observe())
        full_view = full.step(Action.WAIT)
        low_view = low.step(Action.WAIT)
        self.assertEqual(full_view, low_view)
        self.assertEqual(experienced_value(full_view), experienced_value(low_view))
        for _ in range(7):
            full_view = full.step(Action.WAIT)
            low_view = low.step(Action.WAIT)
        self.assertNotEqual(full_view.sensation, low_view.sensation)

    def test_sensory_frame_preserves_bytes_and_local_bearing(self):
        world = Workshop(3, opening=Layout(0, -1, 1, True, True, 2, False))
        frame = sensory_frame(world.observe(), -1)
        self.assertEqual(len(frame), FRAME_SIZE)
        self.assertEqual(frame[SPEECH_START - 2:SPEECH_START], (1.0, -1.0))
        self.assertEqual(bytes(frame[SPEECH_START:SPEECH_START + TEXT_BYTES]).rstrip(b"\0"), CALL)

    def test_checkpoint_resumes_world_memory_optimizer_and_actions(self):
        torch.set_num_threads(1)
        device = torch.device("cpu")
        learner = Training(8, 3, device)
        world = learner.worlds[0]
        world.step(Action.CALL_FOR_SERVICE)
        learner.last_actions[0] = Action.CALL_FOR_SERVICE.value
        self.assertIsNotNone(world.service_at)
        rollout, _ = learner.collect(3)
        learner.optimize(rollout)
        self.assertIsNotNone(world.service_at)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ember.pt"
            save_checkpoint(path, learner)
            resumed = Training.restore(load_checkpoint(path), device)
        first, first_jobs = learner.collect(12)
        second, second_jobs = resumed.collect(12)
        self.assertEqual(first_jobs, second_jobs)
        torch.testing.assert_close(first.actions, second.actions, rtol=0, atol=0)
        torch.testing.assert_close(first.frames, second.frames, rtol=0, atol=0)
        torch.testing.assert_close(first.memory, second.memory, rtol=0, atol=0)
        self.assertEqual(learner.optimize(first), resumed.optimize(second))
        self.assertEqual(learner.steps, resumed.steps)
        for actual, expected in zip(learner.model.parameters(), resumed.model.parameters(), strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_hidden_reserve_is_absent_from_the_neural_input(self):
        world = Workshop(8)
        before = sensory_frame(world.observe(), -1)
        world.reserve = 38.0
        self.assertEqual(before, sensory_frame(world.observe(), -1))


if __name__ == "__main__":
    unittest.main()
