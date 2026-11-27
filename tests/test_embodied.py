import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from hearth.embodied.__main__ import read, save
from hearth.embodied.model import muscle_drives
from hearth.embodied.train import Training
from hearth.embodied.world import FRAME_SIZE, Conditions, Workshop


def drive(length=0, foot_a=0, foot_b=0, jaw=1, voice=0):
    return np.array([[length, foot_a, foot_b, jaw, voice]], dtype=np.int64)


class BodyTests(unittest.TestCase):
    def test_channels_decode_every_leg_combination(self):
        commands = torch.stack((torch.arange(12), torch.zeros(12, dtype=torch.long),
                                torch.zeros(12, dtype=torch.long)), dim=-1)
        settings = {tuple(row[:3]) for row in muscle_drives(commands).tolist()}
        self.assertEqual(settings, {(length, left, right) for length in range(3) for left in range(2)
                                    for right in range(2)})

    def test_sustained_posture_does_not_walk_but_repeated_foot_contact_can(self):
        still, moves = Workshop(1, 2), Workshop(1, 2)
        initial = float(moves.body_position[0])
        for _ in range(14):
            still.step(drive(2, 1, 0))
        self.assertLess(float(still.body_position[0]) - initial, 0.45)
        motion = (drive(2, 1, 0),) * 3 + (drive(0, 0, 1),) * 3
        for _ in range(2):
            for muscles in motion:
                moves.step(muscles)
        self.assertGreater(float(moves.body_position[0]) - initial, 1.0)

    def test_world_truth_does_not_reach_the_occluded_sensory_frame(self):
        first, other = Workshop(1, 5), Workshop(1, 5)
        conditions = Conditions(access="partner", mask_partner_voice=True)
        first.configure(conditions, opening=True)
        other.configure(conditions, opening=True)
        other.fault_site[0] = 1 - first.fault_site[0]
        other.fault[0] = 1 - first.fault[0]
        other.reserve[0] = 40
        self.assertEqual(first.observe().shape, (1, FRAME_SIZE))
        np.testing.assert_array_equal(first.observe(), other.observe())

    def test_muted_voice_does_not_reach_partner_and_garbled_report_can_be_repaired(self):
        world = Workshop(1, 13)
        world.configure(Conditions(access="ember", garble_first=True), opening=True)
        site = int(world.fault_site[0])
        color = int(world.colors[0, site])
        fault = int(world.fault[0])
        # Test apparatus generates two acoustic pulses. The learner never sees this convention.
        instrument = (2, 0, 3, 1)
        first = 1 + instrument.index(world.lexicon[color])
        second = 1 + instrument.index(world.lexicon[2 + fault])
        world.step(drive(voice=first))
        world.step(drive(voice=second))
        self.assertEqual(world.partner_site[0], 1 - site)
        world.step(drive(voice=first))
        world.step(drive(voice=second))
        self.assertTrue(world.repaired[0])
        self.assertEqual(world.partner_site[0], site)
        self.assertEqual(world.tool[0], fault)

        silent = Workshop(1, 13)
        silent.configure(Conditions(access="ember", mute_ember=True), opening=True)
        silent.step(drive(voice=first))
        silent.step(drive(voice=second))
        self.assertGreater(silent.own_voice.max(), 0)
        self.assertEqual(silent.received[0], 0)
        self.assertEqual(silent.partner_site[0], -1)

    def test_movement_and_jaw_motor_can_cause_a_physical_repair(self):
        world = Workshop(1, 4)
        world.configure(Conditions(access="shared", spacing=0.53, timeout=70), opening=True)
        target = world.centers[0, world.fault_site[0]]
        needed = world.fault[0]
        done = False
        for _ in range(60):
            change = target - world.body_position[0]
            gap = world.feet[0, 1] - world.feet[0, 0]
            extending = gap < 0.80
            anchor_a = int((change > 0) == extending)
            if abs(change) > 0.22:
                command = drive(2 if extending else 0, anchor_a, 1 - anchor_a)
            else:
                jaw = 2 if world.jaw[0] < (0.50 if needed == 0 else 0.87) else 1
                command = drive(int(round((gap - 0.26) / 0.46)), 1, 1, jaw)
            _, _, audit = world.step(command)
            if audit["done"][0]:
                done = bool(audit["finished"][0])
                break
        self.assertTrue(done)

    def test_checkpoint_continues_neural_memory_body_and_learning(self):
        torch.set_num_threads(1)
        device = torch.device("cpu")
        first = Training(5, 3, 127, device)
        first.set_challenge()
        rollout, _ = first.gather(13)
        first.train_batch(rollout)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "resume.pt"
            save(path, first)
            other = Training.restore(read(path), device)
        ahead, _ = first.gather(13)
        resumed, _ = other.gather(13)
        torch.testing.assert_close(ahead.senses, resumed.senses, rtol=0, atol=0)
        torch.testing.assert_close(ahead.drives, resumed.drives, rtol=0, atol=0)
        self.assertEqual(first.train_batch(ahead), other.train_batch(resumed))
        for a, b in zip(first.agent.parameters(), other.agent.parameters(), strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
