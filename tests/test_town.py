from unittest import TestCase

import numpy as np

from hearth.english.voice import pcm
from hearth.english.hearing_stream import BANDS, SLICES
from hearth.town import Town
from hearth.town_hearing import BLANK, Utterance, decode
from hearth.town_people import Neighbors
from hearth.town_reading import Lessons, public_count


class TownTests(TestCase):
    def test_ear_collects_sound_without_a_speaker_event(self):
        boundary = Utterance()
        silent = np.zeros((SLICES, BANDS), dtype=np.float32)
        tone = silent.copy()
        tone[:, 10] = 0.3
        for _ in range(12):
            self.assertIsNone(boundary.listen(silent))
        for _ in range(5):
            self.assertIsNone(boundary.listen(tone))
        for _ in range(3):
            self.assertIsNone(boundary.listen(silent))
        captured = boundary.listen(silent)
        self.assertEqual(captured.shape, (11 * SLICES, BANDS))
        self.assertEqual(np.count_nonzero(captured), 5 * SLICES)
        self.assertEqual(decode([97, 97, BLANK, 97, 98, 98]), b"aab")

    def test_paired_ledger_trials_change_the_visible_outcome_under_identical_words(self):
        correct, altered = Lessons(3125891).pairs(24)
        for first, second in zip(correct, altered, strict=True):
            self.assertEqual(first.question, second.question)
            np.testing.assert_array_equal(first.seen[0], second.seen[0])
            self.assertNotEqual(public_count(first.seen[1]), public_count(second.seen[1]))
            self.assertEqual((first.reply, second.reply), ("Yes", "No"))

    def test_walls_keep_the_market_out_of_the_square_view_and_block_sound(self):
        world = Town(935603)
        self.assertEqual(world.local(np.array((15, 9))).things, ())
        self.assertEqual(sum(n for _, n in world.local(np.array((24, 5))).things), 6)
        self.assertFalse(world.can_hear(np.array((24, 5)), np.array((24, 9))))
        self.assertTrue(world.can_hear(np.array((21, 5)), np.array((18, 5))))
        world.position[:] = (19, 3)
        world.lamp = np.array((21, 3))
        self.assertFalse(world.observe().glow.any())

    def test_walking_collides_with_a_wall_and_gripping_bread_relaxes_discomfort(self):
        world = Town(293999)
        world.position[:] = (8.8, 3)
        for _ in range(15):
            world.step(2, 0)
        self.assertLess(world.ember[0], 9.5)
        self.assertTrue(world.bump)
        for i in range(len(world.items)):
            if world.items[i].name == "bread":
                bread = world.items[i]
                break
        world.position[:] = bread.position
        world.reserve[:] = 38
        world.sensation = 0.75
        for _ in range(8):
            world.step(0, 1)
        sensed = world.observe()
        self.assertTrue(bread.eaten)
        self.assertGreater(world.reserve[0], 60)
        self.assertLess(world.sensation, 0.65)
        self.assertFalse(hasattr(sensed, "reserve"))
        self.assertFalse(hasattr(sensed, "position"))

    def test_local_speech_delivers_words_only_to_residents_who_could_hear(self):
        class Voice:
            def report(self, text):
                audio = 0.2 * np.sin(np.arange(4_000, dtype=np.float32) * 0.08)
                return pcm(audio), None

        world = Town(73591)
        world.position[:] = (24, 9)
        neighbors = Neighbors(world, None, Voice())
        try:
            neighbors.residents[0].position[:] = (24, 5)
            neighbors.residents[1].position[:] = (25, 5)
            neighbors.residents[2].position[:] = (24, 9)
            neighbors.speak("Mara", neighbors.residents[0].position, "Two apples are on my table.")
            for _ in range(4):
                world.step(0, 0, neighbors.advance())
            self.assertIn(("Mara", "Two apples are on my table."), neighbors.residents[1].heard)
            self.assertEqual(list(neighbors.residents[2].heard), [])
            self.assertFalse(world.observe().hearing.any())
        finally:
            neighbors.close()

    def test_a_resident_can_carry_stock_from_the_market_to_the_square(self):
        world = Town(935603)
        neighbors = Neighbors(world, None, None)
        try:
            iona = neighbors.residents[1]
            item = world.items[5]
            iona.position[:] = item.position
            start = iona.position.copy()
            neighbors.apply(iona, {"goal": "Share produce", "walk": "Square", "take": item.name,
                                   "put_down": False, "note": "", "lantern": "keep", "say": ""})
            self.assertEqual(item.holder, "Iona")
            neighbors.advance()
            self.assertGreater(np.linalg.norm(iona.position - start), 0.05)
            self.assertLess(np.linalg.norm(iona.position - start), 0.2)
            np.testing.assert_allclose(item.position, iona.position)
            for _ in range(145):
                neighbors.advance()
            self.assertEqual(world.streets.name_at(iona.position), "Square")
            neighbors.apply(iona, {"goal": "Share produce", "walk": "stay", "take": "", "put_down": True,
                                   "note": "Fruit for the square", "lantern": "keep", "say": ""})
            self.assertIsNone(item.holder)
            self.assertEqual(world.streets.name_at(item.position), "Square")
            self.assertTrue(any("Fruit for the square" in note for note in world.visible_text(world.ember)))
        finally:
            neighbors.close()

    def test_mara_can_return_to_where_she_saw_ember_after_losing_sight(self):
        world = Town(935603)
        neighbors = Neighbors(world, None, None)
        try:
            mara = neighbors.residents[0]
            neighbors.advance()
            self.assertEqual(mara.last_ember, (15, 9))
            world.position[:] = (24, 5)
            neighbors.advance()
            self.assertFalse(neighbors.sees_ember(mara))
            self.assertEqual(mara.last_ember, (15, 9))
            neighbors.apply(mara, {"goal": "Look for Ember", "walk": "Last place I saw Ember", "take": "",
                                   "put_down": False, "note": "", "lantern": "keep", "say": ""})
            self.assertEqual(mara.waypoints[-1], (15, 9))
        finally:
            neighbors.close()
