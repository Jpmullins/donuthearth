from base64 import b64decode
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import wave

import numpy as np
import torch

from hearth.english.model import BEGIN, END, PAD
from hearth.english.voice import pcm
from hearth.minecraft_alignment_trial import observed_names, transfer_pairs
from hearth.minecraft_ember import (HEARING_DELAY, Ears, GraspCamera, Moment, action_examples, append_channels,
                                   contact_checks, effort, expand_action_tensor, experiences, heard_then_felt_starts)
from hearth.minecraft_grounding import (
    Encounter, GraspView, SceneSound, VocalGrounding, alignment_loss, ambiguous_pairs, changed_view, encode_scene_sound,
    grasp_for_sound, match_scores, print_while_listening, recording_relationships, rehearsal_excerpts,
    scene_while_listening,
)
from hearth.minecraft_phrases import GroundedPhrases, PhraseSequence, earlier_turn, training_before_holdout
from hearth.minecraft_mind import (BODY_CHANNELS, HAND_ACTIVE, HAND_EFFORTS, HAND_OCCUPIED, POCKET_CYCLE, SIDE_CONTACT,
                                  SUPPORTED, AcousticOutcome, ActionConsequences, Ember, MODALITIES, MOTOR_SIZES,
                                  PRINT_BYTES, SHORT_PRINT_BYTES, Senses, VISION_SIZE, hand_policy, native_resolution,
                                  policy_choices, policy_statistics)
from hearth.minecraft_residents import (
    audible_speech_ticks, count_portions, decision, interpretation, last_meal, local_hearing, mara_reply_due, named_encounters,
    notice_mara_bid, notices_for, prepare_turn, remember_servings, reply_to_ember, shared_activity, spatial_audio,
    witnessed_name, witnessed_pickup,
)
from hearth.minecraft_review import most_recent_meal, review
from hearth.minecraft_voice import (EAR_BLOCK, EAR_PAUSE, LISTENING_LIMIT, LISTENING_PAUSE, AudibleEvents, Mouth, VocalPractice, VocalTrial, heard_bands, normalize_length, render_effort,
                                    listening_pressure, save, voice_effort)
from hearth.minecraft_world import (EAST_PATH_TABLE, EAST_SHELTER, HALL_CUPBOARD, HALL_LAWN_TABLE, HALL_NORTH_TRAYS,
                                    HALL_TABLE, SCHOOL_SNACK_CUPBOARD, export)
from hearth.town_people import PEOPLE


class MinecraftSensesTest(TestCase):
    def test_east_shelter_exports_real_displays_and_a_restocked_table(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            atlas = export(root)
            functions = root / "world/datapacks/hearth/data/hearth/function"
            shelter = (functions / "east_shelter.mcfunction").read_text()
            delivery = (functions / "pantry_deliveries.mcfunction").read_text()
            self.assertIn(EAST_SHELTER, atlas["places"])
            self.assertIn("East shelter table", atlas["serving_tables"])
            self.assertIn("function hearth:east_shelter", delivery)
            self.assertIn("minecraft:lectern", shelter)
            self.assertIn("minecraft:carrot", delivery)
            self.assertEqual(shelter.count("run summon minecraft:item_display"), len(EAST_SHELTER["original_stock"]))

    def test_neighborhood_tables_have_reachable_portions_and_directions(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            atlas = export(root)
            delivery = (root / "world/datapacks/hearth/data/hearth/function/pantry_deliveries.mcfunction").read_text()
            tables = {place["name"]: place for place in atlas["places"]}
            for name, x, z, food in (("Bakery lane table", 124, 36, "apple"),
                                     ("Music Room table", 149, 42, "carrot")):
                self.assertEqual(tables[name]["door"], [x, 65, z + 1])
                self.assertEqual(set(tables[name]["original_stock"]), {"apple", "bread", "carrot"})
                self.assertTrue(any(f"positioned {x+.5} 65.75 {z+.5}" in line
                                    and f'minecraft:{food}"' in line for line in delivery.splitlines()))
            self.assertEqual(tables[HALL_TABLE]["original_stock"], ["apple", "apple", "bread", "carrot"])
            self.assertEqual(tables[HALL_NORTH_TRAYS]["door"], [234, 65, 40])
            self.assertEqual(tables[HALL_NORTH_TRAYS]["original_stock"], ["bread", "apple"])
            self.assertIn(list(HALL_CUPBOARD), tables["Town Hall"]["containers"])
            self.assertIn("Town Hall", atlas["meal_pantries"])
            hall = (root / "world/datapacks/hearth/data/hearth/function/hall_table.mcfunction").read_text()
            self.assertIn("function hearth:hall_table", delivery)
            self.assertIn("The Hall Ledger", hall)
            self.assertIn("cloth ball", delivery)
            self.assertIn(list(SCHOOL_SNACK_CUPBOARD), tables["School"]["containers"])
            self.assertIn("run item replace block 60 65 50 container.0 with minecraft:bread", delivery)

    def test_hall_props_have_distinct_native_shapes_and_upgrade_their_earlier_materials(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            atlas = export(root)
            hall = root / "world/datapacks/hearth/data/hearth/function/town_hall.mcfunction"
            furnishings = hall.read_text()
            for name, original, replacement in (("blue counter", "clay_ball", "lapis_lazuli"),
                                                ("wooden number tile", "clay_ball", "oak_pressure_plate"),
                                                ("plank", "stick", "oak_planks"),
                                                ("bark", "stick", "spruce_wood")):
                self.assertEqual(atlas["prop_materials"][name], [f"minecraft:{original}", f"minecraft:{replacement}"])
                self.assertIn(f'id:"minecraft:{replacement}",count:1,components:{{"minecraft:custom_name":'
                              f'\'{{"text":"{name}"}}\'', furnishings)

    def test_shared_count_uses_a_visible_row_and_keeps_the_residents_own_words(self):
        class ResidentModel:
            def respond(self, instruction, evidence, schema):
                current = json.loads(evidence)
                self.counts = current["visible_serving_counts"]
                self.earlier_counts = current["counts_you_remember_from_the_other_east_table"]
                options = schema["properties"]
                if "action" in options:
                    return {"action": next(choice for choice in options["action"]["enum"] if choice.startswith("count ")),
                            "say": "One apple, two apples. See?", "invite": "Look at the table."}
                self.targets = options["lookAt"]["enum"]
                return {}

        model = ResidentModel()
        mara = next(actor for actor in PEOPLE if actor.name == "Mara")
        row = f"Servings at {HALL_TABLE}"
        earlier = {f"Servings at {EAST_PATH_TABLE}": {"Apple": 1, "Bread": 1}}
        current = {"plan": {}, "nearby_people": ["Ember"], "ember_in_view": True,
                   "visible_serving_counts": {row: {"Apple": 2, "Bread": 1}},
                   "other_east_table_counts": earlier}
        turn = decision(model, mara, current, {"places": []}, (), (), {})
        self.assertEqual((turn["lookAt"], turn["say"], turn["address"]), (row, "One apple, two apples. See?", "Ember"))
        self.assertEqual(turn["observed_servings"], {"Apple": 2})
        self.assertEqual(model.counts[row]["Apple"], 2)
        self.assertEqual(model.earlier_counts, earlier)
        decision(model, mara, {**current, "nearby_people": []}, {"places": []}, (), (), {})
        self.assertNotIn(row, model.targets)

    def test_a_neighbor_can_name_the_thing_mara_is_still_holding_out(self):
        class ResidentModel:
            def respond(self, instruction, evidence, schema):
                options = schema["properties"]
                self.actions = options.get("action", {}).get("enum", [])
                if self.actions:
                    return {"action": self.actions[0], "say": "Look at the apple.", "invite": "Come over."}
                return {}

        model = ResidentModel()
        iona = next(actor for actor in PEOPLE if actor.name == "Iona")
        current = {"plan": {}, "nearby_people": ["Mara", "Ember"], "ember_in_view": True,
                   "visible_neighbor_offers": {"Mara": "Apple"}}
        turn = decision(model, iona, current, {"places": []}, (), (), {})
        self.assertEqual((turn["lookAt"], turn["reference_hand"], turn["say"]), ("Offered by Mara", "Apple", "Apple."))
        self.assertFalse(turn["comparison_invitation"] or turn["offer_prop"])
        received = {**current, "ember_visible_object": "Apple"}
        self.assertEqual(decision(model, iona, received, {"places": []}, (), (), {})["lookAt"], "Offered by Mara")
        decision(model, iona, {**current, "recent_neighbor_reference": "Apple"}, {"places": []}, (), (), {})
        self.assertFalse(model.actions)

    def test_a_shared_count_can_recheck_a_residents_earlier_observation_even_when_none_remain(self):
        class ResidentModel:
            def respond(self, instruction, evidence, schema):
                action = next(action for action in schema["properties"]["action"]["enum"]
                              if action.startswith("recheck the Apple "))
                return {"action": action, "say": "I think there are still two apples.", "invite": "Have a look."}

        mara = next(actor for actor in PEOPLE if actor.name == "Mara")
        table = f"Servings at {HALL_TABLE}"
        current = {"plan": {}, "nearby_people": ["Ember"], "ember_in_view": True,
                   "visible_serving_counts": {table: {"Bread": 1}},
                   "earlier_serving_counts": {table: {"Apple": 2, "Bread": 1}}}
        turn = decision(ResidentModel(), mara, current, {"places": []}, (), (), {})
        self.assertEqual(turn["lookAt"], table)
        self.assertEqual(turn["prior_servings"], {"Apple": 2})
        self.assertEqual(turn["observed_servings"], {"Apple": 0})
        self.assertEqual(turn["say"], "Two apples before. Now zero apples.")

    def test_counting_turn_checks_that_the_line_actually_counts_the_chosen_food(self):
        self.assertEqual(count_portions("You took the bread!", "Apple", 2), "Two apples.")
        self.assertEqual(count_portions("Three apples.", "Apple", 2), "Two apples.")
        self.assertEqual(count_portions("Two apples?", "Apple", 2), "Two apples.")
        self.assertEqual(count_portions("There aren't two apples.", "Apple", 2), "Two apples.")
        self.assertEqual(count_portions("Two apples. You reached toward me. Let’", "Apple", 2), "Two apples.")
        self.assertEqual(count_portions("One, two apples. Look!", "Apple", 2), "One, two apples. Look!")
        self.assertEqual(count_portions("Let's look at the bread.", "Bread", 1), "One piece of bread.")

    def test_town_lighting_is_part_of_construction_and_preserves_occupied_blocks(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            export(root)
            functions = root / "world/datapacks/hearth/data/hearth/function"
            lighting = (functions / "lighting.mcfunction").read_text()
            self.assertIn("function hearth:lighting", (functions / "construct.mcfunction").read_text())
            self.assertIn("if block 222 68 10 minecraft:air if block 222 69 10 #minecraft:slabs", lighting)
            self.assertIn("setblock 222 68 10 minecraft:lantern[hanging=true]", lighting)

    def test_spoken_units_cannot_read_future_parts_of_the_phrase(self):
        model = PhraseSequence(vision_width=8, glimpses=3, width=32).eval()
        view = torch.randn(1, 3, 8)
        heard_before = torch.tensor([[4, 5, 6]])
        prefix = torch.tensor([[12, 30, 37, 20, 15]])
        later = prefix.clone()
        later[:, 3:] = torch.tensor([[24, 25]])
        with torch.no_grad():
            original = model(view, heard_before, prefix)
            altered = model(view, heard_before, later)
        torch.testing.assert_close(original[:, :3], altered[:, :3])

    def test_a_phrase_can_only_use_completed_earlier_sound_as_context(self):
        sample = np.zeros((2, 10), dtype=np.float32)
        heard = Encounter(sample, sample, onset=100, finished=140)
        self.assertFalse(earlier_turn(Encounter(sample, sample, onset=130, finished=170), heard))
        self.assertTrue(earlier_turn(Encounter(sample, sample, onset=141, finished=170), heard))
        self.assertFalse(earlier_turn(Encounter(sample, sample, onset=400, finished=430), heard))

    def test_simultaneous_sound_events_keep_their_own_cached_features(self):
        with TemporaryDirectory() as folder:
            phrases = GroundedPhrases(Path(folder), torch.nn.Identity(), Mouth(), 4, 3, torch.device("cpu"))
            phrases.codebook = torch.tensor([[0.0], [1.0]])
            sample = np.zeros((1, 1), dtype=np.float32)
            first = Encounter(sample, sample, sample, 100, 125)
            second = Encounter(sample, sample, np.ones_like(sample), 100, 130)
            with patch.object(phrases, "acoustic_frames", side_effect=lambda sound: torch.as_tensor(sound)):
                one, two = phrases.examples([first, second])
            self.assertEqual(one.units.item(), 0)
            self.assertEqual(two.units.item(), 1)
            self.assertEqual(two.previous.numel(), 0)

    def test_sound_holdout_excludes_recent_or_overlapping_episodes(self):
        sample = np.zeros((1, 1), dtype=np.float32)
        old = Encounter(sample, sample, onset=10, finished=20)
        long = Encounter(sample, sample, onset=30, finished=225)
        complete = Encounter(sample, sample, onset=60, finished=100)
        held = Encounter(sample, sample, onset=220, finished=250)
        self.assertEqual(training_before_holdout([old, long, complete, held], 1), [old, complete])

    def test_listening_views_use_frames_inside_a_contiguous_heard_turn(self):
        vision = [(tick, np.full((3, 2, 2), tick, dtype=np.uint8)) for tick in range(10, 51, 5)]
        ticks, frames = scene_while_listening(vision, 16, 42)
        np.testing.assert_array_equal(ticks, [20, 30, 40])
        np.testing.assert_array_equal(frames[:, 0, 0, 0], ticks)
        self.assertIsNone(scene_while_listening(vision, -50, 42))

    def test_short_sounds_keep_the_real_frames_without_repeating_a_glimpse(self):
        vision = [(tick, np.full((3, 2, 2), tick, dtype=np.uint8)) for tick in (10, 15, 20, 25)]
        ticks, frames = scene_while_listening(vision, 12, 22)
        np.testing.assert_array_equal(ticks, [15, 20])
        np.testing.assert_array_equal(frames[:, 0, 0, 0], ticks)
        ticks, _ = scene_while_listening(vision, 12, 18)
        np.testing.assert_array_equal(ticks, [15])
        self.assertIsNone(scene_while_listening(vision, 11, 14))

    def test_listening_print_requires_the_same_visible_bytes_through_the_sound(self):
        lettering = "Pêche".encode()
        ink = [(10, lettering), (15, lettering), (20, lettering), (25, b"")]
        self.assertEqual(print_while_listening(ink, 8, 23), lettering)
        self.assertIsNone(print_while_listening(ink, 8, 26))
        self.assertIsNone(print_while_listening(ink, 1, 23))
        self.assertIsNone(print_while_listening([(10, lettering), (25, lettering)], 8, 27))

    def test_camera_change_can_select_a_local_event_without_selecting_a_camera_pan(self):
        generator = torch.Generator().manual_seed(13)
        before = torch.rand((1, 3, 30, 54), generator=generator).repeat_interleave(3, -1).repeat_interleave(3, -2)
        panned = before.roll((3, -6), dims=(-2, -1))
        small_change = panned.clone()
        small_change[:, 0, 24:42, 111:129] = 1
        small_change[:, 1:, 24:42, 111:129] = 0
        crops, localized = changed_view(before.expand(3, -1, -1, -1), torch.cat((before, panned, small_change)))
        self.assertEqual(localized.tolist(), [False, False, True])
        self.assertGreater(float(crops[2, 0, 31:41, 31:41].mean()), 0.9)
        self.assertLess(float(crops[2, 1:, 31:41, 31:41].mean()), 0.1)

    def test_alignment_ignores_padding_when_encounters_have_different_view_counts(self):
        model = SceneSound(mouth_width=4, width=12)
        view = torch.randn(2, 5, 64)
        sounds = torch.randn(2, 9, 4)
        audible = torch.ones(2, 9, dtype=torch.bool)
        padded = torch.cat((view, torch.randn(2, 3, 64) * 500), dim=1)
        visible = torch.arange(8).unsqueeze(0).expand(2, -1) < 5
        torch.testing.assert_close(model(view, sounds, audible), model(padded, sounds, audible, visible))

    def test_span_matching_needs_a_contiguous_audible_span(self):
        mean = SceneSound(mouth_width=4, width=12)
        spans = SceneSound(mouth_width=4, width=12, focus_on_spans=True)
        spans.load_state_dict(mean.state_dict())
        view = torch.randn(2, 5, 64)
        sound = torch.randn(2, 12, 4)
        audible = torch.ones(2, 12, dtype=torch.bool)
        audible[0, 1::2] = False
        scores = spans(view, sound, audible)
        torch.testing.assert_close(scores[:, 0], mean(view, sound, audible)[:, 0])
        self.assertTrue(torch.isfinite(scores).all())
        scores.sum().backward()
        self.assertTrue(all(torch.isfinite(param.grad).all() for param in spans.parameters()))

    def test_visual_detail_preserves_the_coarse_representation(self):
        eye = Senses(16).light
        mouth = Mouth()
        device = torch.device("cpu")
        frame = np.full((3, 3, 90, 160), 128, dtype=np.uint8)
        sound = np.ones((mouth.encoder[0].in_channels, 32), dtype=np.float32)
        examples = [Encounter(frame, sound)]
        reference = encode_scene_sound(examples, eye, mouth, device)
        detailed = encode_scene_sound(examples, eye, mouth, device, preserve_detail=True)
        self.assertGreater(detailed[0].size(-1), reference[0].size(-1))
        torch.testing.assert_close(detailed[0][..., :64], reference[0])
        for actual, expected in zip(detailed[1:], reference[1:], strict=True):
            torch.testing.assert_close(actual, expected)

    def test_a_settled_grasp_adds_only_lower_camera_regions_to_alignment(self):
        eye = Senses(16).light
        mouth = Mouth()
        frame = np.full((3, 3, 90, 160), 128, dtype=np.uint8)
        sound = np.ones((mouth.encoder[0].in_channels, 32), dtype=np.float32)
        grasp = GraspView(12, 22, frame[-1])
        examples = [Encounter(frame, sound, grasp=grasp), Encounter(frame, sound)]
        original = encode_scene_sound(examples, eye, mouth, torch.device("cpu"))
        embodied = encode_scene_sound(examples, eye, mouth, torch.device("cpu"), include_grasps=True)
        torch.testing.assert_close(embodied[0][:, :120], original[0])
        self.assertTrue(embodied[3][:, :120].all())
        self.assertFalse(embodied[3][0, 120:136].any())
        self.assertTrue(embodied[3][0, 136:].all())
        self.assertFalse(embodied[3][1, 120:].any())

    def test_grasp_camera_waits_for_an_actual_grip_and_ignores_pocket_switches(self):
        camera = GraspCamera()
        drive = np.zeros(len(MOTOR_SIZES), dtype=np.int64)
        frame = np.full((3, 90, 160), 128, dtype=np.uint8)

        def sample(tick, held, command):
            body = np.zeros(BODY_CHANNELS, dtype=np.float32)
            body[HAND_OCCUPIED] = held
            return Moment({"light": frame, "body": body}, command, command, 0, 1, tick, False, consequence=True)

        empty, first, next_view, settled = [sample(tick, held, drive) for tick, held in ((5, 0), (10, 1), (15, 1), (20, 1))]
        self.assertIsNone(camera.observe(empty, first.tick, first.senses))
        grip = camera.observe(first, next_view.tick, next_view.senses)
        self.assertIsNone(camera.observe(next_view, settled.tick, settled.senses))
        self.assertEqual((grip.grasped, grip.seen), (10, 15))
        self.assertIs(grip.frame, frame)
        self.assertIs(grasp_for_sound([grip], 7, 15), grip)
        self.assertIsNone(grasp_for_sound([grip, GraspView(14, 24, frame)], 7, 15))
        self.assertIsNone(grasp_for_sound([grip], 40, 55))
        switch = drive.copy()
        switch[POCKET_CYCLE] = 1
        self.assertIsNone(camera.observe(sample(5, 0, switch), first.tick, first.senses))
        self.assertIsNone(camera.observe(first, next_view.tick, next_view.senses))
        self.assertIsNone(camera.observe(next_view, settled.tick, settled.senses))

    def test_alignment_does_not_penalize_overlapping_or_repeated_sounds(self):
        tones = np.tile(np.linspace(0, 1, 96, dtype=np.float32), (48, 1))
        view = np.zeros((3, 3, 2, 2))
        examples = [Encounter(view, tones, hearing_window=(10, 30)),
                    Encounter(view, tones[::-1, ::-1].copy(), hearing_window=(20, 26)),
                    Encounter(view, tones * 2, hearing_window=(40, 70)),
                    Encounter(view, tones[:, ::-1].copy())]
        mask = ambiguous_pairs(examples, torch.device("cpu"))
        self.assertTrue(mask[0, 1])
        self.assertTrue(mask[0, 2])
        self.assertFalse(mask[0, 3])
        self.assertFalse(mask.diag().any())
        scores = (torch.eye(4) + 2 * mask).requires_grad_()
        alignment_loss(scores, mask).backward()
        self.assertEqual(scores.grad[mask].abs().sum(), 0)
        self.assertGreater(scores.grad[~(mask | torch.eye(4, dtype=torch.bool))].abs().sum(), 0)
        self.assertEqual(match_scores(scores.detach(), mask)["scene_to_sound"], 4)
        self.assertLess(match_scores(scores.detach())["scene_to_sound"], 4)

    def test_repeated_sounds_link_only_separate_timed_encounters(self):
        view = np.zeros((3, 3, 2, 2))
        tones = np.tile(np.linspace(0, 1, 96, dtype=np.float32), (48, 1))
        examples = [Encounter(view, tones, hearing_window=(10, 30)),
                    Encounter(view, tones, hearing_window=(120, 140)),
                    Encounter(view, tones[::-1, ::-1].copy(), hearing_window=(15, 32)),
                    Encounter(view, tones)]
        ambiguous, recurrent = recording_relationships(examples, torch.device("cpu"))
        self.assertEqual(recurrent.nonzero().tolist(), [[0, 1], [1, 0]])
        self.assertTrue(ambiguous[0, 2])
        self.assertTrue(ambiguous[0, 3])
        fitted = torch.eye(4).requires_grad_()
        alignment_loss(fitted, ambiguous, recurrent).backward()
        self.assertTrue(torch.isfinite(fitted.grad).all())
        self.assertLess(float(fitted.grad[0, 1]), 0)
        self.assertEqual(float(fitted.grad[0, 2]), 0)

    def test_name_evaluation_can_require_a_complete_isolated_recording(self):
        scene = np.zeros((3, 3, 2, 2))
        sound = np.zeros((48, 60))
        clips = [Encounter(scene, sound, hearing_window=timing) for timing in ((100, 103), (102, 120), (200, 270))]
        with TemporaryDirectory() as folder:
            log = Path(folder) / "events.jsonl"
            apple = {"tick": 100, "who": "Mara", "kind": "showed", "content": "Apple"}
            bread = {**apple, "tick": 200, "content": "Bread"}
            log.write_text("\n".join(json.dumps(event) for event in (
                apple, {**apple, "kind": "speech", "content": "Apple.", "ear": [0, 0, 0, 0], "voice": "one"},
                bread, {**bread, "kind": "speech", "content": "Look over here. Bread!", "ear": [0, 0, 0, 0], "voice": "two"},
            )) + "\n")
            result = observed_names(log, clips, [0, 1, 2], {"one": 20, "two": 72})
            self.assertEqual([(index, name) for index, _, name in result], [(1, "apple")])
            clips[1].hearing_window = (102, 113)
            log.with_name("speech-audio.jsonl").write_text('{"voice":"one","audible_ticks":[2,13]}\n')
            result = observed_names(log, clips, [0, 1, 2], {"one": 20, "two": 72})
            self.assertEqual([(index, name) for index, _, name in result], [(1, "apple")])

    def test_observer_measures_the_audible_speech_without_the_padding(self):
        samples = np.zeros((800 * 10, 2), dtype="<i2")
        samples[800:800 * 3] = 1500
        output = BytesIO()
        with wave.open(output, "wb") as clip:
            clip.setparams((2, 2, 16000, 0, "NONE", "not compressed"))
            clip.writeframes(samples.tobytes())
        self.assertEqual(audible_speech_ticks(output.getvalue()), (1, 2))

    def test_new_voice_name_comparison_keeps_both_alternatives_in_the_same_voice(self):
        named = [(i, {"who": who, "tick": tick}, item) for i, (who, tick, item) in enumerate((
            ("Mara", 100, "apple"), ("Mara", 200, "bread"),
            ("Iona", 270, "apple"), ("Mara", 510, "apple"), ("Mara", 560, "bread"),
            ("Nell", 605, "bread"), ("Iona", 655, "apple"),
        ))]
        self.assertEqual(transfer_pairs(named, [(0, 1)]), [((0, 1), (3, 4))])
        self.assertEqual(transfer_pairs(named, [(0, 1)], cross_speaker=True), [])
        named.append((7, {"who": "Iona", "tick": 800}, "bread"))
        self.assertEqual(transfer_pairs(named, [(0, 1)], cross_speaker=True), [((0, 1), (6, 7))])

    def test_a_resident_remembers_an_earlier_count_only_when_they_see_a_change(self):
        before, changes = {}, {}
        table = "Servings at Town Hall table"
        self.assertEqual(remember_servings(before, changes, {table: {"Apple": 2}}, 500), {})
        self.assertEqual(remember_servings(before, changes, {}, 600), {})
        self.assertEqual(remember_servings(before, changes, {table: {"Apple": 1}}, 650), {table: {"Apple": 2}})
        self.assertEqual(remember_servings(before, changes, {table: {"Apple": 1}}, 3000), {})

    def test_action_examples_use_acknowledged_efforts_at_the_next_observation(self):
        view = torch.arange(16, dtype=torch.float32).reshape(1, 4, 4)
        body = torch.arange(4, dtype=torch.float32).reshape(1, 4, 1).expand(-1, -1, BODY_CHANNELS)
        drives = torch.zeros((1, 4, len(MOTOR_SIZES)), dtype=torch.long)
        drives[0, 0, 2] = 1
        batch = {"body": body, "drive": drives, "tick": torch.tensor([[5, 10, 15, 25]]),
                 "consequence": torch.tensor([[True, False, True, True]])}
        start, before, issued, after, changes = action_examples(batch, view)
        torch.testing.assert_close(start, view[0, :1])
        torch.testing.assert_close(before, body[0, :1])
        torch.testing.assert_close(issued, drives[0, :1])
        torch.testing.assert_close(after, body[0, 1:2])
        torch.testing.assert_close(changes, view[0, 1:2] - view[0, :1])

    def test_replay_links_hearing_to_later_feedback_only_with_acknowledged_efforts(self):
        drive = np.zeros(len(MOTOR_SIZES), dtype=np.int64)
        entries = [Moment({}, drive, drive, 0, 1, 5 * index, False,
                          reward=0.2 if index in (10, 28) else 0.0, consequence=True) for index in range(80)]
        sounds = np.zeros(len(entries), dtype=np.int64)
        sounds[15:18] = 1
        audible = np.r_[0, sounds.cumsum()]
        starts = list(range(len(entries) - 63))
        self.assertEqual(heard_then_felt_starts(entries, starts, audible, 64), [12])
        entries[21].consequence = False
        self.assertEqual(heard_then_felt_starts(entries, starts, audible, 64), [])
        entries[21].consequence = True
        entries[40].consequence = False
        self.assertEqual(heard_then_felt_starts(entries, starts, audible, 64), [])

    def test_replay_recovers_sound_before_feedback_from_the_delayed_buffer(self):
        drive = np.zeros(len(MOTOR_SIZES), dtype=np.int64)
        entries = [Moment({}, drive, drive, 0, 1, 5 * index, False,
                          reward=0.2 if index == 14 else 0.0, consequence=True) for index in range(80)]
        sounds = np.zeros(len(entries), dtype=np.int64)
        sounds[16:19] = 1
        audible = np.r_[0, sounds.cumsum()]
        starts = list(range(len(entries) - 63))
        self.assertEqual(heard_then_felt_starts(entries, starts, audible, 64), [])
        self.assertEqual(heard_then_felt_starts(entries, starts, audible, 64, delay_ticks=HEARING_DELAY), [11])
        entries[16].consequence = False
        self.assertEqual(heard_then_felt_starts(entries, starts, audible, 64, delay_ticks=HEARING_DELAY), [])

    def test_action_forecasts_start_with_zero_influence_on_the_policy(self):
        model = ActionConsequences(width=8)
        memory = torch.randn(2, 5, 8)
        view = torch.randn_like(memory)
        body = torch.randn(2, 5, BODY_CHANNELS)
        previous = torch.zeros((2, 5, len(MOTOR_SIZES)), dtype=torch.long)
        offsets = model.policy_offsets(memory, view, body, previous)
        self.assertEqual([bias.shape[-1] for bias in offsets], list(MOTOR_SIZES))
        self.assertTrue(all(not bias.count_nonzero() for bias in offsets))

    def test_a_resident_can_write_a_tally_only_where_the_counter_and_sign_are_accessible(self):
        class ResidentModel:
            def respond(self, instruction, evidence, schema):
                self.properties = schema["properties"]
                return {"tally_item": "All items", "tally_count": 3}

        iona = next(person for person in PEOPLE if person.name == "Iona")
        model = ResidentModel()
        current = {"plan": {}, "counter_contents": {"red apple": 1, "carrot": 1}, "tally_within_reach": True}
        turn = decision(model, iona, current, {"places": []}, (), (), {})
        self.assertEqual(turn["tally_count"], 3)
        self.assertIn("Market counter", model.properties["lookAt"]["enum"])
        self.assertEqual(model.properties["tally_item"]["maxLength"], 19)
        decision(model, iona, {**current, "tally_within_reach": False}, {"places": []}, (), (), {})
        self.assertEqual(model.properties["tally_item"]["enum"], [""])

    def test_resident_can_offer_a_meal_to_a_remembered_neighbor(self):
        class ResidentModel:
            def respond(self, instruction, evidence, schema):
                self.food_choices = schema["properties"]["food"]["enum"]
                return {"food": "bring food to Idris"}

        iona = next(person for person in PEOPLE if person.name == "Iona")
        model = ResidentModel()
        current = {"plan": {}, "remembered_neighbors": ["Iona", "Idris", "Ember"], "nearby_people": []}
        turn = decision(model, iona, current, {"places": []}, (("Idris", "Could you bring food?"),), (), {})
        self.assertEqual(turn["food"], "bring food to Idris")
        self.assertEqual([food for food in model.food_choices if food.startswith("bring food to ")],
                         ["bring food to Idris"])

    def test_market_stock_errand_is_available_to_iona_when_there_is_room(self):
        class ResidentModel:
            def respond(self, instruction, evidence, schema):
                self.choices = schema["properties"]["food"]["enum"]
                return {"food": self.choices[-1]}

        iona = next(person for person in PEOPLE if person.name == "Iona")
        mara = next(person for person in PEOPLE if person.name == "Mara")
        town = {"places": [{"name": "Market counter"}]}
        bare = {"plan": {}, "counter_contents": {}, "counter_open_slots": 4}
        model = ResidentModel()
        self.assertEqual(decision(model, iona, bare, town, (), (), {})["food"], "stock counter")
        decision(model, iona, {**bare, "counter_open_slots": 0}, town, (), (), {})
        self.assertNotIn("stock counter", model.choices)
        decision(model, mara, bare, town, (), (), {})
        self.assertNotIn("stock counter", model.choices)

    def test_a_market_check_can_include_the_sign_and_a_caregiver_guide(self):
        class ResidentModel:
            def respond(self, instruction, evidence, schema):
                self.actions = schema["properties"]
                return {"lookAt": "Market tally and counter"}

        mara = next(person for person in PEOPLE if person.name == "Mara")
        model = ResidentModel()
        current = {"plan": {}, "nearby_people": ["Ember"], "counter_contents": {"apple": 1},
                   "tally_within_reach": True, "readable_tally": {"item": "All items", "count": 0}}
        decision(model, mara, current, {"places": []}, (), (), {})
        self.assertIn("Market tally and counter", model.actions["lookAt"]["enum"])
        self.assertIn(True, model.actions["guide_comparison"]["enum"])
        decision(model, mara, {**current, "readable_tally": None}, {"places": []}, (), (), {})
        self.assertNotIn("Market tally and counter", model.actions["lookAt"]["enum"])

    def test_nearby_cupboard_contents_can_be_chosen_as_portable_objects(self):
        class ResidentModel:
            def respond(self, instruction, evidence, schema):
                self.options = schema["properties"]["prop"]["enum"]
                self.evidence = json.loads(evidence)
                return {"prop": self.options[-1]}

        mara = next(person for person in PEOPLE if person.name == "Mara")
        model = ResidentModel()
        current = {"plan": {}, "nearby_people": ["Ember"], "cupboard_objects": ["cloth ball", "map sheet"]}
        decision(model, mara, current, {"places": []}, (), (), {})
        self.assertEqual(model.options, ["", "cloth ball", "map sheet"])
        self.assertEqual(model.evidence["cupboard_objects"], ["cloth ball", "map sheet"])
        decision(model, mara, {**current, "meal_errand": "Getting food"}, {"places": []}, (), (), {})
        self.assertEqual(model.options, [""])
        near_home = {"plan": {}, "position": [23, 65, 14]}
        decision(model, mara, near_home, {"places": [{"name": "Home cupboard"}]}, (), (), {})
        self.assertIn("cloth ball", model.options)
        self.assertIn("Home cupboard", model.evidence["nearby_play_cupboards"])
        self.assertEqual(model.evidence["cupboard_objects"], [])

    def test_padded_signs_keep_their_encoding_with_long_pages_in_the_same_batch(self):
        senses = Senses(width=32)
        sign = torch.full((1, SHORT_PRINT_BYTES + 2), PAD)
        sign[0, :7] = torch.tensor([BEGIN, *b"Apple", END])
        page = torch.full((1, PRINT_BYTES + 2), PAD)
        page[0, :130] = torch.tensor([BEGIN, *b"a" * 128, END])
        padded_sign = torch.nn.functional.pad(sign, (0, PRINT_BYTES - SHORT_PRINT_BYTES), value=PAD)
        expected = senses.read_print(sign)
        combined = senses.read_print(torch.cat((padded_sign, page)))
        torch.testing.assert_close(combined[:1], expected)
        page[0, 101:125] = ord("b")
        self.assertFalse(torch.allclose(combined[1:], senses.read_print(page)))

    def test_mara_recalls_a_shared_object_and_responses_she_witnessed(self):
        events = [
            {"tick": 100, "who": "Ember", "kind": "vocal", "content": "Earlier sound", "audience": ["Mara"]},
            {"tick": 110, "who": "Mara", "kind": "showed display", "content": "red apple"},
            {"tick": 110, "who": "Mara", "kind": "speech", "content": "Apple.", "ear": [0, 0, 0, 0]},
            {"tick": 120, "who": "Ember", "kind": "gesture", "content": "Reached toward Mara.", "audience": ["Mara"]},
            {"tick": 130, "who": "Ember", "kind": "vocal", "content": "Private sound", "audience": []},
            {"tick": 140, "who": "Mara", "kind": "point", "content": "carrot"},
            {"tick": 140, "who": "Mara", "kind": "speech", "content": "Carrot.", "ear": [0, 0, 0, 0]},
        ]
        self.assertEqual(shared_activity(events, "Mara", 150), {
            "object": "red apple", "kind": "showed display", "you_said": "Apple.", "seconds_ago": 2,
            "already_offered": False, "times_on_this_object": 1, "ember_then_did": ["Reached toward Mara."],
        })
        events.append({"tick": 146, "who": "Mara", "kind": "put down", "content": "red apple"})
        self.assertTrue(shared_activity(events, "Mara", 150)["set_down"])
        self.assertIsNone(shared_activity(events, "Mara", 591))

    def test_mara_cannot_seek_ember_in_reach_and_welcomes_attempts_during_play(self):
        class ResidentModel:
            def respond(self, instruction, evidence, schema):
                self.seek = schema["properties"]["seek"]["enum"]
                self.props = schema["properties"]["prop"]["enum"]
                return {"welcome": True, "prop": self.prop, "address": "Ember"}

        mara = next(person for person in PEOPLE if person.name == "Mara")
        model = ResidentModel()
        current = {"plan": {}, "nearby_people": ["Ember"], "ember_within_reach": True, "object_in_hand": "Apple"}
        model.prop = ""
        self.assertFalse(decision(model, mara, current, {"places": []}, (), (), {})["welcome"])
        self.assertEqual(model.seek, [False])
        waiting = {**current, "shared_outing": "Market", "waiting_for_ember": True}
        self.assertTrue(decision(model, mara, waiting, {"places": []}, (), (), {})["welcome"])
        model.prop = "Apple"
        self.assertTrue(decision(model, mara, current, {"places": []}, (), (), {})["welcome"])
        self.assertIn("put down", model.props)
        decision(model, mara, {**current, "ember_within_reach": False}, {"places": []}, (), (), {})
        self.assertEqual(model.seek, [False, True])
        self.assertNotIn("put down", model.props)

    def test_old_ember_sounds_do_not_keep_reopening_maras_current_turn(self):
        heard = [(10, "Ember", "May have said: Apple."), (20, "Nell", "I'll meet you at the library."),
                 (195, "Ember", "Ember made a sound.")]
        self.assertEqual(local_hearing(heard, 200, caregiver=True),
                         (("Nell", "I'll meet you at the library."), ("Ember", "Ember made a sound.")))
        self.assertEqual(len(local_hearing(heard, 200, caregiver=False)), 3)

    def test_mara_distinguishes_a_likely_imitation_from_a_new_request(self):
        sound = {"tick": 200, "content": "Ember made a sound."}
        speech = {"tick": 120, "who": "Mara", "kind": "speech", "audience": ["Ember"],
                  "content": "Ember, apple. You can reach for it."}
        self.assertEqual(interpretation("You can reach for it!", sound, "Mara", [speech]),
                         "May be repeating something just heard: You can reach for it!")
        self.assertEqual(interpretation("Apple", sound, "Nell", [speech]), "May have said: Apple")
        self.assertEqual(interpretation("Apple", {**sound, "tick": 300}, "Mara", [speech]), "May have said: Apple")
        self.assertEqual(interpretation("Apple", {**sound, "tick": 400}, "Mara", [{**speech, "content": "Apple."}]),
                         "May be repeating something just heard: Apple")
        self.assertEqual(interpretation("Can we get an apple?", sound, "Mara", [speech]),
                         "May have said: Can we get an apple?")
        self.assertEqual(interpretation("", sound, "Mara", []), sound["content"])

    def test_mara_can_choose_to_offer_a_real_object_and_allow_a_turn(self):
        class ResidentModel:
            def respond(self, instruction, evidence, schema):
                self.offer = schema["properties"]["offer_prop"]["enum"]
                return {"offer_prop": True, "prop": "Apple", "address": "Ember", "say": "Apple. Here you go."}

        mara = next(person for person in PEOPLE if person.name == "Mara")
        model = ResidentModel()
        current = {"plan": {}, "nearby_people": ["Ember"], "object_in_hand": "Apple", "shared_outing": "Market"}
        self.assertTrue(decision(model, mara, current, {"places": []}, (), (), {})["offer_prop"])
        self.assertEqual(model.offer, [False, True])
        holding = {**current, "offering_object": "Apple"}
        self.assertFalse(decision(model, mara, holding, {"places": []}, (), (), {})["offer_prop"])
        self.assertEqual(model.offer, [False])
        nell = next(person for person in PEOPLE if person.name == "Nell")
        self.assertTrue(decision(model, nell, current, {"places": []}, (), (), {})["offer_prop"])
        self.assertEqual(model.offer, [False, True])

    def test_resident_recalls_eating_only_after_their_own_meal_is_completed(self):
        events = [{"tick": 30, "who": "Mara", "kind": "food", "content": "Ate apple."},
                  {"tick": 60, "who": "Mara", "kind": "food", "content": "Took Bread from the pantry."},
                  {"tick": 120, "who": "Nell", "kind": "food", "content": "Ate Bread."}]
        self.assertEqual(last_meal(events, "Mara", 130), {"what": "apple", "seconds_ago": 5})
        self.assertIsNone(last_meal(events, "Idris", 130))
        self.assertIsNone(last_meal(events, "Mara", 831))

    def test_mara_can_take_a_grounded_turn_during_an_outing(self):
        class ResidentModel:
            def respond(self, instruction, evidence, schema):
                actions = schema["properties"]
                if "action" in actions:
                    self.options = actions["action"]["enum"]
                    return {"action": "offer Apple for Ember to take", "say": "Apple.", "invite": "Look over here."}
                return {"visit": "Market", "address": "Ember", "say": "Let's go together."}

        mara = next(person for person in PEOPLE if person.name == "Mara")
        current = {"plan": {}, "nearby_people": ["Ember"], "ember_in_view": True,
                   "object_in_hand": "Apple", "shared_outing": "Market"}
        model = ResidentModel()
        turn = decision(model, mara, current, {"places": []}, (), (), {})
        self.assertEqual(model.options, ["show Apple in your hand", "offer Apple for Ember to take"])
        self.assertEqual((turn["prop"], turn["offer_prop"], turn["say"], turn["visit"]), ("Apple", True, "Apple.", ""))
        self.assertEqual(turn["comparison_invitation"], "Look over here.")
        word = (("Ember", "May have said: Apple."),)
        self.assertEqual(decision(model, mara, current, {"places": []}, word, (), {})["prop"], "Apple")
        request = (("Ember", "May have said: Let's go to the market."),)
        self.assertEqual(decision(model, mara, current, {"places": [{"name": "Market"}]}, request, (), {})["visit"], "Market")

    def test_mara_moves_from_repeating_a_show_to_an_offer_then_lets_ember_handle_it(self):
        class ResidentModel:
            def respond(self, instruction, evidence, schema):
                self.options = schema["properties"]["action"]["enum"]
                return {"action": self.options[0], "say": "Apple. I heard your sound.", "invite": "Would you like to take the"}

        model = ResidentModel()
        mara = next(person for person in PEOPLE if person.name == "Mara")
        current = {"plan": {}, "nearby_people": ["Ember"], "ember_in_view": True, "object_in_hand": "Apple"}
        town = {"places": []}
        show = {"who": "Mara", "kind": "showed", "content": "Apple"}
        speech = {**show, "kind": "speech", "content": "Apple.", "ear": [0, 0, 0, 0]}
        events = [{**event, "tick": tick} for tick in (10, 200) for event in (show, speech)]
        heard = (("Ember", "May have said: You have to say no to you, Cheers."),)
        turn = decision(model, mara, current, town, heard, (), {}, True, shared_activity(events, "Mara", 285))
        self.assertEqual(model.options, ["offer Apple for Ember to take"])
        self.assertEqual((turn["prop"], turn["offer_prop"], turn["say"]), ("Apple", True, "Apple."))
        self.assertEqual(turn["comparison_invitation"], "Want to take it?")
        self.assertEqual(turn["received_say"], "You took the apple!")
        self.assertFalse(turn["encourage"])
        events.extend({**event, "tick": 300} for event in (show, speech, {**show, "kind": "offered object"}))
        turn = decision(model, mara, current, town, heard, (), {}, False, shared_activity(events, "Mara", 655))
        self.assertEqual(model.options, ["set Apple down within Ember's reach"])
        self.assertEqual(turn["prop"], "put down")
        self.assertFalse(turn["offer_prop"])
        holding = {**current, "object_in_hand": "", "ember_visible_object": "Apple"}
        turn = decision(model, mara, holding, town, (), (), {}, True, shared_activity(events, "Mara", 400))
        self.assertEqual((turn["reference_hand"], turn["say"]), ("Apple", "Apple."))
        events.extend({**event, "tick": 420} for event in ({**show, "kind": "hand reference"}, speech))
        turn = decision(model, mara, holding, town, (), (), {}, True, shared_activity(events, "Mara", 485))
        self.assertEqual(model.options, ["stay near Ember while she handles the object"])
        self.assertFalse(turn["say"] or turn["reference_hand"])

    def test_mara_can_answer_a_witnessed_sound_during_an_offer(self):
        class ResidentModel:
            def respond(self, instruction, evidence, schema):
                self.evidence = json.loads(evidence)
                return {"say": "I heard that little sound."}

        mara = next(person for person in PEOPLE if person.name == "Mara")
        resident = {"nearby_people": ["Ember"], "offering_object": "Apple"}
        bid = {"tick": 220, "kind": "vocal", "content": "Ember made a sound.", "audience": ["Mara"],
               "perceived": "May be repeating something just heard: Apple."}
        self.assertTrue(mara_reply_due(bid, 260, 20, resident))
        self.assertFalse(mara_reply_due(bid, 260, 200, resident))
        self.assertFalse(mara_reply_due(bid, 360, 20, resident))
        self.assertFalse(mara_reply_due({**bid, "audience": ["Nell"]}, 260, 20, resident))
        self.assertFalse(mara_reply_due({**bid, "kind": "gesture", "content": "Reached toward Nell."},
                                        260, 20, resident))
        self.assertFalse(mara_reply_due(bid, 260, 20, {**resident, "waiting_for_comparison_response": True}))
        model = ResidentModel()
        self.assertEqual(reply_to_ember(model, mara, bid, resident, None), {
            "resident": "Mara", "address": "Ember", "say": "I heard that little sound.",
            "reply_to": 220, "reply_kind": "vocal",
        })
        self.assertEqual(model.evidence["what_ember_just_did"], bid["perceived"])
        self.assertEqual(model.evidence["what_you_are_still_holding_out"], "Apple")
        reach = {**bid, "tick": 240, "kind": "gesture", "content": "Reached toward Mara."}
        self.assertEqual(notice_mara_bid(bid, reach, reach["content"], 20), bid)
        self.assertEqual(notice_mara_bid(reach, bid, bid["perceived"], 20), bid)
        reply_to_ember(model, mara, {**reach, "perceived": reach["content"]}, resident, {"object": "Apple"})
        self.assertEqual(model.evidence["what_ember_just_did"], "Reached toward Mara.")
        self.assertNotIn("Apple", str(model.evidence))

    def test_mara_finds_something_to_share_when_reassurance_has_become_repetitive(self):
        class ResidentModel:
            def respond(self, instruction, evidence, schema):
                return {"food": schema["properties"]["food"]["enum"][0]}

        mara = next(person for person in PEOPLE if person.name == "Mara")
        current = {"plan": {}, "nearby_people": ["Ember"], "ember_in_view": True, "ember_within_reach": True}
        prior = ({"address": "Ember", "say": "I'm right here with you."},) * 3
        turn = decision(ResidentModel(), mara, current, {"places": []}, (), prior, {})
        self.assertEqual(turn["food"], "bring Ember a snack")

    def test_mara_offers_a_meal_based_on_what_she_has_seen(self):
        class ResidentModel:
            def respond(self, instruction, evidence, schema):
                self.food = schema["properties"]["food"]["enum"]
                return {"food": self.food[0]}

        mara = next(person for person in PEOPLE if person.name == "Mara")
        current = {"plan": {}, "nearby_people": ["Ember"], "ember_in_view": True, "ember_within_reach": True,
                   "since_ember_ate_with_mara": 9000}
        model = ResidentModel()
        decision(model, mara, current, {"places": []}, (), (), {})
        self.assertEqual(model.food, ["get Ember a meal"])
        decision(model, mara, {**current, "carrying_food": "Apple"}, {"places": []}, (), (), {})
        self.assertEqual(model.food, ["feed Ember", "get Ember a meal"])
        decision(model, mara, {**current, "since_ember_declined_food": 100}, {"places": []}, (), (), {})
        self.assertIn("", model.food)
        decision(model, mara, {**current, "since_ember_ate_with_mara": 500}, {"places": []}, (), (), {})
        self.assertIn("", model.food)

    def test_mara_can_recover_a_missed_show_when_it_is_her_only_object(self):
        class ResidentModel:
            def respond(self, instruction, evidence, schema):
                self.options = schema["properties"]["action"]["enum"]
                return {"action": self.options[0], "say": "Oak pl.,", "invite": "Here."}

        model = ResidentModel()
        mara = next(person for person in PEOPLE if person.name == "Mara")
        current = {"plan": {}, "nearby_people": ["Ember"], "ember_in_view": True,
                   "object_in_hand": "Oak Planks", "recent_presentation": "Could not bring Oak Planks into view."}
        result = decision(model, mara, current, {"places": []}, (), (), {})
        self.assertEqual((result["prop"], result["say"]), ("Oak Planks", "Oak Planks."))

    def test_mara_can_finish_the_handoff_before_leaving_to_get_a_meal(self):
        class ResidentModel:
            def respond(self, instruction, evidence, schema):
                actions = schema["properties"]
                if "action" in actions:
                    return {"action": actions["action"]["enum"][0], "say": ""}
                return {"food": actions["food"]["enum"][0]}

        mara = next(person for person in PEOPLE if person.name == "Mara")
        current = {"plan": {}, "nearby_people": ["Ember"], "ember_in_view": True,
                   "ember_within_reach": True, "since_ember_ate_with_mara": 9_000,
                   "ember_visible_object": "wooden fox"}
        activity = {"kind": "named handoff", "object": "wooden fox", "seconds_ago": 7}
        model = ResidentModel()
        town = {"places": []}
        turn = decision(model, mara, current, town, (), (), {}, activity=activity)
        self.assertEqual((turn["goal"], turn["food"]), ("stay near Ember while she handles the object", ""))
        turn = decision(model, mara, current, town, (), (), {}, activity={**activity, "seconds_ago": 13})
        self.assertEqual(turn["food"], "get Ember a meal")

    def test_mara_only_selects_displays_she_can_plausibly_show_ember(self):
        class ResidentModel:
            def respond(self, instruction, evidence, schema):
                self.choices = schema["properties"]["action"]["enum"]
                return {"action": self.choices[0], "say": "Apple.", "invite": "Here."}

        model = ResidentModel()
        mara = next(person for person in PEOPLE if person.name == "Mara")
        current = {"plan": {}, "nearby_people": ["Ember"], "ember_in_view": True,
                   "nearby_objects": ["apple", "blue cloth"], "showable_displays": ["apple"]}
        result = decision(model, mara, current, {"places": []}, (), (), {})
        self.assertEqual(model.choices, ["point to apple on its stand"])
        self.assertEqual(result["show_display"], "apple")

    def test_mara_reads_the_text_from_the_actual_label_she_chose(self):
        class ResidentModel:
            def respond(self, instruction, evidence, schema):
                self.choices = schema["properties"]["action"]["enum"]
                return {"action": "read the Apple tray label aloud", "say": "Fruit.", "invite": "Look here."}

        mara = next(person for person in PEOPLE if person.name == "Mara")
        model = ResidentModel()
        current = {"plan": {}, "nearby_people": ["Ember"], "ember_in_view": True,
                   "nearby_labels": {"Tray label: Apple": "Apple", "Tray label: Bread": "Bread"},
                   "label_ember_is_looking_at": "Tray label: Apple"}
        result = decision(model, mara, current, {"places": []}, (), (), {})
        self.assertEqual(model.choices, ["read the Apple tray label aloud"])
        self.assertEqual((result["lookAt"], result["say"], result["address"]), ("Tray label: Apple", "Apple.", "Ember"))
        self.assertFalse(result["prop"])

    def test_mara_can_ask_for_one_of_two_familiar_items_without_a_side_cue(self):
        class ResidentModel:
            def respond(self, instruction, evidence, schema):
                self.options = schema["properties"]["action"]["enum"]
                asks = [action for action in self.options if action.startswith("ask Ember")]
                return {"action": asks[0] if asks else self.options[0],
                        "say": "Touch the one on your left.", "invite": "Look over here."}

        model = ResidentModel()
        mara = next(person for person in PEOPLE if person.name == "Mara")
        current = {"plan": {}, "nearby_people": ["Ember"], "ember_in_view": True,
                   "showable_displays": ["Apple", "Carrot", "Bread"],
                   "comparison_pairs": [["Apple", "Carrot"], ["Apple", "Bread"]],
                   "names_you_shared": ["apple", "carrot"]}
        decision(model, mara, current, {"places": []}, (), (), {}, recent_response=True)
        self.assertFalse(any(action.startswith("ask Ember") for action in model.options))
        current["comparison_pairs_in_view"] = [["Apple", "Carrot"]]
        result = decision(model, mara, current, {"places": []}, (), (), {}, recent_response=True)
        self.assertEqual([action for action in model.options if action.startswith("ask Ember")],
                         ["ask Ember to touch Apple beside Carrot", "ask Ember to touch Carrot beside Apple"])
        self.assertEqual((result["lookAt"], result["compare_with"], result["ask_for"]), ("Apple", "Carrot", "Apple"))
        self.assertEqual(result["say"], "Could you touch the apple?")
        self.assertFalse(result["guide_comparison"])
        self.assertFalse(result["seek"])
        ready = {**current, "names_you_shared": ["apple", "bread", "carrot"],
                 "comparison_pairs_in_view": [["Bread", "Apple"]]}
        result = decision(model, mara, ready, {"places": []}, (), (), {})
        self.assertEqual([action for action in model.options if action.startswith("ask Ember")],
                         ["ask Ember to touch Apple beside Bread", "ask Ember to touch Bread beside Apple"])
        self.assertEqual((result["compare_with"], result["ask_for"]), ("Bread", "Apple"))
        decision(model, mara, {**current, "recent_comparison": "Apple and Carrot"}, {"places": []},
                 (), (), {}, recent_response=True)
        self.assertFalse(any(action.startswith("ask Ember") for action in model.options))

        class GeneralDecision:
            def respond(self, instruction, evidence, schema):
                return {"lookAt": "Apple", "compare_with": "Bread", "ask_for": "Apple"}

        # An adult can still talk about a new pair, but it cannot count as a familiar-word trial.
        request = (("Ember", "May have said: Can we play?"),)
        result = decision(GeneralDecision(), mara, current, {"places": []}, request, (), {})
        self.assertEqual(result["ask_for"], "")

    def test_mara_can_follow_an_independent_witnessed_pickup(self):
        class ResidentModel:
            def respond(self, instruction, evidence, schema):
                self.evidence = json.loads(evidence)
                action, = schema["properties"]["action"]["enum"]
                return {"action": action, "say": "You found an apple in the cupboard!"}

        events = [{"tick": 100, "who": "Ember", "kind": "cupboard item",
                   "content": "Took Apple from a barrel.", "audience": ["Mara"]}]
        pickup = witnessed_pickup(events, "Mara", 130, "Apple")
        self.assertEqual(pickup, events[0]["content"])
        self.assertEqual(witnessed_pickup(events, "Nell", 130, "Apple"), "")
        self.assertEqual(witnessed_pickup(events, "Mara", 130, "Bread"), "")
        self.assertEqual(witnessed_pickup(events, "Mara", 250, "Apple"), "")
        current = {"plan": {}, "nearby_people": ["Ember"], "ember_in_view": True,
                   "ember_visible_object": "Apple", "ember_pickup": pickup}
        model = ResidentModel()
        mara = next(person for person in PEOPLE if person.name == "Mara")
        turn = decision(model, mara, current, {"places": []}, (), (), {})
        self.assertEqual(model.evidence["what_you_saw_ember_pick_up"], pickup)
        self.assertEqual((turn["reference_hand"], turn["say"]), ("Apple", "You found an apple in the cupboard!"))

    def test_mara_remembers_only_names_spoken_in_audible_shared_demonstrations(self):
        events = []
        for tick, item, line, ear in ((10, "Apple", "Pineapple.", [0, 65, 0]),
                                      (20, "Carrot", "Carrot.", None),
                                      (30, "Bread", "You can take the bread.", [0, 65, 0])):
            events.extend(({"who": "Mara", "tick": tick, "kind": "showed", "content": item},
                           {"who": "Mara", "tick": tick, "kind": "speech", "content": line, "ear": ear}))
        events.append({"who": "Mara", "tick": 40, "kind": "speech", "content": "Pear.", "ear": [0, 65, 0]})
        self.assertEqual(list(named_encounters(events)), [("Mara", "bread", 30)])

    def test_presentation_invitation_and_label_are_prepared_as_separate_audio(self):
        def voice(_resident, text):
            duration = {"Look over here.": 8000, "Apple.": 4000, "Look at these.": 8000, "You took the apple!": 8000,
                        "Touch the apple.": 16000}[text]
            with BytesIO() as buffer:
                with wave.open(buffer, "wb") as clip:
                    clip.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                    clip.writeframes(b"\x00\x00" * duration)
                return buffer.getvalue()

        with TemporaryDirectory() as directory:
            prepared = Path(directory)
            turn = prepare_turn(voice, prepared, {"resident": "Mara", "say": "Apple.", "comparison_invitation": "Look over here."})
            self.assertEqual((turn["invitation_ticks"], turn["speech_ticks"]), (10, 5))
            self.assertNotEqual(turn["invitation_audio"], turn["audio"])
            self.assertEqual(set(prepared.glob("*.wav")),
                             {prepared / f"{turn[key]}.wav" for key in ("audio", "invitation_audio")})
            request = prepare_turn(voice, prepared, {"resident": "Mara", "say": "Touch the apple.",
                                                   "comparison_invitation": "The apple is on the left.", "ask_for": "Apple"})
            self.assertEqual(request["comparison_invitation"], "Look at these.")
            self.assertTrue(request["invitation_audio"])
            offer = prepare_turn(voice, prepared, {"resident": "Mara", "say": "Apple.", "prop": "Apple", "offer_prop": True,
                                                 "received_say": "You took the apple!"})
            self.assertEqual((offer["received_say"], offer["received_ticks"]), ("You took the apple!", 10))
            self.assertTrue((prepared / f"{offer['received_audio']}.wav").is_file())
            ordinary_offer = prepare_turn(voice, prepared, {
                "resident": "Mara", "say": "Apple.", "prop": "Apple", "offer_prop": True,
            })
            self.assertEqual(ordinary_offer["received_say"], "You took the apple!")
            self.assertTrue(ordinary_offer["received_audio"])

    def test_mara_can_choose_and_end_an_outing_using_the_visible_state(self):
        class ResidentModel:
            def respond(self, instruction, evidence, schema):
                self.outings = schema["properties"]["outing"]["enum"]
                self.evidence = json.loads(evidence)
                return {"outing": self.outings[-1]}

        mara = next(person for person in PEOPLE if person.name == "Mara")
        model = ResidentModel()
        town = {"places": [{"name": "Market"}]}
        self.assertEqual(decision(model, mara, {"plan": {}, "ember_in_view": True}, town, (), (), {})["outing"],
                         "together")
        waiting = {"plan": {}, "shared_outing": "Market", "waiting_for_ember": True}
        self.assertEqual(decision(model, mara, waiting, town, (), (), {})["outing"], "stop")
        self.assertEqual(model.evidence["shared_outing"], "Market")
        self.assertTrue(model.evidence["waiting_for_ember"])
        self.assertEqual(decision(model, mara, {"plan": {}}, town, (), (), {})["outing"], "")

    def test_mara_cannot_keep_restarting_a_stalled_walk_but_can_follow_a_request(self):
        class ResidentModel:
            def respond(self, instruction, evidence, schema):
                properties = schema["properties"]
                self.destinations = properties["visit"]["enum"]
                self.food = properties["food"]["enum"]
                return {"outing": properties["outing"]["enum"][-1]}

        model = ResidentModel()
        mara = next(person for person in PEOPLE if person.name == "Mara")
        town = {"places": [{"name": "Market", "door": [20, 65, 5]}, {"name": "Workshop", "door": [30, 65, 5]},
                           {"name": "Pottery", "door": [3, 65, 5]}]}
        current = {"plan": {}, "ember_in_view": True, "shared_outing": "Market",
                   "waiting_for_ember": True, "waited_for_ember_seconds": 7}
        result = decision(model, mara, current, town, (), (), {})
        self.assertEqual(result["outing"], "stop")
        self.assertEqual(model.destinations, [""])
        hungry = {**current, "felt": {"hunger": 0.8}}
        decision(model, mara, hungry, town, (), (), {})
        self.assertEqual(model.food, ["get a meal"])
        current = {"plan": {}, "ember_in_view": True, "recent_ended_outing": "Market", "position": [5, 65, 5]}
        decision(model, mara, current, town, (), (), {})
        self.assertEqual(model.destinations, ["", "Pottery"])
        request = (("Ember", "May have said: I want to go to the Market."),)
        decision(model, mara, current, town, request, (), {})
        self.assertIn("Market", model.destinations)
        together = {**current, "nearby_people": ["Ember"]}
        decision(model, mara, together, town, (), (), {})
        self.assertEqual(model.food, ["bring Ember a snack"])
        decision(model, mara, together, town, request, (), {})
        self.assertIn("get Ember a meal", model.food)

    def test_mara_can_plan_close_activities_or_follow_a_clear_farther_request(self):
        class ResidentModel:
            def respond(self, instruction, evidence, schema):
                return {"visit": schema["properties"]["visit"]["enum"]}

        model = ResidentModel()
        mara = next(person for person in PEOPLE if person.name == "Mara")
        town = {"places": [{"name": "Bakery lane table", "door": [120, 65, 38]},
                           {"name": "East shelter", "door": [217, 65, -5]}]}
        current = {"plan": {}, "ember_in_view": True, "position": [112, 65, 41]}
        uncertain = (("Ember", "May have said: East shelter."),)
        request = (("Ember", "May have said: Can we go to the East shelter?"),)
        self.assertEqual(decision(model, mara, current, town, uncertain, (), {})["visit"], ["", "Bakery lane table"])
        self.assertEqual(decision(model, mara, current, town, request, (), {})["visit"],
                         ["", "Bakery lane table", "East shelter"])

    def test_community_table_changes_venue_and_has_a_break(self):
        state = {"day_index": 0, "day": 6, "season": "Spring", "phase": "Evening"}
        first = notices_for(state)
        second = notices_for({**state, "day_index": 3})
        self.assertNotEqual(first["community_table"], second["community_table"])
        self.assertNotEqual(first["community_host"], second["community_host"])
        self.assertNotEqual(first["community_host"], first["community_guest"])
        self.assertNotIn("community_table", notices_for({**state, "day_index": 2}))

    def test_invited_resident_walks_to_the_table_and_can_offer_a_real_object_to_ember(self):
        class ResidentModel:
            def respond(self, instruction, evidence, schema):
                properties = schema["properties"]
                if "action" in properties:
                    offer = next(action for action in properties["action"]["enum"] if action.startswith("offer "))
                    return {"action": offer, "say": "Apple.", "when_taken": "You took the apple!"}
                return {"visit": properties["visit"]["enum"]}

        model = ResidentModel()
        nell = next(person for person in PEOPLE if person.name == "Nell")
        town = {"places": [{"name": HALL_TABLE, "door": [225, 65, 50]}]}
        gathering = {"community_host": "Iona", "community_guest": "Nell", "community_table": HALL_TABLE}
        elsewhere = {"plan": {}, "position": [180, 65, 50]}
        self.assertEqual(decision(model, nell, elsewhere, town, (), (), gathering)["visit"], [HALL_TABLE])
        walking = {**elsewhere, "destination_on_foot": HALL_TABLE}
        self.assertIn("", decision(model, nell, walking, town, (), (), gathering)["visit"])
        arrived = {**elsewhere, "position": [224, 65, 50], "nearby_people": ["Ember"], "object_in_hand": "Apple"}
        turn = decision(model, nell, arrived, town, (), (), gathering)
        self.assertEqual((turn["address"], turn["prop"], turn["offer_prop"], turn["say"]), ("Ember", "Apple", True, "Apple."))
        self.assertFalse(turn["welcome"])

    def test_mara_can_offer_to_carry_ember_to_a_hosted_table_across_town(self):
        class ResidentModel:
            def respond(self, instruction, evidence, schema):
                action = next(value for value in schema["properties"]["action"]["enum"]
                              if value.startswith("carry Ember to the gathering"))
                return {"action": action, "say": "Let's meet Nell at the table."}

        mara = next(person for person in PEOPLE if person.name == "Mara")
        town = {"places": [{"name": EAST_PATH_TABLE, "door": [253, 65, 37]}]}
        gathering = {"community_host": "Nell", "community_table": EAST_PATH_TABLE}
        current = {"plan": {}, "position": [210, 65, 62], "nearby_people": ["Ember"],
                   "ember_in_view": True, "ember_within_reach": True}
        turn = decision(ResidentModel(), mara, current, town, (), (), gathering)
        self.assertEqual((turn["visit"], turn["carry"], turn["outing"]), (EAST_PATH_TABLE, "pick up", "together"))

    def test_resident_can_choose_a_new_stop_after_repeating_the_same_conversation(self):
        class ResidentModel:
            def respond(self, instruction, evidence, schema):
                return {"visit": schema["properties"]["visit"]["enum"]}

        model = ResidentModel()
        nell = next(person for person in PEOPLE if person.name == "Nell")
        town = {"places": [{"name": "East shelter", "door": [217, 65, -5], "bounds": [210, -10, 224, -3]},
                           {"name": "East shelter table", "door": [211, 65, -6]},
                           {"name": "Music Room", "door": [158, 65, 44]}]}
        current = {"plan": {}, "position": [217, 65, -5], "place": "East shelter", "nearby_people": ["Iona"]}
        repeated = ({"lookAt": "apple", "say": "I can see the apple."},) * 4
        self.assertEqual(decision(model, nell, current, town, (), repeated, {})["visit"], ["Music Room"])
        alone = {**current, "nearby_people": []}
        self.assertEqual(decision(model, nell, alone, town, (), repeated, {})["visit"], ["Music Room"])
        hosting = {"community_host": "Nell", "community_table": "East shelter"}
        self.assertIn("", decision(model, nell, current, town, (), repeated, hosting)["visit"])
        together = {**current, "nearby_people": ["Iona", "Ember"]}
        self.assertIn("", decision(model, nell, together, town, (), repeated, {})["visit"])

    def test_lawn_visit_has_real_portions_and_does_not_double_book_the_host(self):
        with TemporaryDirectory() as folder:
            atlas = export(Path(folder))
            lawn = next(place for place in atlas["places"] if place["name"] == HALL_LAWN_TABLE)
            self.assertEqual(lawn["original_stock"], ["apple", "apple", "carrot", "bread"])
            self.assertIn(HALL_LAWN_TABLE, atlas["serving_tables"])
            delivery = (Path(folder) / "world/datapacks/hearth/data/hearth/function/pantry_deliveries.mcfunction").read_text()
            self.assertIn("setblock 247 65 54 minecraft:smooth_stone_slab", delivery)
            self.assertNotIn("setblock 245 65 54 minecraft:smooth_stone_slab", delivery)
        state = {"day_index": 1, "day": 2, "season": "Spring", "phase": "Morning"}
        notices = notices_for(state)
        self.assertNotIn(notices["east_visit_host"], (notices["community_host"], notices["community_guest"]))
        self.assertNotIn("east_visit_host", notices_for({**state, "day_index": 5}))
        self.assertNotEqual(notices["east_visit_host"], notices_for({**state, "day_index": 6})["east_visit_host"])
        midday = notices_for({**state, "phase": "Midday"})
        self.assertEqual(midday["east_visit_host"], notices["east_visit_host"])
        self.assertEqual(midday["east_visit_site"], HALL_LAWN_TABLE)
        self.assertEqual(notices_for({**state, "day_index": 3})["east_visit_site"], EAST_PATH_TABLE)
        self.assertEqual(notices["community_table"], notices["east_visit_site"])

        class ResidentModel:
            def respond(self, instruction, evidence, schema):
                return {"visit": schema["properties"]["visit"]["enum"], "seek": schema["properties"]["seek"]["enum"]}

        actor = next(person for person in PEOPLE if person.name == notices["east_visit_host"])
        current = {"plan": {}, "position": [200, 65, 50], "nearby_people": ["Mara"]}
        result = decision(ResidentModel(), actor, current, {"places": [lawn]}, (), (), notices)
        self.assertEqual(result["visit"], [HALL_LAWN_TABLE])
        for name in (notices["community_host"], notices["community_guest"]):
            neighbor = next(person for person in PEOPLE if person.name == name)
            self.assertEqual(decision(ResidentModel(), neighbor, current, {"places": [lawn]}, (), (), notices)["visit"],
                             [HALL_LAWN_TABLE])
        visiting = {**current, "place": HALL_LAWN_TABLE, "position": lawn["door"], "ember_in_view": True}
        optional = decision(ResidentModel(), actor, visiting, {"places": [lawn]}, (), (), {})
        self.assertEqual(optional["seek"], [False, True])
        outside_view = decision(ResidentModel(), actor, {**visiting, "ember_in_view": False},
                                {"places": [lawn]}, (), (), {})
        self.assertEqual(outside_view["seek"], [False])

    def test_witnessed_names_and_heard_voice_counts_require_their_own_evidence(self):
        records = [
            {"tick": 100, "who": "Mara", "kind": "showed", "content": "Apple", "audience": ["Nell", "Ember"]},
            {"tick": 100, "who": "Mara", "kind": "speech", "content": "Apple.", "audience": ["Nell", "Ember"],
             "ear": [0, 0, 0, 0], "voice": "one"},
            {"tick": 120, "who": "Iona", "kind": "speech", "content": "These are from the orchard.",
             "audience": ["Ember"], "ear": [0, 0, 0, 0], "voice": "two"},
        ]
        self.assertEqual(witnessed_name(records, "Nell", 130), {"speaker": "Mara", "object": "Apple"})
        self.assertIsNone(witnessed_name(records, "Idris", 130))
        self.assertIsNone(witnessed_name(records, "Nell", 400))
        sample = {"world": {"tick": 140}, "learner": {}, "observer_age": 0}
        result = review(sample, sample, records, [], delivered_speech={"one"})
        self.assertEqual(result["heard_residents"], {"Mara": 1})

    def test_old_body_observations_remain_usable_without_replaying_their_control_credit(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            drive = np.zeros((1, len(MOTOR_SIZES)), dtype=np.int64)
            np.savez(path / "experience-000000000001.npz", tick=[20], segment=[1],
                     light=np.zeros((1, 3, 90, 160)), body=np.ones((1, BODY_CHANNELS - 1)),
                     air=np.zeros((1, 2, 24, 32)), ink=np.zeros((1, 98)),
                     previous=drive, drive=drive, logp=[-3.0], printed=[False], reward=[0.1], consequence=[True])
            restored, = experiences(path)
            self.assertEqual(restored.senses["body"].shape, (BODY_CHANNELS,))
            self.assertEqual(restored.senses["body"][-1], 0)
            self.assertFalse(restored.consequence)

    def test_resident_can_eat_from_a_nearby_tray_before_continuing_work(self):
        class ResidentModel:
            def respond(self, instruction, evidence, schema):
                self.food = schema["properties"]["food"]["enum"]
                self.props = schema["properties"]["prop"]["enum"]
                return {"food": self.food[-1], "prop": "put on serving tray" if self.food == ["eat"] else ""}

        iona = next(person for person in PEOPLE if person.name == "Iona")
        current = {"plan": {}, "felt": {"hunger": 0.8}, "food_on_table": True}
        result = decision(ResidentModel(), iona, current, {"places": []}, (), (), {})
        self.assertEqual(result["food"], "take food")
        model = ResidentModel()
        result = decision(model, iona, {**current, "carrying_food": "Apple", "object_in_hand": "Apple",
                                        "serving_space_within_reach": True}, {"places": []}, (), (), {})
        self.assertEqual(result["food"], "eat")
        self.assertEqual((model.props, result["prop"]), ([""], ""))

    def test_held_attention_and_the_reassuring_touch_are_visible_to_review(self):
        previous = {"world": {"tick": 0}, "learner": {}}
        current = {"world": {"tick": 110}, "learner": {}, "observer_age": 1}
        events = [{"tick": 30, "who": "Mara", "kind": "showed", "content": "Apple"},
                  {"tick": 30, "who": "Mara", "kind": "speech", "content": "Apple.", "ear": [0, 0, 0, 0]},
                  {"tick": 63, "who": "Ember", "kind": "held attention", "content": "Kept looking at the apple.",
                   "audience": ["Mara"]},
                  {"tick": 63, "who": "Mara", "kind": "care",
                   "content": "Gave Ember a reassuring touch after she looked steadily at the object."}]
        result = review(previous, current, events, [])
        self.assertEqual(result["ember_attempts"]["held attention"], 1)
        self.assertEqual(result["mara"]["held_attention_touches"], 1)
        self.assertEqual(shared_activity(events, "Mara", 110)["ember_then_did"], ["Kept looking at the apple."])

    def test_comparison_review_keeps_residents_separate_and_ignores_diagnostics(self):
        previous = {"world": {"tick": 20}, "learner": {}}
        current = {"world": {"tick": 110, "ember": [0, 0, 0]}, "learner": {}, "observer_age": 1,
                   "diagnostics": [[30, 70]]}
        events = [
            {"tick": 40, "who": "Mara", "kind": "compared", "content": "red apple and golden apple"},
            {"tick": 40, "who": "Mara", "kind": "speech", "content": "Touch the red apple.", "ear": [0, 0, 0, 0]},
            {"tick": 60, "who": "Ember", "kind": "comparison reach", "content": "Reached toward the red apple."},
            {"tick": 80, "who": "Iona", "kind": "compared", "content": "carrot and rye loaf"},
            {"tick": 80, "who": "Iona", "kind": "speech", "content": "Which is the carrot?", "ear": [0, 0, 0, 0]},
            {"tick": 80, "who": "Mara", "kind": "speech", "content": "I am here.", "ear": [0, 0, 0, 0]},
        ]
        result = review(previous, current, events, [], recent=events)
        self.assertEqual({key: result["comparisons"][key] for key in ("heard", "missed", "looks", "reaches")},
                         {"heard": 1, "missed": 0, "looks": 0, "reaches": 0})
        self.assertEqual(result["comparisons"]["reference_trials"]["total"], 0)
        self.assertEqual(result["mara"]["exchanges"], [{"tick": 80, "speaker": "Iona", "cue": "compared",
                                                         "object": "carrot and rye loaf", "said": "Which is the carrot?"}])

    def test_reference_trials_preserve_glances_and_no_reaches_for_both_target_sides(self):
        previous = {"world": {"tick": 20}, "learner": {}}
        current = {"world": {"tick": 500, "ember": [0, 0, 0]}, "learner": {}, "sense": {}, "observer_age": 1,
                   "diagnostics": [[30, 70]]}
        def trial(asked, finished, side, outcome, looked=None, reached=None):
            return {"tick": finished, "who": "Idris", "kind": "reference trial",
                    "referenceTrial": {"askedAt": asked, "requested": "carrot", "targetSide": side,
                                       "first": "carrot", "second": "mixing bowl",
                                       "lookedAt": looked, "reachedFor": reached, "outcome": outcome}}
        events = [trial(40, 170, "left", "requested", reached="carrot"),
                  trial(100, 201, "right", "other", looked="carrot", reached="mixing bowl"),
                  trial(220, 390, "left", "no reach", looked="carrot"),
                  trial(400, 495, "right", "no reach")]
        events[-1]["referenceTrial"]["visibleChecks"] = 0
        result = review(previous, current, events, [], recent=events)["comparisons"]["reference_trials"]
        self.assertEqual(result["total"], 3)
        self.assertEqual(result["outcomes"], {"other": 1, "no reach": 1, "no shared view": 1})
        self.assertEqual(result["by_side"], {"left": {"no reach": 1},
                                            "right": {"other": 1, "no shared view": 1}, "aligned": {}})
        self.assertEqual(result["recent"][0]["lookedAt"], "carrot")
        self.assertEqual(result["recent"][0]["reachedFor"], "mixing bowl")

    def test_market_review_requires_both_the_view_and_heard_speech(self):
        previous = {"world": {"tick": 20}, "learner": {}}
        current = {"world": {"tick": 110, "ember": [0, 0, 0]}, "learner": {}, "observer_age": 1}
        events = [{"tick": 40, "who": "Iona", "kind": "counter view", "content": "Market tally and counter."},
                  {"tick": 40, "who": "Mara", "kind": "speech", "content": "Look.", "ear": [0, 0, 0, 0]},
                  {"tick": 50, "who": "Iona", "kind": "speech", "content": "Can you count the apples?"},
                  {"tick": 60, "who": "Iona", "kind": "counter missed", "content": "The display was outside her view."},
                  {"tick": 80, "who": "Iona", "kind": "counter view", "content": "Market tally and counter."},
                  {"tick": 80, "who": "Iona", "kind": "speech", "content": "Count the apples.", "ear": [0, 0, 0, 0]}]
        result = review(previous, current, events, [])
        self.assertEqual(result["market_checks"], {"heard": 1, "missed": 1})
        self.assertEqual(result["mara"]["exchanges"][0]["said"], "Count the apples.")

    def test_review_counts_replies_that_were_delivered_to_embers_ears(self):
        before = {"world": {"tick": 100}, "learner": {}}
        now = {"world": {"tick": 200, "ember": [1, 2, 3]}, "learner": {}, "sense": {}, "observer_age": 0}
        response = {"bidTick": 115, "bidKind": "vocal", "during": "offering an object"}
        speech = {"tick": 150, "who": "Mara", "kind": "speech", "content": "I heard you.",
                  "voice": "reply", "ear": [0, 0, 0], "careReply": response}
        unrelated = {**speech, "tick": 160, "voice": "other", "careReply": None}
        self.assertEqual(review(before, now, [speech], [], delivered_speech=set())["mara"]["heard_replies"], 0)
        result = review(before, now, [speech, unrelated], [], delivered_speech={"reply", "other"})["mara"]
        self.assertEqual(result["heard_replies"], 1)
        self.assertEqual(result["replies"], [{"tick": 150, "said": "I heard you.", **response}])
        self.assertEqual(review(before, {**now, "diagnostics": [[110, 118]]}, [speech], [],
                                delivered_speech={"reply"})["mara"]["heard_replies"], 0)

    def test_count_view_checks_the_audible_span_for_the_same_recording(self):
        previous = {"world": {"tick": 100}, "learner": {}}
        current = {"world": {"tick": 150}, "learner": {}, "observer_age": 0}
        count = {"tick": 110, "who": "Iona", "kind": "counted portions", "content": "East path table {Apple=1}"}
        speech = {"tick": 110, "who": "Iona", "kind": "speech", "content": "One apple.",
                  "ear": [1, 2, 3, 4], "voice": "apple-clip"}
        observation = {"tick": 115, "who": "Iona", "kind": "count observation", "content": "East path table",
                       "countLook": {"saidAt": 110, "voice": "apple-clip", "visibility": [False, True, True, False, None]}}
        recheck = {**count, "kind": "rechecked count", "content": "East path table {Apple=2} before, {Apple=1} now"}
        events = [count, recheck, speech, observation]
        complete = review(previous, current, events, [], delivered_speech={"apple-clip"},
                          delivered_spans={"apple-clip": [1, 2]})["serving_checks"]
        self.assertEqual((complete["heard_counts"], complete["clear_counts"]), (1, 1))
        self.assertEqual(complete["heard_rechecks"], 1)
        partial = review(previous, current, events, [], delivered_speech={"apple-clip"},
                         delivered_spans={"apple-clip": [1, 4]})["serving_checks"]
        self.assertEqual(partial["clear_counts"], 0)
        self.assertEqual({key: partial["views"][0][key] for key in ("clear", "observed", "audible")},
                         {"clear": 2, "observed": 3, "audible": 4})
        unrelated = review(previous, current, events, [], delivered_spans={"another-clip": [1, 2]})["serving_checks"]
        self.assertEqual(unrelated["views"], [])
        tested = review(previous, {**current, "diagnostics": [[108, 112]]}, events, [],
                        delivered_spans={"apple-clip": [1, 2]})["serving_checks"]
        self.assertEqual(tested["views"], [])

    def test_shared_objects_count_distinct_residents_ember_could_see_and_hear(self):
        previous = {"world": {"tick": 0}, "learner": {}}
        current = {"world": {"tick": 60, "ember": [0, 0, 0]}, "learner": {}, "observer_age": 1}
        events = [{"tick": 10, "who": "Mara", "kind": "showed", "content": "Apple"},
                  {"tick": 10, "who": "Mara", "kind": "speech", "content": "Apple.", "ear": [0, 0, 0, 0]},
                  {"tick": 20, "who": "Idris", "kind": "showed", "content": "Apple"},
                  {"tick": 20, "who": "Idris", "kind": "speech", "content": "Apple."},
                  {"tick": 30, "who": "Nell", "kind": "offered object", "content": "apple"},
                  {"tick": 30, "who": "Nell", "kind": "speech", "content": "An apple.", "ear": [0, 0, 0, 0]},
                  {"tick": 40, "who": "Ember", "kind": "received object", "content": "Took the apple."}]
        self.assertEqual(review(previous, current, events, [])["shared_objects"], {
            "offers_heard": {"Nell": 1}, "objects_ember_took": 1, "neighbors_named_offers": 0,
            "ember_cupboard_takes": 0,
            "object_variety": 1, "presentations_by_object": {"apple": 2},
            "seen_with_multiple_speakers": {"apple": ["Mara", "Nell"]},
        })
        events.extend([{"tick": 50, "who": "Iona", "kind": "neighbor hand reference", "content": "Apple"},
                       {"tick": 50, "who": "Iona", "kind": "speech", "content": "Apple.", "voice": "neighbor",
                        "ear": [0, 0, 0, 0]}])
        self.assertEqual(review(previous, current, events, [], delivered_speech={"neighbor"})
                         ["shared_objects"]["neighbors_named_offers"], 1)

    def test_review_counts_completed_native_eating_separately_from_care(self):
        previous = {"world": {"tick": 0}, "learner": {}}
        current = {"world": {"tick": 50, "ember": [0, 0, 0]}, "learner": {}, "observer_age": 1}
        events = [{"tick": 10, "who": "Mara", "kind": "feeding", "content": "Fed Ember Bread."},
                  {"tick": 10, "who": "Ember", "kind": "ate food", "content": "Ate Bread."},
                  {"tick": 20, "who": "Ember", "kind": "tray item", "content": "Took Apple from a serving tray."},
                  {"tick": 30, "who": "Ember", "kind": "tray item", "content": "Put Apple on a serving tray."},
                  {"tick": 40, "who": "Ember", "kind": "self meal", "content": "Ate Carrot."}]
        food = review(previous, current, events, [])["food"]
        self.assertEqual(food["ember_servings"], 1)
        self.assertEqual(food["ember_meals"], ["Ate Carrot."])

    def test_review_counts_taking_from_a_barrel_separately_from_eating(self):
        previous = {"world": {"tick": 0}, "learner": {}}
        current = {"world": {"tick": 50, "ember": [0, 0, 0]}, "learner": {}, "observer_age": 1}
        events = [{"tick": 10, "who": "Ember", "kind": "cupboard item", "content": "Took Apple from a barrel."},
                  {"tick": 20, "who": "Ember", "kind": "cupboard item", "content": "Put Apple in a barrel."},
                  {"tick": 30, "who": "Mara", "kind": "cupboard item", "content": "Took Bread from a cupboard."}]
        result = review(previous, current, events, [])
        self.assertEqual(result["shared_objects"]["ember_cupboard_takes"], 1)
        self.assertEqual(result["food"]["ember_meals"], [])

    def test_latest_independent_meal_survives_review_windows_and_excludes_diagnostics(self):
        latest = {"tick": 30, "content": "Ate Apple."}
        events = [{"who": "Mara", "kind": "feeding", "tick": 34, "content": "Fed Ember Bread."},
                  {"who": "Ember", "kind": "self meal", "tick": 35, "content": "Ate Carrot."}]
        self.assertEqual(most_recent_meal(events, latest, 40, [[35, 36]]), latest)
        self.assertEqual(most_recent_meal(events, latest, 40, []), {"tick": 35, "content": "Ate Carrot."})
        self.assertIsNone(most_recent_meal([], latest, 10, []))

    def test_review_does_not_count_an_invitation_to_look_as_a_presentation(self):
        previous = {"world": {"tick": 0}, "learner": {}}
        current = {"world": {"tick": 50, "ember": [0, 0, 0]}, "learner": {}, "observer_age": 1}
        events = [{"tick": 10, "who": "Mara", "kind": "look invitation", "content": "Here."},
                  {"tick": 10, "who": "Mara", "kind": "speech", "content": "Here.", "ear": [0, 0, 0, 0]}]
        mara = review(previous, current, events, [])["mara"]
        self.assertEqual((mara["look_invitations"], mara["grounded_turns"]), (1, 0))

    def test_hand_efforts_are_relative_and_old_motion_weights_keep_their_values(self):
        drive = np.zeros(len(MOTOR_SIZES), dtype=np.int64)
        drive[-3:] = [1, 1, 2]
        self.assertEqual(effort(drive, 4)["cycle"], -1)
        self.assertTrue(effort(drive, 4)["release"])
        self.assertEqual(effort(drive, 4)["sustainedReach"], 2)
        weights = torch.randn(20, 12)
        extended = append_channels(weights, torch.Size([25, 12]), 0)
        torch.testing.assert_close(extended[:20], weights)
        self.assertEqual(int(extended[20:].count_nonzero()), 0)

    def test_leg_continuation_requires_free_motion_and_a_previous_leg_effort(self):
        mind = Ember(width=32, depth=1)
        memory = torch.zeros(5, 32)
        prior = torch.zeros(5, len(MOTOR_SIZES), dtype=torch.long)
        prior[:4, 2] = 2
        body = torch.zeros(5, BODY_CHANNELS)
        body[[0, 1, 3, 4], 2] = -0.15
        body[1, SIDE_CONTACT] = 1
        body[3, SUPPORTED] = 1
        scores = mind.policy(memory, prior, body)
        torch.testing.assert_close(scores[2][0, 2] - scores[2][1:, 2], torch.full((4,), 2.2))
        torch.testing.assert_close(scores[2][1, 1], scores[2][0, 1])
        torch.testing.assert_close(scores[2][4, 0], scores[2][0, 0])

    def test_hand_policy_scores_one_effort_and_preserves_a_use_in_progress(self):
        options = torch.tensor(HAND_EFFORTS, dtype=torch.long)
        scores = tuple(torch.zeros(4, size) for size in MOTOR_SIZES)
        body = torch.zeros(4, BODY_CHANNELS)
        body[2:, HAND_ACTIVE] = 1
        policy, allowed = hand_policy(scores, body, options)
        torch.testing.assert_close(policy[-1][2].softmax(-1), torch.tensor([2.2, -torch.inf, -torch.inf, -torch.inf,
                                                                            -torch.inf, 0.0]).softmax(-1))
        drive = torch.zeros(4, len(MOTOR_SIZES), dtype=torch.long)
        drive[0, -3:] = torch.tensor([2, 0, 1])
        drive[1, -3:] = torch.tensor([2, 0, 0])
        drive[2, -3:] = torch.tensor([2, 0, 0])
        drive[3, -3:] = torch.tensor([0, 0, 2])
        selected, compatible = policy_choices(drive, options, allowed)
        self.assertEqual(compatible.tolist(), [False, True, False, True])
        self.assertEqual(selected[:, -1].tolist(), [0, 2, 0, 5])
        logp, entropy = policy_statistics(policy, selected)
        self.assertTrue(logp.isfinite().all() and entropy.isfinite().all())

    def test_contact_review_uses_contiguous_acknowledged_efforts(self):
        def moment(tick, stride, side_contact=False, velocity=0.0, segment=1):
            body = np.zeros(BODY_CHANNELS)
            body[SIDE_CONTACT] = side_contact
            body[2] = velocity
            drive = np.zeros(len(MOTOR_SIZES), dtype=int)
            drive[2] = stride
            return Moment({"body": body}, drive, drive, 0, segment, tick, False, consequence=True)

        replay = [moment(1, 2), moment(6, 2, side_contact=True), moment(11, 1, velocity=0.15),
                  moment(16, 1, side_contact=True, segment=2), moment(21, 2, velocity=-0.15, segment=2)]
        self.assertEqual(contact_checks(replay), {"contacts": 1, "repeats": 1, "moved_clear": 1})

    def test_rehearsal_samples_chronological_excerpts_before_the_recent_window(self):
        paths = [Path(f"{index}.npz") for index in range(1200)]
        excerpts = rehearsal_excerpts(paths)
        self.assertEqual([len(section) for section in excerpts], [16] * 8)
        starts = [int(section[0].stem) for section in excerpts]
        self.assertLess(starts[0], 100)
        self.assertGreater(starts[-1], 800)
        for section, start in zip(excerpts, starts, strict=True):
            self.assertEqual(section, paths[start:start+16])
        self.assertTrue(set(paths[-256:]).isdisjoint(path for section in excerpts for path in section))
        self.assertNotEqual(rehearsal_excerpts(paths, rotation=1), excerpts)

    def test_first_sound_in_an_excerpt_does_not_inherit_an_unrecorded_prior_turn(self):
        with TemporaryDirectory() as directory:
            model = GroundedPhrases(Path(directory), torch.nn.Identity(), Mouth(), 8, 3, torch.device("cpu"))
            track = np.zeros((12, 24))
            earlier = Encounter(np.zeros((3, 8)), track, track, onset=90, finished=100)
            later = Encounter(np.zeros((3, 8)), track, track, onset=110, finished=120)
            first_units = torch.tensor([1, 2])
            model.cache = {earlier: (torch.zeros(3, 8), first_units), later: (torch.zeros(3, 8), torch.tensor([3, 4]))}
            self.assertTrue(torch.equal(model.examples([earlier, later])[1].previous, first_units))
            self.assertEqual(model.examples([earlier, later], {later})[1].previous.numel(), 0)

    def test_phrase_training_can_mix_old_and_recent_encounters_across_updates(self):
        with TemporaryDirectory() as directory:
            model = GroundedPhrases(Path(directory), torch.nn.Identity(), Mouth(), 8, 3, torch.device("cpu"))
            model.codebook = torch.zeros(192, 36)
            track = np.zeros((12, 24))
            view = torch.zeros(3, 8)
            earlier = [Encounter(np.zeros((3, 8)), track, track, onset=t, finished=t+10) for t in range(100, 400, 20)]
            recent = [Encounter(np.zeros((3, 8)), track, track, onset=t, finished=t+10) for t in range(500, 2100, 20)]
            actual = torch.tensor([1, 2, 3])
            model.cache = {record: (view, actual) for record in earlier + recent}
            model.fit(recent, steps=2, rehearsal=[earlier])
            self.assertEqual(model.steps, 2)
            self.assertEqual(model.metrics["held"], 32)

    def test_expanded_hand_controls_preserve_the_prior_action_predictor(self):
        old_body_channels = 10
        old_motor_sizes = MOTOR_SIZES[:-1]
        sight = torch.randn(2, 16)
        previous_body = torch.randn(2, old_body_channels)
        previous_motor = torch.ones(2, len(old_motor_sizes), dtype=torch.long)
        with patch("hearth.minecraft_mind.BODY_CHANNELS", old_body_channels), patch("hearth.minecraft_mind.MOTOR_SIZES", old_motor_sizes):
            before = ActionConsequences(16)
            old_body, old_sight = before(sight, previous_body, previous_motor)
        after = ActionConsequences(16)
        parameters = dict(after.named_parameters())
        after.load_state_dict({name: expand_action_tensor(name, weight, parameters[name], old_body_channels)
                               for name, weight in before.state_dict().items()})
        body = torch.nn.functional.pad(previous_body, (0, BODY_CHANNELS - old_body_channels))
        drive = torch.nn.functional.pad(previous_motor, (0, 1))
        new_body, new_sight = after(sight, body, drive)
        torch.testing.assert_close(new_body[:, :old_body_channels], old_body)
        torch.testing.assert_close(new_sight, old_sight)
        self.assertFalse(new_body[:, old_body_channels:].any())

    def test_old_efforts_remain_predictive_examples_without_training_the_new_policy(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            shape = (1, 8)
            np.savez(path / "experience-000000000001.npz", tick=[10], segment=[0], light=np.zeros((1, 3, 45, 80)),
                     body=np.zeros((1, 9)), air=np.zeros((1, 2, 24, 32)), ink=np.zeros((1, 98)),
                     previous=np.ones(shape, dtype=np.int64), drive=np.ones(shape, dtype=np.int64), logp=[-3.0],
                     printed=[False], reward=[0.1], consequence=[True])
            converted, = experiences(path)
            np.testing.assert_array_equal(converted.drive, [1] * 8 + [0, 0, 0])
            np.testing.assert_array_equal(converted.previous, converted.drive)
            self.assertFalse(converted.consequence)

    def test_old_frames_keep_their_pixels_when_restored_at_native_shape(self):
        before = np.random.default_rng(12).integers(0, 256, (3, 3, 45, 80), dtype=np.uint8)
        restored = native_resolution(before)
        self.assertEqual(restored.shape[-2:], VISION_SIZE[::-1])
        np.testing.assert_array_equal(restored[..., ::2, ::2], before)
        self.assertIs(native_resolution(restored), restored)

    def test_vocal_practice_gets_the_mixed_recording_after_it_was_heard(self):
        with TemporaryDirectory() as folder:
            body = Path(folder)
            (body / "hearing").mkdir()
            for index, levels in enumerate(([1600, 1000], [700, 1500]), 1):
                clip = body / f"hearing/{index:09d}.wav"
                with wave.open(str(clip), "wb") as audio:
                    audio.setparams((2, 2, 16_000, 0, "NONE", "not compressed"))
                    audio.writeframes(np.tile(levels, (3200, 1)).astype("<i2").tobytes())
                clip.with_suffix(".tick").write_text("1")
            clip.with_suffix(".self").touch()
            ears = Ears(body, 0)
            heard = AudibleEvents(body / "perceived")
            ears.receive(2, HEARING_DELAY + 1, HEARING_DELAY + 6)
            heard.hear(ears.span, 5, False, ears.span_clock)
            recording, = heard.arrivals
            self.assertFalse(recording.exists())
            self.assertFalse(heard.completed)
            self.assertEqual(heard.arrival_ticks, {recording: 1})
            ears.receive(2, HEARING_DELAY + 6, HEARING_DELAY + 16)
            heard.hear(ears.span, 15, False)
            self.assertEqual(heard.other, recording)
            self.assertEqual(heard.completed, [recording])
            with wave.open(str(recording), "rb") as audio:
                captured = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2").reshape(-1, 2)
            np.testing.assert_array_equal(captured[:3200], np.tile([2300, 2500], (3200, 1)))
            self.assertFalse(captured[3200:].any())
            self.assertEqual(ears.clips, 1)
            self.assertEqual(ears.own_clips, 1)

    def test_ear_mixes_only_physical_overlap_between_packets_from_the_same_poll(self):
        with TemporaryDirectory() as folder:
            body = Path(folder)
            (body / "hearing").mkdir()
            for index, (onset, level) in enumerate(((40, 2000), (42, 1500), (36, 700)), 1):
                clip = body / f"hearing/{index:09d}.wav"
                with wave.open(str(clip), "wb") as recording:
                    recording.setparams((2, 2, 16_000, 0, "NONE", "not compressed"))
                    recording.writeframes(np.full((2400, 2), level, dtype="<i2").tobytes())
                clip.with_suffix(".tick").write_text(str(onset))
            ears = Ears(body, 0)
            ears.receive(3, HEARING_DELAY + 40, HEARING_DELAY + 45)
            levels = (ears.span[:, 0] * 32768).reshape(-1, 800)
            np.testing.assert_array_equal(levels, np.repeat([[2000], [2000], [3500], [1500], [1500]], 800, axis=1))
            self.assertEqual(ears.span_clock[1600], 42 * 800)
            self.assertEqual((ears.late, ears.expired), (1, 1))

    def test_vocal_effort_applies_at_the_sample_clock_instead_of_the_render_frame(self):
        with TemporaryDirectory() as folder:
            heard = AudibleEvents(Path(folder))
            span = np.full((1600, 2), 0.08, dtype=np.float32)
            clock = np.arange(40 * 800, 42 * 800, dtype=np.int64)
            effort_blocks = np.r_[np.zeros(5, dtype=bool), np.ones(5, dtype=bool)]
            heard.hear(span, 66, effort_blocks, clock)
            recording, = heard.arrivals
            self.assertEqual(heard.arrival_ticks[recording], 40)
            np.testing.assert_array_equal(listening_pressure(span, effort_blocks)[:800], span[:800])
            self.assertFalse(listening_pressure(span, effort_blocks)[800:].any())
            heard.hear(np.zeros((EAR_PAUSE * EAR_BLOCK, 2), dtype=np.float32), 75, False)
            self.assertEqual(heard.completed_ends[recording], 41)

    def test_ear_keeps_a_spoken_exchange_through_a_short_pause(self):
        with TemporaryDirectory() as folder:
            heard = AudibleEvents(Path(folder))
            voice = np.full((10 * EAR_BLOCK, 2), 0.08, dtype=np.float32)
            pause = np.zeros((25 * EAR_BLOCK, 2), dtype=np.float32)
            heard.hear(np.concatenate((voice, pause, -voice)), 9, False)
            recording, = heard.arrivals
            self.assertFalse(heard.completed)
            heard.hear(np.zeros((EAR_PAUSE * EAR_BLOCK, 2), dtype=np.float32), 17, False)
            self.assertEqual(heard.completed, [recording])
            with wave.open(str(recording), "rb") as clip:
                samples = np.frombuffer(clip.readframes(45 * EAR_BLOCK), dtype="<i2").reshape(-1, 2)
            self.assertTrue((samples[:10*EAR_BLOCK] > 0).all())
            self.assertFalse(samples[10*EAR_BLOCK:35*EAR_BLOCK].any())
            self.assertTrue((samples[35*EAR_BLOCK:] < 0).all())

    def test_listening_retains_two_clauses_separated_by_a_pause(self):
        with TemporaryDirectory() as folder:
            heard = AudibleEvents(Path(folder), pause=LISTENING_PAUSE, limit=LISTENING_LIMIT)
            voice = np.full((10 * EAR_BLOCK, 2), 0.08, dtype=np.float32)
            pause = np.zeros((60 * EAR_BLOCK, 2), dtype=np.float32)
            heard.hear(np.concatenate((voice, pause, -voice)), 16, False, np.arange(80 * EAR_BLOCK))
            recording, = heard.arrivals
            self.assertFalse(heard.completed)
            heard.hear(np.zeros((LISTENING_PAUSE * EAR_BLOCK, 2), dtype=np.float32), 35, False)
            self.assertEqual(heard.completed, [recording])
            self.assertEqual(heard.completed_ends[recording], 15)

    def test_an_event_after_a_vocal_command_is_still_heard_but_does_not_prompt_an_echo(self):
        with TemporaryDirectory() as folder:
            heard = AudibleEvents(Path(folder))
            heard.hear(np.full((3200, 2), 0.08, dtype=np.float32), 1, True)
            heard.hear(np.zeros((EAR_PAUSE * EAR_BLOCK, 2), dtype=np.float32), 9, False)
            self.assertEqual(heard.mixed, 1)
            self.assertFalse(heard.completed)
            self.assertIsNone(heard.other)
            self.assertEqual(len(heard.after_vocal_effort), 1)

    def test_one_listening_clip_keeps_a_reply_across_the_end_of_embers_vocal_effort(self):
        with TemporaryDirectory() as folder:
            raw = AudibleEvents(Path(folder) / "raw")
            listening = AudibleEvents(Path(folder) / "listening")
            own = np.full((3200, 2), 0.18, dtype=np.float32)
            blocks = np.ones(3200 // EAR_BLOCK, dtype=bool)
            raw.hear(own, 20, blocks)
            listening.hear(listening_pressure(own, blocks), 20, False)
            self.assertFalse(listening.arrivals)
            outside = (np.sin(np.arange(3200) / 10) * 0.12).astype(np.float32)
            first = np.stack((outside, np.zeros_like(outside)), axis=1)
            raw.hear(own + first, 24, blocks)
            listening.hear(listening_pressure(own + first, blocks), 24, False,
                           np.arange(20 * 800, 24 * 800))
            scene, = listening.arrivals
            final = np.stack((outside * 0.7, outside * 0.9), axis=1)
            raw.hear(final, 28, False)
            listening.hear(listening_pressure(final, ~blocks), 28, False, np.arange(24 * 800, 28 * 800))
            self.assertFalse(listening.arrivals)
            self.assertFalse(listening.completed)
            quiet = np.zeros((EAR_PAUSE * EAR_BLOCK, 2), dtype=np.float32)
            raw.hear(quiet, 36, False)
            listening.hear(quiet, 36, False)
            self.assertIsNone(raw.other)
            self.assertEqual(len(raw.after_vocal_effort), 1)
            self.assertEqual(listening.other, scene)
            self.assertEqual(listening.completed, [scene])
            self.assertEqual(listening.completed_onsets[scene], 20)
            self.assertEqual(listening.completed_ends[scene], 27)
            with wave.open(str(scene), "rb") as audio:
                heard = np.frombuffer(audio.readframes(6400), dtype="<i2").reshape(-1, 2) / 32768
            np.testing.assert_allclose(heard[:3200, 0], outside * 0.5, atol=1 / 32768)
            np.testing.assert_allclose(heard[:3200, 1], -outside * 0.5, atol=1 / 32768)
            np.testing.assert_allclose(heard[3200:], final, atol=1 / 32768)

    def test_vocal_feedback_checks_an_audible_return_against_the_heard_example(self):
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            repeat = directory / "000000000113-000001.wav"
            samples = np.arange(16_000) / 16_000
            repeat.write_bytes(pcm(0.16 * np.sin(2 * np.pi * np.where(samples < 0.5, 200, 510) * samples)))
            bands = heard_bands(repeat)
            voice = VocalPractice(directory, torch.device("cpu"), 8)
            voice.trial = VocalTrial(100, bands, bands, imitation=True)
            voice.hear_attempt([repeat])
            self.assertEqual(voice.ear_feedback["imitations"], 1)
            self.assertGreater(voice.trial.match_margin, 0.5)
            voice.hear_attempt([repeat])
            self.assertEqual(voice.ear_feedback["imitations"], 1)

    def test_a_new_heard_turn_can_end_the_previous_vocal_wait(self):
        with TemporaryDirectory() as folder:
            voice = VocalPractice(Path(folder), torch.device("cpu"), 8)
            context = torch.zeros((1, 8))
            turn = Path(folder) / "heard-during-cooldown.wav"
            voice.steps = 1
            voice.recent_clip = turn
            voice.busy_until = 130
            voice.pending = (100, context, 1., None, None, 0.5, 0., 0., 0.)
            self.assertIsNone(voice.decide(131, context, turn, 0.5, 0., listening=True))
            self.assertIsNone(voice.pending)
            self.assertEqual(voice.opportunities, 1)

    def test_vocal_imitation_preserves_the_duration_and_order_of_long_heard_sound(self):
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            clip = directory / "heard.wav"
            time = np.arange(32_000) / 16_000
            samples = 0.16 * np.sin(2 * np.pi * np.where(time < 1, 200, 420) * time)
            clip.write_bytes(pcm(samples))
            voice = VocalPractice(directory, torch.device("cpu"), 8)
            with patch("hearth.minecraft_voice.fit"):
                voice.listen(clip)
            expected = normalize_length(heard_bands(clip))
            torch.testing.assert_close(voice.condition[0], expected)
            commands = voice.mouth.imitate(voice.condition)[0]
            pulse = b64decode(voice_effort(commands, 1)["bands"])
            with wave.open(BytesIO(render_effort(pulse)), "rb") as recording:
                self.assertGreater(recording.getnframes() / recording.getframerate(), 1.9)

    def test_phrase_context_restores_old_vocal_positions_and_optimizer_moments(self):
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            mouth = Mouth()
            mouth.order = torch.nn.Parameter(mouth.order[:32].detach().clone())
            optimizer = torch.optim.AdamW(mouth.parameters())
            mouth.order.square().mean().backward()
            optimizer.step()
            previous = optimizer.state[mouth.order]["exp_avg"]
            save(mouth, optimizer, directory, 1, [])
            continued = VocalPractice(directory, torch.device("cpu"), 8)
            order = continued.mouth.order
            moment = continued.optimizer.state[order]["exp_avg"]
            torch.testing.assert_close(order[:32], mouth.order)
            torch.testing.assert_close(moment[:32], previous)
            self.assertEqual(moment.shape, order.shape)
            self.assertFalse(moment[32:].count_nonzero())

    def test_scene_pair_keeps_the_onset_view_and_waits_for_hearing_to_finish(self):
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            clip = directory / "000000001.wav"
            clip.write_bytes(pcm((np.sin(np.arange(24_000) / 13) * 0.2).astype(np.float32)))
            grounding = VocalGrounding(directory, torch.nn.Identity(), Mouth(), 4, torch.device("cpu"))
            onset = np.full((3, 3, 45, 80), 12, dtype=np.uint8)
            later = np.full_like(onset, 44)
            grounding.observe(5, onset, [clip], [])
            self.assertEqual(grounding.count, 0)
            grounding.observe(15, later, [], [clip])
            self.assertEqual(grounding.count, 1)
            np.testing.assert_array_equal(grounding.history[-1].view, onset)
            full = grounding.history[-1].full_sound
            self.assertGreater(full.shape[-1], grounding.history[-1].sound.shape[-1])
            np.testing.assert_array_equal(full, heard_bands(clip).numpy().astype(np.float16))
            grounding.observe(20, later, [], [clip])
            self.assertEqual(grounding.count, 1)
            restored = VocalGrounding(directory, torch.nn.Identity(), Mouth(), 4, torch.device("cpu"))
            np.testing.assert_array_equal(restored.history[-1].full_sound, full)
            self.assertIsNone(restored.history[-1].listening_print)
            paired = directory / "000000002.wav"
            paired.write_bytes(clip.read_bytes())
            grounding.observe(50, onset, [paired], [], clocks={paired: 25})
            lettering = "Pêche".encode()
            grounding.observe(65, later, [], [paired], endings={paired: 35},
                              ink=[(26, lettering), (31, lettering), (35, b"")])
            self.assertIsNone(grounding.history[-1].listening_print)
            grounding.observe(51, onset, [paired], [], clocks={paired: 25})
            grounding.observe(66, later, [], [paired], endings={paired: 35},
                              ink=[(26, lettering), (31, lettering), (36, b"")],
                              grasps=[GraspView(29, 34, later[-1])])
            grounding.persist()
            restored = VocalGrounding(directory, torch.nn.Identity(), Mouth(), 4, torch.device("cpu"))
            self.assertEqual(restored.history[-1].listening_print, lettering)
            self.assertEqual(restored.printed_listening, 1)
            self.assertEqual(restored.grasp_views, 1)
            self.assertEqual(restored.history[-1].grasp.grasped, 29)
            np.testing.assert_array_equal(restored.history[-1].grasp.frame, native_resolution(later[-1]))

    def test_delayed_sound_uses_only_views_already_seen_at_its_physical_onset(self):
        with TemporaryDirectory() as folder:
            body = Path(folder)
            (body / "hearing").mkdir()
            clip = body / "hearing/000000001.wav"
            levels = np.r_[np.zeros(1600), 1900 + np.sin(np.arange(2400)) * 200].astype("<i2")
            with wave.open(str(clip), "wb") as audio:
                audio.setparams((2, 2, 16_000, 0, "NONE", "not compressed"))
                audio.writeframes(np.repeat(levels[:, None], 2, axis=1).tobytes())
            clip.with_suffix(".tick").write_text("40")
            ears = Ears(body, 0)
            heard = AudibleEvents(body / "perceived")
            grounding = VocalGrounding(body, torch.nn.Identity(), Mouth(), 4, torch.device("cpu"))
            vision = [(tick, np.full((3, 45, 80), tick, dtype=np.uint8)) for tick in (30, 35, 40, 45, 55)]
            late = np.stack([view for _, view in vision[-3:]])
            ears.receive(1, HEARING_DELAY + 40, HEARING_DELAY + 45)
            heard.hear(ears.span, 55, False, ears.span_clock)
            recording, = heard.arrivals
            self.assertEqual(heard.arrival_ticks[recording], 42)
            grounding.observe(55, late, heard.arrivals, heard.completed, clocks=heard.arrival_ticks, vision=vision)
            ears.receive(1, HEARING_DELAY + 45, HEARING_DELAY + 54)
            heard.hear(ears.span, 64, False, ears.span_clock)
            grounding.observe(64, late, heard.arrivals, heard.completed, clocks=heard.arrival_ticks, vision=vision)
            self.assertEqual(grounding.timed_views, 1)
            self.assertEqual(grounding.history[-1].onset, 55)
            np.testing.assert_array_equal(grounding.history[-1].view[:, 0, 0, 0], [30, 35, 40])
            with np.load(next((body / "scenes").glob("*.npz"))) as archived:
                self.assertEqual(int(archived["physical_onset"]), 42)
                self.assertEqual(int(archived["scene_tick"]), 40)

    def test_opposite_positions_change_stereo_without_exposing_position(self):
        voice = pcm(np.r_[np.zeros(100), 0.55, np.zeros(100)].astype(np.float32))

        def hear(source, listener=(0, 0, 0, 0)):
            with wave.open(BytesIO(spatial_audio(voice, source, listener))) as recording:
                self.assertEqual(recording.getnchannels(), 2)
                return np.frombuffer(recording.readframes(recording.getnframes()), dtype="<i2").reshape(-1,2)

        left = hear((2,0,0))
        right = hear((-2,0,0))
        np.testing.assert_array_equal(left[:,0],right[:,1])
        self.assertGreater(left[:,0].max(),left[:,1].max())
        self.assertLess(left[:,0].argmax(),left[:,1].argmax())
        np.testing.assert_array_equal(hear((2,0,0),(0,0,0,180)),right)
        self.assertLess(hear((5,0,0)).max(),left.max())

    def test_expression_cannot_read_current_target_or_future(self):
        model = Ember(width=32, depth=1).eval()
        with torch.inference_mode():
            sensed = torch.randn((1, 6, len(MODALITIES), model.width))
            motor = torch.zeros((1, 6, len(MOTOR_SIZES)), dtype=torch.long)
            conceal = torch.tensor([[False, False, True, False, False, False]])
            memory = model.remember(model.events(sensed, motor, conceal))
            changed = sensed.clone()
            changed[:, 2, 3] += 50
            changed[:, 3:] *= -10
            revised = model.remember(model.events(changed, motor, conceal))
            torch.testing.assert_close(memory[:, :3], revised[:, :3])
            prefix = torch.randint(0, 256, (1, PRINT_BYTES))
            initial = model.write_logits(memory[:, 2], prefix)
            prefix[:, 6:] = (prefix[:, 6:] + 143) % 256
            updated = model.write_logits(memory[:, 2], prefix)
            torch.testing.assert_close(initial[:, :6], updated[:, :6])

    def test_sound_outcomes_use_past_context_and_the_three_sound_controls(self):
        model = AcousticOutcome(8)
        memory = torch.randn(1, 40, 8, requires_grad=True)
        sound = torch.randn(1, 40, 8, requires_grad=True)
        sight = torch.randn(1, 40, 8)
        audible = torch.zeros(1, 40, dtype=torch.bool)
        audible[:, [1, 2, 3, 25, 26, 27]] = True
        ticks = torch.arange(40)[None] * 5
        received = []
        with model.change.register_forward_pre_hook(lambda _module, inputs: received.append(inputs[0].detach())):
            result = model.errors(memory, sound, sight, audible, ticks)
            changed = sight.clone()
            changed[:, 5:8] += 3
            revised = model.errors(memory, sound, changed, audible, ticks)
        self.assertEqual(result.shape, (2, 3))
        self.assertFalse(torch.equal(result[0], revised[0]))
        torch.testing.assert_close(received[0], received[1])
        torch.testing.assert_close(received[0][:, 0, :8], memory[0, [0, 24]])
        torch.testing.assert_close(received[0][:, 0, 8:], received[0].flip(0)[:, 1, 8:])
        self.assertFalse(received[0][:, 2, 8:].count_nonzero())
        result.mean().backward()
        self.assertGreater(int(memory.grad.count_nonzero()), 0)
        self.assertGreater(int(sound.grad.count_nonzero()), 0)
        self.assertFalse(memory.grad[0, [1, 2, 3, 5, 6, 7, 25, 26, 27]].count_nonzero())
        self.assertIsNone(model.errors(memory, sound, sight, torch.zeros_like(audible), ticks))

    def test_sound_outcomes_use_frames_from_the_physical_cue_clock(self):
        memory = torch.randn(1, 44, 8)
        sound = torch.randn_like(memory)
        sight = torch.randn_like(memory)
        audible = torch.zeros(1, 44, dtype=torch.bool)
        audible[:, [1, 2, 3, 7, 8, 9, 31, 32, 33]] = True
        ticks = torch.arange(44)[None] * 5
        past, actual, foil, target = AcousticOutcome.examples(
            memory, sound, sight, audible, ticks, delay_ticks=HEARING_DELAY)
        # The first audible interval is too old for this camera window.
        torch.testing.assert_close(past, memory[0, [1, 25]])
        torch.testing.assert_close(actual[0], sound[0, 7:10].flatten())
        torch.testing.assert_close(foil[0], sound[0, 31:34].flatten())
        torch.testing.assert_close(target[0], sight[0, 6:9].mean(0) - sight[0, 1])
        # A gap blocks the older camera view from serving as context for the cue.
        ticks[:, 1:7] = torch.tensor([0, 0, 0, 0, 0, 35])
        audible[:, 1:4] = False
        self.assertIsNone(AcousticOutcome.examples(memory, sound, sight, audible, ticks, delay_ticks=HEARING_DELAY))
