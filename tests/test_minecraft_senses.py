from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import wave

import numpy as np
import torch

from hearth.english.voice import pcm
from hearth.minecraft_ember import Ears
from hearth.minecraft_grounding import VocalGrounding
from hearth.minecraft_mind import Ember, MODALITIES, PRINT_BYTES, VISION_SIZE, native_resolution
from hearth.minecraft_residents import spatial_audio
from hearth.minecraft_voice import Mouth


class MinecraftSensesTest(TestCase):
    def test_old_frames_keep_their_pixels_when_restored_at_native_shape(self):
        before = np.random.default_rng(12).integers(0, 256, (3, 3, 45, 80), dtype=np.uint8)
        restored = native_resolution(before)
        self.assertEqual(restored.shape[-2:], VISION_SIZE[::-1])
        np.testing.assert_array_equal(restored[..., ::2, ::2], before)
        self.assertIs(native_resolution(restored), restored)

    def test_vocal_practice_gets_the_recording_after_it_was_heard(self):
        with TemporaryDirectory() as folder:
            body = Path(folder)
            (body / "hearing").mkdir()
            clip = body / "hearing/000000001.wav"
            with wave.open(str(clip), "wb") as audio:
                audio.setparams((2, 2, 16_000, 0, "NONE", "not compressed"))
                audio.writeframes(np.ones((12_000, 2), dtype="<i2").tobytes())
            ears = Ears(body, 0)
            ears.receive(1, 5)
            self.assertEqual(ears.arrivals, [clip])
            self.assertFalse(ears.completed)
            self.assertIsNone(ears.other)
            ears.receive(1, 5)
            self.assertIsNone(ears.other)
            ears.receive(1, 5)
            self.assertEqual(ears.other, clip)
            self.assertEqual(ears.completed, [clip])
            self.assertEqual(ears.clips, 1)

    def test_scene_pair_keeps_the_onset_view_and_waits_for_hearing_to_finish(self):
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            clip = directory / "000000001.wav"
            clip.write_bytes(pcm((np.sin(np.arange(4500) / 13) * 0.2).astype(np.float32)))
            grounding = VocalGrounding(directory, torch.nn.Identity(), Mouth(), 4, torch.device("cpu"))
            onset = np.full((3, 3, 45, 80), 12, dtype=np.uint8)
            later = np.full_like(onset, 44)
            grounding.observe(5, onset, [clip], [])
            self.assertEqual(grounding.count, 0)
            grounding.observe(15, later, [], [clip])
            self.assertEqual(grounding.count, 1)
            np.testing.assert_array_equal(grounding.history[-1].view, onset)
            grounding.observe(20, later, [], [clip])
            self.assertEqual(grounding.count, 1)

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
            motor = torch.zeros((1, 6, 8), dtype=torch.long)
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
