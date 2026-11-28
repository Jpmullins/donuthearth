from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import wave

import numpy as np
import torch

from hearth.english.voice import pcm
from hearth.minecraft_ember import Ears
from hearth.minecraft_mind import Ember, MODALITIES, PRINT_BYTES
from hearth.minecraft_residents import spatial_audio


class MinecraftSensesTest(TestCase):
    def test_vocal_practice_gets_the_recording_after_it_was_heard(self):
        with TemporaryDirectory() as folder:
            body = Path(folder)
            (body / "hearing").mkdir()
            clip = body / "hearing/000000001.wav"
            with wave.open(str(clip), "wb") as audio:
                audio.setparams((2, 2, 16_000, 0, "NONE", "not compressed"))
                audio.writeframes(np.ones((12_000, 2), dtype="<i2").tobytes())
            ears = Ears(body, 0)
            for _ in range(2):
                ears.receive(1, 5)
                self.assertIsNone(ears.other)
            ears.receive(1, 5)
            self.assertEqual(ears.other, clip)
            self.assertEqual(ears.clips, 1)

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
