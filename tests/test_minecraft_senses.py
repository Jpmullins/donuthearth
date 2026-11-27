from io import BytesIO
from unittest import TestCase
import wave

import numpy as np

from hearth.english.voice import pcm
from hearth.minecraft_residents import spatial_audio


class MinecraftSensesTest(TestCase):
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
