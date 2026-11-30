
"""Functionality tests for I24 EMG preprocessing data models."""

import unittest

import numpy as np

from i24_emg.preprocessing.models import (
    FilterConfig,
    EnvelopeConfig,
    PreprocessingResult,
)


class TestFilterConfig(unittest.TestCase):

    def test_default_configuration(self):
        config = FilterConfig()

        self.assertEqual(config.sampling_rate_hz, 4000.0)
        self.assertEqual(config.lowcut_hz, 20.0)
        self.assertEqual(config.highcut_hz, 450.0)
        self.assertEqual(config.notch_hz, 50.0)
        self.assertEqual(config.filter_order, 4)

    def test_custom_configuration(self):
        config = FilterConfig(
            sampling_rate_hz=2000.0,
            lowcut_hz=10.0,
            highcut_hz=400.0,
            notch_hz=60.0,
            filter_order=3,
        )

        self.assertEqual(config.sampling_rate_hz, 2000.0)
        self.assertEqual(config.lowcut_hz, 10.0)
        self.assertEqual(config.highcut_hz, 400.0)
        self.assertEqual(config.notch_hz, 60.0)
        self.assertEqual(config.filter_order, 3)


class TestEnvelopeConfig(unittest.TestCase):

    def test_default_configuration(self):
        config = EnvelopeConfig()

        self.assertEqual(config.method, "rms")
        self.assertEqual(config.window_ms, 50.0)
        self.assertTrue(config.rectify)

    def test_custom_configuration(self):
        config = EnvelopeConfig(
            method="moving_average",
            window_ms=100.0,
            rectify=False,
        )

        self.assertEqual(config.method, "moving_average")
        self.assertEqual(config.window_ms, 100.0)
        self.assertFalse(config.rectify)


class TestPreprocessingResult(unittest.TestCase):

    def setUp(self):
        self.signal = np.array([0.1, -0.2, 0.3, -0.4])

    def test_result_preserves_signal(self):
        result = PreprocessingResult(
            signal=self.signal.copy(),
            sampling_rate_hz=4000.0,
        )

        np.testing.assert_array_equal(result.signal, self.signal)

    def test_sample_count(self):
        result = PreprocessingResult(
            signal=self.signal.copy(),
            sampling_rate_hz=4000.0,
        )

        self.assertEqual(result.sample_count, 4)

    def test_duration_calculation(self):
        result = PreprocessingResult(
            signal=self.signal.copy(),
            sampling_rate_hz=4000.0,
        )

        self.assertAlmostEqual(result.duration_seconds, 4 / 4000.0)

    def test_channel_stages_and_metadata(self):
        result = PreprocessingResult(
            signal=self.signal.copy(),
            sampling_rate_hz=4000.0,
            channel="EMG1",
            stages=["notch_50Hz", "bandpass_20_450Hz"],
            metadata={"source": "synthetic_test"},
        )

        self.assertEqual(result.channel, "EMG1")
        self.assertEqual(len(result.stages), 2)
        self.assertEqual(
            result.metadata["source"],
            "synthetic_test",
        )

    def test_empty_signal_rejected(self):
        with self.assertRaises(ValueError):
            PreprocessingResult(
                signal=np.array([]),
                sampling_rate_hz=4000.0,
            )

    def test_multidimensional_signal_rejected(self):
        with self.assertRaises(ValueError):
            PreprocessingResult(
                signal=np.zeros((4, 2)),
                sampling_rate_hz=4000.0,
            )

    def test_invalid_sampling_rate_rejected(self):
        with self.assertRaises(ValueError):
            PreprocessingResult(
                signal=self.signal.copy(),
                sampling_rate_hz=0.0,
            )


if __name__ == "__main__":
    unittest.main()
