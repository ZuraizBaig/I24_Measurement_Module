
"""Tests for advanced I24 EMG preprocessing filters."""

import unittest

import numpy as np

from i24_emg.preprocessing.filters import (
    lowpass_filter,
    highpass_filter,
    bandpass_filter,
    notch_filter,
    detrend_signal,
    full_wave_rectify,
    moving_average_envelope,
    rms_envelope,
    detect_artifacts,
    signal_quality_metrics,
)


class TestAdvancedFilters(unittest.TestCase):

    def setUp(self):
        self.fs = 4000.0
        self.duration = 2.0
        self.time = np.arange(
            int(self.fs * self.duration)
        ) / self.fs

    def test_lowpass_filter_reduces_high_frequency(self):
        signal = (
            np.sin(2 * np.pi * 100 * self.time)
            + np.sin(2 * np.pi * 800 * self.time)
        )

        filtered = lowpass_filter(
            signal, self.fs, cutoff_hz=200.0
        )

        self.assertEqual(filtered.shape, signal.shape)
        self.assertLess(
            np.std(filtered - np.sin(2 * np.pi * 100 * self.time)),
            0.2,
        )

    def test_highpass_filter_reduces_low_frequency(self):
        low_frequency = np.sin(2 * np.pi * 5 * self.time)
        high_frequency = np.sin(2 * np.pi * 100 * self.time)
        signal = low_frequency + high_frequency

        filtered = highpass_filter(
            signal, self.fs, cutoff_hz=20.0
        )

        reference = highpass_filter(
            high_frequency, self.fs, cutoff_hz=20.0
        )

        self.assertEqual(filtered.shape, signal.shape)
        self.assertLess(np.std(filtered - reference), 0.2)

    def test_bandpass_filter_preserves_shape(self):
        signal = np.sin(2 * np.pi * 100 * self.time)

        filtered = bandpass_filter(
            signal,
            self.fs,
            lowcut_hz=20.0,
            highcut_hz=450.0,
        )

        self.assertEqual(filtered.shape, signal.shape)
        self.assertTrue(np.all(np.isfinite(filtered)))

    def test_bandpass_rejects_invalid_cutoffs(self):
        signal = np.ones(1000)

        with self.assertRaises(ValueError):
            bandpass_filter(
                signal,
                self.fs,
                lowcut_hz=450.0,
                highcut_hz=20.0,
            )

    def test_notch_filter_reduces_50_hz_component(self):
        signal = (
            np.sin(2 * np.pi * 50 * self.time)
            + 0.5 * np.sin(2 * np.pi * 100 * self.time)
        )

        filtered = notch_filter(
            signal,
            self.fs,
            notch_hz=50.0,
            quality_factor=30.0,
        )

        self.assertEqual(filtered.shape, signal.shape)
        self.assertLess(np.std(filtered), np.std(signal))

    def test_detrend_constant(self):
        signal = np.ones(1000) * 5.0

        filtered = detrend_signal(signal, method="constant")

        self.assertAlmostEqual(float(np.mean(filtered)), 0.0, places=10)

    def test_detrend_linear(self):
        signal = np.linspace(0.0, 10.0, 1000)

        filtered = detrend_signal(signal, method="linear")

        self.assertLess(np.max(np.abs(filtered)), 1e-10)

    def test_rectification(self):
        signal = np.array([-3.0, -1.0, 0.0, 2.0])

        result = full_wave_rectify(signal)

        np.testing.assert_array_equal(
            result,
            np.array([3.0, 1.0, 0.0, 2.0]),
        )

    def test_moving_average_envelope(self):
        signal = np.ones(1000) * -2.0

        envelope = moving_average_envelope(
            signal,
            self.fs,
            window_ms=50.0,
        )

        self.assertEqual(envelope.shape, signal.shape)
        np.testing.assert_allclose(envelope, 2.0)

    def test_rms_envelope_constant_signal(self):
        signal = np.ones(1000) * 3.0

        envelope = rms_envelope(
            signal,
            self.fs,
            window_ms=50.0,
        )

        self.assertEqual(envelope.shape, signal.shape)
        np.testing.assert_allclose(envelope, 3.0)

    def test_rms_envelope_nonnegative(self):
        signal = np.sin(2 * np.pi * 100 * self.time)

        envelope = rms_envelope(
            signal,
            self.fs,
            window_ms=50.0,
        )

        self.assertTrue(np.all(envelope >= 0.0))
        self.assertEqual(envelope.shape, signal.shape)

    def test_artifact_detection_flags_spike(self):
        signal = np.zeros(1000)
        signal[500] = 100.0

        mask = detect_artifacts(
            signal,
            threshold_sigma=6.0,
            method="mad",
        )

        self.assertEqual(mask.shape, signal.shape)
        self.assertTrue(mask[500])

    def test_artifact_detection_returns_boolean_mask(self):
        signal = np.sin(2 * np.pi * 100 * self.time)

        mask = detect_artifacts(signal)

        self.assertEqual(mask.dtype, np.bool_)
        self.assertEqual(mask.shape, signal.shape)

    def test_quality_metrics(self):
        signal = np.array([1.0, -1.0, 1.0, -1.0])

        metrics = signal_quality_metrics(
            signal,
            sampling_rate_hz=1000.0,
        )

        self.assertEqual(metrics["sample_count"], 4)
        self.assertEqual(metrics["sampling_rate_hz"], 1000.0)
        self.assertAlmostEqual(metrics["rms"], 1.0)
        self.assertAlmostEqual(metrics["peak_absolute"], 1.0)
        self.assertAlmostEqual(metrics["peak_to_peak"], 2.0)

    def test_quality_metrics_clipping(self):
        signal = np.array([0.1, 0.5, 1.0, -1.0])

        metrics = signal_quality_metrics(
            signal,
            sampling_rate_hz=1000.0,
            clipping_threshold=1.0,
        )

        self.assertEqual(metrics["clipped_sample_count"], 2)
        self.assertAlmostEqual(
            metrics["clipped_sample_fraction"], 0.5
        )

    def test_invalid_sampling_rate(self):
        signal = np.ones(1000)

        with self.assertRaises(ValueError):
            lowpass_filter(
                signal,
                sampling_rate_hz=0.0,
            )

    def test_invalid_empty_signal(self):
        with self.assertRaises(ValueError):
            full_wave_rectify(np.array([]))

    def test_input_signal_is_not_modified(self):
        signal = np.sin(2 * np.pi * 100 * self.time)
        original = signal.copy()

        bandpass_filter(signal, self.fs)

        np.testing.assert_array_equal(signal, original)


if __name__ == "__main__":
    unittest.main()
