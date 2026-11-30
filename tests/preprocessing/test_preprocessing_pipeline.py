
"""Functionality tests for the I24 EMG preprocessing pipeline."""

import unittest

import numpy as np

from i24_emg.preprocessing.models import FilterConfig, EnvelopeConfig
from i24_emg.preprocessing.pipeline import EMGPreprocessingPipeline


class TestEMGPreprocessingPipeline(unittest.TestCase):

    def setUp(self):
        self.fs = 4000.0
        self.signal = np.random.default_rng(42).normal(
            0.0, 1.0, 4000
        )

    def test_default_configuration(self):
        """Default pipeline configuration is initialized."""
        pipeline = EMGPreprocessingPipeline()

        self.assertTrue(pipeline.apply_notch)
        self.assertTrue(pipeline.apply_bandpass)
        self.assertFalse(pipeline.calculate_envelope)

    def test_processing_without_filters(self):
        """Pipeline can run with filters and envelope disabled."""
        pipeline = EMGPreprocessingPipeline(
            apply_notch=False,
            apply_bandpass=False,
            calculate_envelope=False,
        )

        result = pipeline.process(self.signal)

        np.testing.assert_allclose(result.signal, self.signal)
        self.assertEqual(result.sampling_rate_hz, self.fs)
        self.assertEqual(result.stages, [])

    def test_output_shape_is_preserved(self):
        """Filtering preserves the number of samples."""
        pipeline = EMGPreprocessingPipeline()
        result = pipeline.process(self.signal)

        self.assertEqual(result.signal.shape, self.signal.shape)

    def test_input_signal_is_not_modified(self):
        """Processing does not mutate the input array."""
        original = self.signal.copy()
        pipeline = EMGPreprocessingPipeline()

        pipeline.process(self.signal)

        np.testing.assert_array_equal(self.signal, original)

    def test_channel_and_metadata_are_preserved(self):
        """Channel and metadata appear in the result."""
        metadata = {"source": "synthetic_test", "session": 1}
        pipeline = EMGPreprocessingPipeline(
            apply_notch=False,
            apply_bandpass=False,
            channel="EMG1",
        )

        result = pipeline.process(
            self.signal,
            metadata=metadata,
        )

        self.assertEqual(result.channel, "EMG1")
        self.assertEqual(result.metadata, metadata)

    def test_call_channel_overrides_configured_channel(self):
        """A channel passed to process overrides the default channel."""
        pipeline = EMGPreprocessingPipeline(
            apply_notch=False,
            apply_bandpass=False,
            channel="EMG1",
        )

        result = pipeline.process(self.signal, channel="EMG2")

        self.assertEqual(result.channel, "EMG2")

    def test_detrending_stage_is_recorded(self):
        """The selected detrending stage is recorded."""
        pipeline = EMGPreprocessingPipeline(
            detrend_method="constant",
            apply_notch=False,
            apply_bandpass=False,
        )

        result = pipeline.process(self.signal)

        self.assertIn("detrend_constant", result.stages)

    def test_filter_stages_are_recorded(self):
        """Enabled filters are recorded in the processing stages."""
        pipeline = EMGPreprocessingPipeline()
        result = pipeline.process(self.signal)

        self.assertTrue(any(
            stage.startswith("notch_") for stage in result.stages
        ))
        self.assertTrue(any(
            stage.startswith("bandpass_") for stage in result.stages
        ))

    def test_rms_envelope(self):
        """RMS envelope returns a nonnegative signal."""
        pipeline = EMGPreprocessingPipeline(
            apply_notch=False,
            apply_bandpass=False,
            calculate_envelope=True,
            envelope_config=EnvelopeConfig(
                method="rms",
                window_ms=50.0,
            ),
        )

        result = pipeline.process(self.signal)

        self.assertEqual(result.signal.shape, self.signal.shape)
        self.assertTrue(np.all(result.signal >= 0))
        self.assertTrue(any(
            stage.startswith("rms_envelope_")
            for stage in result.stages
        ))

    def test_moving_average_envelope(self):
        """Moving-average envelope stage is recorded."""
        pipeline = EMGPreprocessingPipeline(
            apply_notch=False,
            apply_bandpass=False,
            calculate_envelope=True,
            envelope_config=EnvelopeConfig(
                method="moving_average",
                window_ms=50.0,
                rectify=True,
            ),
        )

        result = pipeline.process(self.signal)

        self.assertEqual(result.signal.shape, self.signal.shape)
        self.assertTrue(np.all(result.signal >= 0))
        self.assertTrue(any(
            stage.startswith("moving_average_envelope_")
            for stage in result.stages
        ))

    def test_empty_signal_is_rejected(self):
        """Empty input raises ValueError."""
        pipeline = EMGPreprocessingPipeline()

        with self.assertRaises(ValueError):
            pipeline.process(np.array([]))

    def test_multidimensional_signal_is_rejected(self):
        """A two-dimensional signal raises ValueError."""
        pipeline = EMGPreprocessingPipeline()

        with self.assertRaises(ValueError):
            pipeline.process(np.zeros((10, 2)))

    def test_nonfinite_signal_is_rejected(self):
        """NaN and infinity are rejected."""
        pipeline = EMGPreprocessingPipeline()

        for invalid_value in (np.nan, np.inf, -np.inf):
            signal = self.signal.copy()
            signal[10] = invalid_value

            with self.subTest(value=invalid_value):
                with self.assertRaises(ValueError):
                    pipeline.process(signal)

    def test_invalid_detrend_method_is_rejected(self):
        """Unsupported detrending methods are rejected."""
        with self.assertRaises(ValueError):
            EMGPreprocessingPipeline(detrend_method="quadratic")

    def test_non_boolean_options_are_rejected(self):
        """Boolean configuration options require actual booleans."""
        with self.assertRaises(ValueError):
            EMGPreprocessingPipeline(apply_notch=1)

        with self.assertRaises(ValueError):
            EMGPreprocessingPipeline(apply_bandpass="yes")

        with self.assertRaises(ValueError):
            EMGPreprocessingPipeline(calculate_envelope=None)

    def test_quality_report_returns_metrics(self):
        """Quality report returns a metrics dictionary."""
        pipeline = EMGPreprocessingPipeline()

        report = pipeline.quality_report(self.signal)

        self.assertIsInstance(report, dict)
        self.assertGreater(len(report), 0)

    def test_artifact_mask_is_boolean(self):
        """Artifact detection returns a Boolean mask."""
        signal = np.zeros(1000)
        signal[500] = 100.0

        pipeline = EMGPreprocessingPipeline(
            apply_notch=False,
            apply_bandpass=False,
        )

        mask = pipeline.artifact_mask(
            signal,
            absolute_threshold=10.0,
        )

        self.assertEqual(mask.dtype, np.bool_)
        self.assertEqual(mask.shape, signal.shape)
        self.assertTrue(mask[500])


if __name__ == "__main__":
    unittest.main()
