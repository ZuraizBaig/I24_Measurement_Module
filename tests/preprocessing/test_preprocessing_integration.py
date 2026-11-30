
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from i24_emg.preprocessing.csv_reader import (
    read_emg_csv,
    extract_channel,
)
from i24_emg.preprocessing.models import (
    FilterConfig,
    EnvelopeConfig,
    PreprocessingResult,
)
from i24_emg.preprocessing.pipeline import EMGPreprocessingPipeline


class TestPreprocessingIntegration(unittest.TestCase):

    def setUp(self):
        """Create a temporary CSV containing two synthetic EMG channels."""
        self.sampling_rate = 4000.0
        duration = 2.0
        sample_count = int(self.sampling_rate * duration)

        time = np.arange(sample_count) / self.sampling_rate

        # Synthetic EMG-like signals with different frequency components.
        self.emg1 = (
            0.5 * np.sin(2 * np.pi * 100 * time)
            + 0.2 * np.sin(2 * np.pi * 300 * time)
        )
        self.emg2 = (
            0.4 * np.sin(2 * np.pi * 80 * time)
            + 0.15 * np.sin(2 * np.pi * 200 * time)
        )

        self.temp_dir = tempfile.TemporaryDirectory()
        self.csv_path = Path(self.temp_dir.name) / "synthetic_emg.csv"

        pd.DataFrame({
            "EMG1": self.emg1,
            "EMG2": self.emg2,
        }).to_csv(self.csv_path, index=False)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_csv_read_and_channel_extraction(self):
        """CSV reader and channel extraction work together."""
        data = read_emg_csv(self.csv_path)

        self.assertIn("EMG1", data.columns)
        self.assertIn("EMG2", data.columns)

        emg1 = extract_channel(data, "EMG1")
        emg2 = extract_channel(data, "EMG2")

        np.testing.assert_allclose(emg1, self.emg1)
        np.testing.assert_allclose(emg2, self.emg2)

    def test_emg1_end_to_end_processing(self):
        """EMG1 passes from CSV through the preprocessing pipeline."""
        data = read_emg_csv(self.csv_path)
        signal = extract_channel(data, "EMG1")

        pipeline = EMGPreprocessingPipeline(
            filter_config=FilterConfig(
                sampling_rate_hz=self.sampling_rate,
                lowcut_hz=20.0,
                highcut_hz=450.0,
                notch_hz=50.0,
            ),
            envelope_config=EnvelopeConfig(
                method="rms",
                window_ms=50.0,
                rectify=True,
            ),
            channel="EMG1",
        )

        result = pipeline.process(signal)

        self.assertIsInstance(result, PreprocessingResult)
        self.assertEqual(result.sample_count, len(signal))
        self.assertEqual(result.sampling_rate_hz, self.sampling_rate)
        self.assertEqual(result.channel, "EMG1")
        self.assertTrue(np.all(np.isfinite(result.signal)))
        self.assertGreater(len(result.stages), 0)

    def test_emg2_end_to_end_processing(self):
        """EMG2 is extracted and processed independently."""
        data = read_emg_csv(self.csv_path)
        signal = extract_channel(data, "EMG2")

        pipeline = EMGPreprocessingPipeline(
            filter_config=FilterConfig(
                sampling_rate_hz=self.sampling_rate,
            ),
            envelope_config=EnvelopeConfig(method="rms"),
            channel="EMG2",
        )

        result = pipeline.process(signal)

        self.assertEqual(result.channel, "EMG2")
        self.assertEqual(result.sample_count, len(signal))
        self.assertTrue(np.all(np.isfinite(result.signal)))

    def test_envelope_output_shape(self):
        """Envelope processing preserves the signal length."""
        data = read_emg_csv(self.csv_path)
        signal = extract_channel(data, "EMG1")

        pipeline = EMGPreprocessingPipeline(
            filter_config=FilterConfig(
                sampling_rate_hz=self.sampling_rate,
            ),
            envelope_config=EnvelopeConfig(
                method="rms",
                window_ms=50.0,
            ),
            calculate_envelope=True,
        )

        result = pipeline.process(signal)

        self.assertEqual(result.signal.shape, signal.shape)
        self.assertTrue(np.all(np.isfinite(result.signal)))

    def test_missing_channel_fails_cleanly(self):
        """Requesting a nonexistent channel raises an error."""
        data = read_emg_csv(self.csv_path)

        with self.assertRaises((KeyError, ValueError)):
            extract_channel(data, "EMG3")

    def test_invalid_signal_fails_cleanly(self):
        """Non-finite input is rejected by the pipeline."""
        signal = np.array([0.1, 0.2, np.nan, 0.4])

        pipeline = EMGPreprocessingPipeline(
            filter_config=FilterConfig(
                sampling_rate_hz=self.sampling_rate,
            ),
        )

        with self.assertRaises(ValueError):
            pipeline.process(signal)


if __name__ == "__main__":
    unittest.main()
