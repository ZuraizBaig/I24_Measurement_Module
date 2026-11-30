import tempfile
import unittest
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Headless testing; no plot windows.

import numpy as np
import pandas as pd

from i24_emg.emg_tools.emg_tools import I24EMGTools


class TestFrequencyVisualizations(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        self.temp_path = Path(self.temp_dir.name)
        self.csv_path = self.temp_path / "test_emg.csv"

        self.fs = 1000.0
        self.duration = 2.0
        self.time = np.arange(
            int(self.fs * self.duration)
        ) / self.fs

        # Known 100 Hz signal for deterministic plotting tests.
        self.emg1 = np.sin(2 * np.pi * 100 * self.time)
        self.emg2 = np.sin(2 * np.pi * 150 * self.time)

        pd.DataFrame({
            "package_nr": np.arange(len(self.time)),
            "Channel 2": self.emg1,
            "Channel 3": self.emg2,
        }).to_csv(self.csv_path, index=False)

        # These methods should not need an initialized acquisition.
        self.tools = I24EMGTools.__new__(I24EMGTools)

    def test_plot_psd_csv(self):
        output = self.temp_path / "psd.png"

        fig, ax = self.tools.plot_psd_csv(
            self.csv_path,
            channel="EMG1",
            sampling_rate_hz=self.fs,
            nperseg=256,
            save_path=output,
            show=False,
        )

        self.addCleanup(matplotlib.pyplot.close, fig)

        self.assertTrue(output.exists())
        self.assertGreater(output.stat().st_size, 0)
        self.assertEqual(len(ax.lines), 1)
        self.assertEqual(ax.get_xlabel(), "Frequency (Hz)")

    def test_plot_fft_csv(self):
        output = self.temp_path / "fft.png"

        fig, ax = self.tools.plot_fft_csv(
            self.csv_path,
            channel="EMG1",
            sampling_rate_hz=self.fs,
            save_path=output,
            show=False,
        )

        self.addCleanup(matplotlib.pyplot.close, fig)

        self.assertTrue(output.exists())
        self.assertGreater(output.stat().st_size, 0)
        self.assertEqual(len(ax.lines), 1)
        self.assertEqual(ax.get_xlabel(), "Frequency (Hz)")

        frequencies = ax.lines[0].get_xdata()
        amplitudes = ax.lines[0].get_ydata()
        peak_frequency = frequencies[np.argmax(amplitudes)]

        self.assertAlmostEqual(peak_frequency, 100.0, delta=1.0)

    def test_plot_spectrogram_csv(self):
        output = self.temp_path / "spectrogram.png"

        fig, axes = self.tools.plot_spectrogram_csv(
            self.csv_path,
            channel="EMG1",
            sampling_rate_hz=self.fs,
            nperseg=256,
            save_path=output,
            show=False,
        )

        self.addCleanup(matplotlib.pyplot.close, fig)

        self.assertTrue(output.exists())
        self.assertGreater(output.stat().st_size, 0)
        self.assertEqual(axes.shape, (1, 1))
        self.assertEqual(axes[0, 0].get_xlabel(), "Time (s)")

    def test_both_channels(self):
        fig, axes = self.tools.plot_spectrogram_csv(
            self.csv_path,
            channel="both",
            sampling_rate_hz=self.fs,
            nperseg=256,
            show=False,
        )

        self.addCleanup(matplotlib.pyplot.close, fig)

        self.assertEqual(axes.shape, (2, 1))

    def test_missing_csv(self):
        missing_path = self.temp_path / "missing.csv"

        with self.assertRaises(FileNotFoundError):
            self.tools.plot_psd_csv(
                missing_path,
                channel="EMG1",
                sampling_rate_hz=self.fs,
                show=False,
            )


if __name__ == "__main__":
    unittest.main()