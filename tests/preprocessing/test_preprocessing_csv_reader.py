
"""Functionality tests for the I24 EMG CSV reader."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from i24_emg.preprocessing.csv_reader import (
    read_emg_csv,
    extract_channel,
    extract_channels,
)


class TestCSVReader(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.csv_path = Path(self.temp_dir.name) / "test_emg.csv"

        self.data = pd.DataFrame({
            "timestamp": [0.00000, 0.00025, 0.00050, 0.00075],
            "channel_2": [0.1, -0.2, 0.3, -0.4],
            "channel_3": [0.5, -0.6, 0.7, -0.8],
        })
        self.data.to_csv(self.csv_path, index=False)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_csv_file_is_read(self):
        """The reader returns the data from a valid CSV."""
        result = read_emg_csv(self.csv_path)

        self.assertIsNotNone(result)
        self.assertEqual(len(result), 4)

    def test_csv_columns_are_preserved(self):
        """The reader preserves column names."""
        result = read_emg_csv(self.csv_path)

        self.assertIn("channel_2", result.columns)
        self.assertIn("channel_3", result.columns)

    def test_extract_single_channel(self):
        """A single channel can be extracted correctly."""
        data = read_emg_csv(self.csv_path)
        result = extract_channel(data, "channel_2")

        np.testing.assert_allclose(
            np.asarray(result),
            [0.1, -0.2, 0.3, -0.4],
        )

    def test_extract_multiple_channels(self):
        """Multiple channels can be extracted correctly."""
        data = read_emg_csv(self.csv_path)
        result = extract_channels(data, ["channel_2", "channel_3"])

        self.assertEqual(len(result), 2)
        np.testing.assert_allclose(
            np.asarray(result["channel_2"]),
            [0.1, -0.2, 0.3, -0.4],
        )
        np.testing.assert_allclose(
            np.asarray(result["channel_3"]),
            [0.5, -0.6, 0.7, -0.8],
        )

    def test_missing_file_raises_error(self):
        """A nonexistent CSV must not be silently accepted."""
        missing_path = Path(self.temp_dir.name) / "missing.csv"

        with self.assertRaises((FileNotFoundError, OSError)):
            read_emg_csv(missing_path)

    def test_missing_channel_raises_error(self):
        """Requesting an unknown channel must raise an error."""
        data = read_emg_csv(self.csv_path)

        with self.assertRaises((KeyError, ValueError)):
            extract_channel(data, "channel_99")


if __name__ == "__main__":
    unittest.main()
