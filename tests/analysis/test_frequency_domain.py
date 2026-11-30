import unittest

import numpy as np

from i24_emg.analysis.frequency_domain import (
    calculate_psd,
    calc_total_power,
    calc_mnf,
    calc_mdf,
    calc_peak_frequency,
    calc_frequency_variance,
    calc_frequency_std,
    calc_spectral_entropy,
    calc_spectral_edge_frequency,
    extract_frequency_domain_features,
)


class TestFrequencyDomainFeatures(unittest.TestCase):

    def setUp(self):
        self.frequencies = np.array([0.0, 10.0, 20.0, 30.0])
        self.psd = np.array([0.0, 1.0, 2.0, 1.0])

    def test_calculate_psd(self):
        signal = np.sin(
            2 * np.pi * 100 * np.arange(1024) / 1000
        )

        frequencies, psd = calculate_psd(
            signal,
            sampling_rate_hz=1000,
            nperseg=256,
        )

        self.assertEqual(frequencies.shape, psd.shape)
        self.assertGreater(len(frequencies), 1)
        self.assertTrue(np.all(np.isfinite(psd)))
        self.assertTrue(np.all(psd >= 0))

    def test_total_power(self):
        result = calc_total_power(self.frequencies, self.psd)
        self.assertAlmostEqual(result, 35.0)

    def test_mean_frequency(self):
        result = calc_mnf(self.frequencies, self.psd)
        self.assertAlmostEqual(result, 650.0 / 35.0)

    def test_median_frequency(self):
        result = calc_mdf(self.frequencies, self.psd)
        self.assertAlmostEqual(result, 18.333333333333336)

    def test_peak_frequency(self):
        result = calc_peak_frequency(self.frequencies, self.psd)
        self.assertAlmostEqual(result, 20.0)

    def test_frequency_variance(self):
        result = calc_frequency_variance(
            self.frequencies, self.psd
        )
        self.assertAlmostEqual(result, 50.0)

    def test_frequency_std(self):
        result = calc_frequency_std(
            self.frequencies, self.psd
        )
        self.assertAlmostEqual(result, np.sqrt(50.0))

    def test_spectral_entropy(self):
        result = calc_spectral_entropy(
            self.frequencies, self.psd
        )
        self.assertGreaterEqual(result, 0.0)
        self.assertLessEqual(result, 1.0)

    def test_spectral_edge_frequency(self):
        result = calc_spectral_edge_frequency(
            self.frequencies, self.psd, percentile=95
        )
        self.assertGreaterEqual(result, self.frequencies[0])
        self.assertLessEqual(result, self.frequencies[-1])

    def test_unified_feature_extraction(self):
        signal = np.sin(
            2 * np.pi * 100 * np.arange(1024) / 1000
        )

        features = extract_frequency_domain_features(
            signal,
            sampling_rate_hz=1000,
            nperseg=256,
        )

        self.assertEqual(len(features), 8)
        self.assertIn("mean_frequency", features)
        self.assertIn("median_frequency", features)
        self.assertIn("spectral_entropy", features)
        self.assertTrue(
            all(np.isfinite(value) for value in features.values())
        )

    def test_invalid_signal(self):
        invalid_signals = [
            [],
            [[1, 2], [3, 4]],
            [1.0, np.nan],
            [1.0, np.inf],
        ]

        for signal in invalid_signals:
            with self.subTest(signal=signal):
                with self.assertRaises(ValueError):
                    calculate_psd(signal)

    def test_invalid_sampling_rate(self):
        with self.assertRaises(ValueError):
            calculate_psd([1, 2, 3, 4], sampling_rate_hz=0)

    def test_invalid_nperseg(self):
        with self.assertRaises(ValueError):
            calculate_psd([1, 2, 3, 4], nperseg=1)

        with self.assertRaises(ValueError):
            calculate_psd([1, 2, 3, 4], nperseg=5)

    def test_invalid_spectrum(self):
        with self.assertRaises(ValueError):
            calc_mnf([0, 10, 20], [1, -1, 1])

        with self.assertRaises(ValueError):
            calc_mnf([0, 10, 5], [1, 2, 3])

        with self.assertRaises(ValueError):
            calc_mnf([0, 10, 20], [0, 0, 0])

    def test_invalid_percentile(self):
        with self.assertRaises(ValueError):
            calc_spectral_edge_frequency(
                self.frequencies, self.psd, percentile=100
            )

    def test_frequency_range(self):
        signal = np.sin(
            2 * np.pi * 100 * np.arange(1024) / 1000
        )

        frequencies, psd = calculate_psd(
            signal,
            sampling_rate_hz=1000,
            nperseg=256,
            frequency_range=(50, 200),
        )

        self.assertTrue(np.all(frequencies >= 50))
        self.assertTrue(np.all(frequencies <= 200))
        self.assertEqual(len(frequencies), len(psd))

    def test_invalid_frequency_range(self):
        with self.assertRaises(ValueError):
            calculate_psd(
                np.ones(128),
                sampling_rate_hz=1000,
                frequency_range=(300, 600),
            )


if __name__ == "__main__":
    unittest.main()