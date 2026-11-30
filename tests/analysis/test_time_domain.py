import unittest

import numpy as np

from i24_emg.analysis.time_domain import (
    calc_iemg,
    calc_mav,
    calc_mmav1,
    calc_mmav2,
    calc_ssi,
    calc_var,
    calc_vorder,
    calc_rms,
    calc_wl,
    calc_wamp,
    calc_zc,
    calc_ssc,
    calc_log_detector,
    extract_time_domain_features,
)


class TestTimeDomainFeatures(unittest.TestCase):

    def setUp(self):
        self.signal = np.array([-2.0, -1.0, 1.0, 2.0])

    def test_iemg(self):
        self.assertAlmostEqual(calc_iemg(self.signal), 6.0)

    def test_mav(self):
        self.assertAlmostEqual(calc_mav(self.signal), 1.5)

    def test_ssi(self):
        self.assertAlmostEqual(calc_ssi(self.signal), 10.0)

    def test_rms(self):
        self.assertAlmostEqual(
            calc_rms(self.signal),
            np.sqrt(2.5),
        )

    def test_variance(self):
        self.assertAlmostEqual(calc_var(self.signal), 2.5)

    def test_vorder(self):
        self.assertAlmostEqual(
            calc_vorder(self.signal, order=1),
            calc_mav(self.signal),
        )
        self.assertAlmostEqual(
            calc_vorder(self.signal, order=2),
            calc_rms(self.signal),
        )

    def test_waveform_length(self):
        self.assertAlmostEqual(calc_wl(self.signal), 4.0)

    def test_willison_amplitude(self):
        self.assertEqual(calc_wamp(self.signal), 3)

    # Differences are [1.0, 2.0, 1.0].
    # None is strictly greater than 2.0.
        self.assertEqual(
            calc_wamp(self.signal, threshold=2.0),
            0,
        )

    # Only the difference of 2.0 exceeds threshold=1.0.
        self.assertEqual(
            calc_wamp(self.signal, threshold=1.0),
            1,
        )

    def test_zero_crossings(self):
        self.assertEqual(calc_zc(self.signal), 1)

    def test_slope_sign_changes(self):
        self.assertEqual(calc_ssc(self.signal), 0)
        self.assertEqual(calc_ssc([0.0, 2.0, 0.0]), 1)

    def test_log_detector(self):
        self.assertGreater(calc_log_detector(self.signal), 0.0)
        self.assertAlmostEqual(
            calc_log_detector([0.0, 0.0]),
            1e-12,
        )

    def test_modified_mav_features(self):
        self.assertTrue(np.isfinite(calc_mmav1(self.signal)))
        self.assertTrue(np.isfinite(calc_mmav2(self.signal)))

    def test_feature_extraction(self):
        features = extract_time_domain_features(self.signal)

        self.assertIn("rms", features)
        self.assertIn("mav", features)
        self.assertIn("waveform_length", features)
        self.assertEqual(len(features), 13)

    def test_invalid_inputs(self):
        invalid_inputs = [
            [],
            [[1.0, 2.0], [3.0, 4.0]],
            [1.0, np.nan],
            [1.0, np.inf],
        ]

        for signal in invalid_inputs:
            with self.subTest(signal=signal):
                with self.assertRaises(ValueError):
                    calc_rms(signal)

    def test_single_sample(self):
        self.assertEqual(calc_wl([2.0]), 0.0)
        self.assertEqual(calc_wamp([2.0]), 0)
        self.assertEqual(calc_zc([2.0]), 0)
        self.assertEqual(calc_ssc([2.0]), 0)

    def test_invalid_threshold(self):
        with self.assertRaises(ValueError):
            calc_wamp(self.signal, threshold=-1.0)

        with self.assertRaises(ValueError):
            calc_zc(self.signal, threshold=np.nan)


if __name__ == "__main__":
    unittest.main()