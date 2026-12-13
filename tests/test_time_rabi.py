import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from labcore.measurement import Sweep
from labcore.protocols import base

from protocols_demo.custom_protocols import TimeRabi


class TimeRabiSweepTests(unittest.TestCase):
    def setUp(self):
        with patch.object(base, "PLATFORMTYPE", base.PlatformTypes.DUMMY):
            self.op = TimeRabi(Mock())
        self.op.start_time = lambda: 0
        self.op.end_time = lambda: 1
        self.op.time_steps = lambda: 5
        self.op.qubit_gain = Mock(return_value=1)
        self.op.repetitions = Mock(return_value=1)

    def test_repetitions_reduce_noise_on_next_sweep(self):
        with patch("numpy.random.randn", return_value=1.0):
            single = list(self.op.sweep)
            self.op.repetitions.return_value = 4
            averaged = list(self.op.sweep)
        # The underlying cosine is real, so the imaginary channel isolates the noise.
        for first, second in zip(single, averaged, strict=True):
            self.assertAlmostEqual(first["signal"].imag, self.op._SIM_NOISE_AMP)
            self.assertAlmostEqual(second["signal"].imag, first["signal"].imag / 2)

    def test_sweep_uses_current_gain_and_time_grid(self):
        self.op._SIM_NOISE_AMP = 0
        times = np.linspace(0, 1, 5)
        with patch.object(base, "RUNNER_FUNCTION") as runner:
            for gain in (1, 2):
                self.op.qubit_gain.return_value = gain
                records = list(self.op.sweep)
                np.testing.assert_allclose([r["time"] for r in records], times)
                np.testing.assert_allclose(
                    [r["signal"] for r in records], np.cos(2 * np.pi * gain * times)
                )
            runner.assert_not_called()

    def test_measure_uses_configured_runner(self):
        path = Path("measurements/run")
        with patch.object(base, "DATADIR", path.parent), patch.object(
            base, "RUNNER_FUNCTION", return_value=path
        ) as runner:
            self.assertEqual(self.op.measure(), path)
        runner.assert_called_once()
        sweep, directory, name = runner.call_args.args
        self.assertIsInstance(sweep, Sweep)
        self.assertEqual((directory, name, self.op.data_loc), (path.parent, self.op.name, path))
