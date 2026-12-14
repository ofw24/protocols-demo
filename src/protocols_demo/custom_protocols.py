'''
Example time Rabi protocol using a dummy instrument
'''

from dataclasses import dataclass, field
import numpy as np
import matplotlib.pyplot as plt

from labcore.protocols.base import (
    ProtocolOperation, CorrectionParameter, Correction,
    CheckResult, EvaluateResult, OperationStatus, serialize_fit_params
)
from labcore.data.datadict_storage import load_as_xr
from labcore.measurement import sweep_parameter, record_as
from labcore.analysis.fitfuncs.generic import Cosine
from labcore.analysis import DatasetAnalysis

from cqedtoolbox.protocols.parameters import Repetition, QubitGain
from .custom_demo_parameters import StartTime, EndTime, TimeSteps, PiLength
from cqedtoolbox.readout.qubit_readout import rotate_complex_qubit_data

# ---------------------------------------------------------------------------
# CorrectionParameter subclasses
# ---------------------------------------------------------------------------

@dataclass
class SNRThreshold(CorrectionParameter):
    name: str = field(default="time_rabi_snr_threshold", init=False)
    description: str = field(default="SNR threshold for time rabi quality check", init=False)

    def _qick_getter(self): return self.params.corrections.time_rabi.snr()
    def _qick_setter(self, v): self.params.corrections.time_rabi.snr(v)
    def _dummy_getter(self): return self.params.corrections.time_rabi.snr()
    def _dummy_setter(self, v): self.params.corrections.time_rabi.snr(v)
    def _opx_getter(self): return self.params.corrections.time_rabi.snr()
    def _opx_setter(self, v): self.params.corrections.time_rabi.snr(v)

@dataclass
class MaxFitParamError(CorrectionParameter):
    name: str = field(default="time_rabi_max_fit_param_error", init=False)
    description: str = field(default="Maximum allowed fractional fit parameter error (e.g. 1.0 = 100%)", init=False)

    def _qick_getter(self): return self.params.corrections.time_rabi.max_fit_param_error()
    def _qick_setter(self, v): self.params.corrections.time_rabi.max_fit_param_error(v)
    def _dummy_getter(self): return self.params.corrections.time_rabi.max_fit_param_error()
    def _dummy_setter(self, v): self.params.corrections.time_rabi.max_fit_param_error(v)
    def _opx_getter(self): return self.params.corrections.time_rabi.max_fit_param_error()
    def _opx_setter(self, v): self.params.corrections.time_rabi.max_fit_param_error(v)

@dataclass
class AveragingIncreaseFactor(CorrectionParameter):
    name: str = field(default="time_rabi_averaging_factor", init=False)
    description: str = field(default="Factor by which to increase repetitions", init=False)

    def _qick_getter(self): return self.params.corrections.time_rabi.averaging_factor()
    def _qick_setter(self, v): self.params.corrections.time_rabi.averaging_factor(v)
    def _dummy_getter(self): return self.params.corrections.time_rabi.averaging_factor()
    def _dummy_setter(self, v): self.params.corrections.time_rabi.averaging_factor(v)
    def _opx_getter(self): return self.params.corrections.time_rabi.averaging_factor()
    def _opx_setter(self, v): self.params.corrections.time_rabi.averaging_factor(v)

@dataclass
class MaxAveragingIncreases(CorrectionParameter):
    name: str = field(default="time_rabi_max_averaging_increases", init=False)
    description: str = field(default="Maximum number of averaging increases to try", init=False)

    def _qick_getter(self): return int(self.params.corrections.time_rabi.max_averaging_increases())
    def _qick_setter(self, v): self.params.corrections.time_rabi.max_averaging_increases(v)
    def _dummy_getter(self): return int(self.params.corrections.time_rabi.max_averaging_increases())
    def _dummy_setter(self, v): self.params.corrections.time_rabi.max_averaging_increases(v)
    def _opx_getter(self): return int(self.params.corrections.time_rabi.max_averaging_increases())
    def _opx_setter(self, v): self.params.corrections.time_rabi.max_averaging_increases(v)

@dataclass
class SamplingIncreaseFactor(CorrectionParameter):
    name: str = field(default="time_rabi_sampling_factor", init=False)
    description: str = field(default="Factor by which to increase time steps", init=False)

    def _qick_getter(self): return self.params.corrections.time_rabi.sampling_factor()
    def _qick_setter(self, v): self.params.corrections.time_rabi.sampling_factor(v)
    def _dummy_getter(self): return self.params.corrections.time_rabi.sampling_factor()
    def _dummy_setter(self, v): self.params.corrections.time_rabi.sampling_factor(v)
    def _opx_getter(self): return self.params.corrections.time_rabi.sampling_factor()
    def _opx_setter(self, v): self.params.corrections.time_rabi.sampling_factor(v)


@dataclass
class MaxSamplingIncreases(CorrectionParameter):
    name: str = field(default="time_rabi_max_sampling_increases", init=False)
    description: str = field(default="Maximum number of step count increases to try", init=False)

    def _qick_getter(self): return int(self.params.corrections.time_rabi.max_sampling_increases())
    def _qick_setter(self, v): self.params.corrections.time_rabi.max_sampling_increases(v)
    def _dummy_getter(self): return int(self.params.corrections.time_rabi.max_sampling_increases())
    def _dummy_setter(self, v): self.params.corrections.time_rabi.max_sampling_increases(v)
    def _opx_getter(self): return int(self.params.corrections.time_rabi.max_sampling_increases())
    def _opx_setter(self, v): self.params.corrections.time_rabi.max_sampling_increases(v)


# ---------------------------------------------------------------------------
# Correction subclasses
# ---------------------------------------------------------------------------

class IncreaseAveragingCorrection(Correction):
    name = "increase_averaging"
    description = "Increase number of repetitions"
    triggered_by = "quality_check"

    def __init__(self, reps_param, factor_param, max_increases_param):
        self.reps_param = reps_param
        self.factor_param = factor_param
        self.max_increases_param = max_increases_param
        self._original_reps: int | None = None
        self._count = 0
        self._last_change: str = ""

    def can_apply(self) -> bool:
        return self._count < int(self.max_increases_param())

    def apply(self) -> None:
        if self._original_reps is None:
            self._original_reps = int(self.reps_param())
        factor = self.factor_param()
        old = int(self.reps_param())
        new = int(self._original_reps * (factor ** (self._count + 1)))
        self.reps_param(new)
        self._count += 1
        self._last_change = f"reps: {old} → {new}"

    def report_output(self) -> str:
        return self._last_change

    def restore(self) -> None:
        if self._original_reps is not None:
            self.reps_param(self._original_reps)
        self._original_reps = None
        self._count = 0
        self._last_change = ""


class IncreaseStepsCorrection(Correction):
    name = "increase_steps"
    description = "Increase number of time steps"
    triggered_by = "quality_check"

    def __init__(self, steps_param, factor_param, max_increases_param):
        self.steps_param = steps_param
        self.factor_param = factor_param
        self.max_increases_param = max_increases_param
        self._original_steps: int | None = None
        self._count = 0
        self._last_change: str = ""

    def can_apply(self) -> bool:
        return self._count < int(self.max_increases_param())

    def apply(self) -> None:
        if self._original_steps is None:
            self._original_steps = int(self.steps_param())
        factor = self.factor_param()
        old = int(self.steps_param())
        new = int(self._original_steps * (factor ** (self._count + 1)))
        self.steps_param(new)
        self._count += 1
        self._last_change = f"steps: {old} → {new}"

    def report_output(self) -> str:
        return self._last_change


# ---------------------------------------------------------------------------
# Time Rabi protocol and subclasses
# ---------------------------------------------------------------------------


# create a class to simulate time rabi data: this is used in the `measure_dummy` method.
@dataclass
class SyntheticTimeRabiData:
    frequency: float
    noise_amp: float
    repetitions: int

    def generate(self, time):
        signal = np.cos(2 * np.pi * self.frequency * time)
        noise_amp = self.noise_amp / np.sqrt(self.repetitions)
        noise = noise_amp * (np.random.randn() + 1j * np.random.randn())
        return signal + noise


class TimeRabi(ProtocolOperation):
    """
    Time Rabi operation using dummy instrument as a demo
    """
    _SIM_AMP = 0.5
    _SIM_FREQ_PROPORTION = 1
    _SIM_NOISE_AMP = 1

    def __init__(self, params, name: str | None = None):
        super().__init__(name=name)
        self.params = params

        # register the independent variables of the measurement
        self._register_inputs(
            repetitions = Repetition(params),
            start_time = StartTime(params),
            end_time = EndTime(params),
            time_steps = TimeSteps(params),
            qubit_gain = QubitGain(params),
        )

        # register outputs, aka what the learned quantity of the measurement is
        self._register_outputs(
            pi_length = PiLength(params)
        )

        # register parameters that evaluate quality of data, and optionally
        # how they should be corrected
        self._register_correction_params(
            snr_threshold = SNRThreshold(params),
            averaging_increase_factor=AveragingIncreaseFactor(params),
            max_averaging_increases=MaxAveragingIncreases(params),
            sampling_increase_factor=SamplingIncreaseFactor(params),
            max_sampling_increases=MaxSamplingIncreases(params),
            max_fit_param_error=MaxFitParamError(params),
        )

        self._increase_averaging = IncreaseAveragingCorrection(
            self.repetitions,
            self.averaging_increase_factor,
            self.max_averaging_increases,
        )
        self._increase_steps = IncreaseStepsCorrection(
            self.time_steps,
            self.sampling_increase_factor,
            self.max_sampling_increases,
        )

        self._register_check(
            "quality_check",
            self._check_quality,
            [self._increase_averaging, self._increase_steps],
        )
        self._register_success_update(
            self.pi_length,
            self._new_pi_len,
        )

        self.independents = {"time": []}
        self.dependents = {"signal": []}

        self.fit_result = None
        self.residuals = None
        self.snr = None

    def _new_pi_len(self) -> float:
        """Pi len from the fitted Rabi frequency: 1/(2f)."""
        pi_len = 1 / (2 * self.fit_result.params["f"].value)
        return pi_len

    # ---------------------------------------------------------------------------
    # how we collect, load, and analyze data
    # ---------------------------------------------------------------------------

    def _build_sweep_opx(self):
        return super()._build_sweep_opx()

    def _build_sweep_qick(self):
        return super()._build_sweep_qick()

    def _build_sweep_dummy(self):
        """Build a synthetic time sweep using the current drive gain."""
        times = np.linspace(self.start_time(), self.end_time(), int(self.time_steps()))
        generator = SyntheticTimeRabiData(
            frequency = self._SIM_FREQ_PROPORTION * self.qubit_gain(),
            noise_amp=self._SIM_NOISE_AMP,
            repetitions=int(self.repetitions())
        )

        return sweep_parameter("time", times, record_as(generator.generate, "signal"))

    # load data
    def _load_data_qick(self):
        super()._load_data_qick()

    def _load_data_opx(self):
        super()._load_data_opx()

    def _load_data_dummy(self):
        data = load_as_xr(self.data_loc)
        rotated = rotate_complex_qubit_data(data)[0]
        self.independents["time"] = rotated["time"].values
        self.dependents["signal"] = rotated["signal"].values

    # analyze data
    def _fit_cosine(self, time, signal, fig_title="") -> tuple:
        fit = Cosine(time, signal)
        overrides = {}

        fit_result = fit.run(params=overrides)
        fit_curve = fit_result.eval()
        residuals = signal - fit_curve
        amp = fit_result.params["A"].value
        noise = np.std(residuals)
        snr = np.abs(amp / (4 * noise))

        fig, ax = plt.subplots()
        ax.set_title(fig_title)
        ax.set_xlabel(r"Time ($\mu$s)")
        ax.set_ylabel("Rotated Signal (A.U)")
        ax.plot(time, signal, label="Data")
        ax.plot(time, fit_curve, label="Fit")
        ax.legend()

        return fit_result, residuals, snr, fig

    def _analyze_opx(self):
        return super()._analyze_opx()

    def _analyze_qick(self):
        return super()._analyze_qick()

    def _analyze_dummy(self):
        with DatasetAnalysis(self.data_loc, self.name) as ds:
            self.fit_result, self.residuals, self.snr, fig = self._fit_cosine(
                self.independents["time"],
                self.dependents["signal"],
                "Time Rabi"
            )

            # Save all fit results
            ds.add(
                fit_result=self.fit_result,
                params=serialize_fit_params(self.fit_result.params),
                snr=float(self.snr)
            )

            ds.add_figure(self.name, fig=fig)
            image_path = ds._new_file_path(ds.savefolders[1], self.name, suffix="png")
            self.figure_paths.append(image_path)

    # ---------------------------------------------------------------------------
    # defines the quality checks for the data: what is "good enough"?
    # ---------------------------------------------------------------------------

    def _check_quality(self):
        threshold = self.snr_threshold()
        snr_passed = self.snr >= threshold

        max_error = self.max_fit_param_error()
        param = self.fit_result.params["f"]
        bad_param = None
        if param.stderr is None:
            bad_param = "f(no stderr)"
        elif param.value == 0 or abs(param.stderr / param.value) > max_error:
            pct = abs(param.stderr / param.value) * 100 if param.value != 0 else float("inf")
            bad_param = f"f({pct:.0f}%)"

        passed = snr_passed and bad_param is None
        parts = [f"SNR={self.snr:.3f} (threshold={threshold:.3f})"]
        if bad_param:
            parts.append(f"high-error param: {bad_param}")
        return CheckResult("quality_check", passed, "; ".join(parts))

    # ---------------------------------------------------------------------------
    # creates a record of the data and performs the defined corrections
    # ---------------------------------------------------------------------------
    def correct(self, result: EvaluateResult) -> EvaluateResult:
        figure = self.figure_paths[0] if self.figure_paths else None
        self.figure_paths.clear()

        self.report_output.append(
            f"## Time Rabi\n"
            f"SNR threshold: {self.snr_threshold():.3f}\n"
            f"Data Path: `{self.data_loc}`\n\n"
        )

        self.report_output.append("### Rotated Signal Fit\n")
        if figure:
            self.report_output.append(figure)
        self.report_output.append(
            f"SNR={self.snr:.3f}\n\n"
            f"**Fit Report:**\n```\n{str(self.fit_result.lmfit_result.fit_report())}\n```\n\n"
        )

        result = super().correct(result)   # adds check table + success update line
        if result.status in (OperationStatus.SUCCESS, OperationStatus.FAILURE):
            self._increase_averaging.restore()
        return result
    
