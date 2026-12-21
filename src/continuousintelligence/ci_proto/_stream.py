"""Bounded causal inference with frozen warm-up preprocessing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.nn.functional import pad

from ._formats import ForecastInput, ForecastOutput, _dates, _read_csv, as_tensor
from ._model import forecast_layout

if TYPE_CHECKING:
    from ._forecast import Forecaster
    from ._mamba import MambaState


def _input(value: ForecastInput) -> tuple[Tensor, pd.Index | None, pd.DatetimeIndex | None]:
    if isinstance(value, (str, Path)):
        value = _read_csv(value)
    if isinstance(value, pd.Series):
        value = value.to_frame()
    columns = value.columns.copy() if isinstance(value, pd.DataFrame) else None
    dates = value.index if isinstance(value, pd.DataFrame) else None
    return (
        as_tensor(value, "observations"),
        columns,
        (dates if isinstance(dates, pd.DatetimeIndex) else None),
    )


def _history_flags(history: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Summarise observed values for clipping and integer rounding."""
    finite = history.isfinite()
    return (
        finite.any(-1),
        ~(finite & (history < 0)).any(-1),
        ~(finite & (history != history.round())).any(-1),
    )


class ForecastStream:
    """A fixed cohort of targets, recurrent state and a buffer shorter than one patch.

    Construct with ``Forecaster.stream``. Normalisation is fitted once to the
    initial history. Numeric past covariates are shared across the cohort.
    Timestamps validate a shared regular grid; calendar features are omitted.
    Forecasts return the initial history's container type and target order.
    This object is mutable and must not be used concurrently from threads.
    """

    @torch.no_grad()
    def __init__(
        self,
        forecaster: Forecaster,
        initial_history: ForecastInput,
        *,
        past_covariates: ForecastInput | None = None,
        timestamps: Tensor | None = None,
        freq: str | None = None,
        calibrate: bool = True,
        future_covariates: ForecastInput | None = None,
        categorical_past: tuple[int, ...] = (),
        categorical_future: tuple[int, ...] = (),
        series_ids: Sequence[str] | None = None,
        static_features: Mapping[str, Sequence[object]] | None = None,
    ) -> None:
        if future_covariates is not None or categorical_future:
            raise ValueError("streaming does not support bidirectional future-known covariates")
        if categorical_past:
            raise ValueError("streaming does not support history-fitted categorical encoding")
        if static_features is not None or series_ids is not None:
            raise ValueError(
                "streaming uses fixed input row order; static_features/series_ids unsupported"
            )
        if type(calibrate) is not bool:
            raise ValueError("calibrate must be a bool")
        self._model = forecaster._model
        if self._model.training:
            raise ValueError("streaming requires an evaluation model")
        if next(self._model.parameters()).dtype != torch.float32:
            raise ValueError("streaming requires float32 model weights")
        self._tta = dict(forecaster._tta)
        self._calibrate = calibrate
        history, self._columns, dates = _input(initial_history)
        self._output_device = history.device
        self._numpy = isinstance(initial_history, np.ndarray)
        self._device = forecaster.device
        from ._cuda import configure_streaming

        self._backend = configure_streaming(self._model)
        self._patch = self._model.config.input_patch_size
        history = self._rows(history, "initial_history")
        self._targets = len(history)
        self._past_columns = None
        self._freq = freq
        grid = self._date_grid(dates, timestamps, history.shape[-1], initial=True)
        self._last_date = grid[-1] if grid is not None else None
        past = self._past(past_covariates, history.shape[-1], grid, expected=None)
        self._past_count = len(past)
        context = torch.cat([history, past])
        self._layout = forecast_layout(1, len(context), self._targets, 0, self._device)
        self._fit(context)
        self._seen, self._nonnegative, self._integer = _history_flags(history)
        self._states = None
        self._last_token = None
        self._pending = context.new_empty((len(context), 0))
        self._observations = history.shape[-1]
        # Left padding is chosen once: warm-up always ends at a committed boundary.
        context = pad(context, ((-context.shape[-1]) % self._patch, 0), value=torch.nan)
        self._last_token, self._states = self._consume(context)

    @property
    def backend(self) -> str:
        """Selected recurrence: ``mamba3-step`` (CuTe CUDA) or ``torch``."""
        return self._backend

    @property
    def observations(self) -> int:
        """Number of actual observed positions ingested, including missing values."""
        return self._observations

    @property
    def pending_steps(self) -> int:
        """Observed steps waiting for a complete committed patch."""
        return self._pending.shape[-1]

    @property
    def memory_bytes(self) -> dict[str, int]:
        """Owned tensor storage; excludes shared weights, caller inputs and workspaces."""
        recurrent = (
            0
            if self._states is None
            else sum(t.numel() * t.element_size() for state in self._states for t in state.tensors)
        )
        buffers = [
            self._pending,
            self._loc,
            self._scale,
            self._binary,
            self._seen,
            self._nonnegative,
            self._integer,
        ]
        if self._last_token is not None:
            buffers.append(self._last_token)
        return {
            "recurrent": recurrent,
            "buffers": sum(t.numel() * t.element_size() for t in buffers),
        }

    def _rows(self, value: Tensor, name: str) -> Tensor:
        from ._forecast import _rows

        return _rows(value, name, self._device)

    def _past(
        self,
        value: ForecastInput | None,
        length: int,
        grid: pd.DatetimeIndex | None,
        expected: int | None,
    ) -> Tensor:
        if value is None:
            if expected:
                raise ValueError("past_covariates are required on every update")
            return torch.empty(0, length, device=self._device, dtype=torch.float32)
        raw, columns, dates = _input(value)
        if dates is not None:
            if grid is None:
                raise ValueError("dated past_covariates require observation dates or timestamps")
            if not np.array_equal(dates.as_unit("ns").asi8, grid.as_unit("ns").asi8):
                raise ValueError("past_covariates dates must match the observation dates")
        if expected is None:
            self._past_columns = columns
        elif (
            columns is not None
            and self._past_columns is not None
            and not columns.equals(self._past_columns)
        ):
            raise ValueError("past_covariate columns must match the initial row order")
        rows = self._rows(raw, "past_covariates")
        if rows.shape[-1] != length or (expected is not None and len(rows) != expected):
            raise ValueError(
                "past_covariates must match the observation length and fixed row count"
            )
        return rows

    def _date_grid(
        self,
        dates: pd.DatetimeIndex | None,
        timestamps: Tensor | None,
        length: int,
        *,
        initial: bool,
    ) -> pd.DatetimeIndex | None:
        if timestamps is not None:
            if (
                not isinstance(timestamps, Tensor)
                or timestamps.dtype != torch.int64
                or timestamps.ndim != 1
                or len(timestamps) != length
            ):
                raise ValueError(
                    "stream timestamps must be shared int64 [observed_time] epoch nanoseconds"
                )
            explicit = pd.to_datetime(timestamps.detach().cpu().numpy(), utc=True)
            if dates is not None and not np.array_equal(dates.as_unit("ns").asi8, explicit.asi8):
                raise ValueError("timestamps must match the observation dates")
            dates = explicit if dates is None else dates
        if initial:
            if dates is None:
                if self._freq is not None:
                    raise ValueError("freq requires timestamps or dated observations")
                return None
            grid, _, self._freq = _dates(dates, 0, self._freq)
            return grid
        if self._last_date is None:
            if dates is not None:
                raise ValueError("cannot add timestamps to an undated stream")
            return None
        expected = pd.date_range(self._last_date, periods=length + 1, freq=self._freq)[1:]
        if dates is not None and not np.array_equal(
            dates.as_unit("ns").asi8, expected.as_unit("ns").asi8
        ):
            raise ValueError(
                "update timestamps must continue the regular stream grid; reindex gaps with NaN"
            )
        return expected

    def _fit(self, context: Tensor) -> None:
        cfg = self._model.config.scaler_cfg
        wide = context.double()
        loc = torch.nan_to_num(wide.nanmean(-1, keepdim=True), nan=0.0)
        scale = torch.nan_to_num(((wide - loc) ** 2).nanmean(-1, keepdim=True).sqrt(), nan=1.0)
        scale = scale.clamp_min(cfg.get("eps", 1e-8))
        binary = torch.zeros_like(loc, dtype=torch.bool)
        if cfg.get("binaryaware", False):
            binary = ((context == 0) | (context == 1) | context.isnan()).all(-1, keepdim=True)
            loc, scale = torch.where(binary, 0.0, loc), torch.where(binary, 1.0, scale)
        self._loc, self._scale, self._binary = loc, scale, binary

    def _normalize(self, context: Tensor) -> Tensor:
        # A small warm-up scale can push finite updates beyond float32 range before asinh.
        values = (context.double() - self._loc) / self._scale
        if self._model.config.scaler_cfg.get("use_arcsinh", False):
            values = torch.where(self._binary, values, values.asinh())
        return values.float()

    def _consume(self, context: Tensor) -> tuple[Tensor, tuple[MambaState, ...]]:
        """Advance a local copy of the state references until all chunks succeed."""
        token, states = self._last_token, self._states
        # Process at most 64 patches at a time, including during warm-up.
        width = self._patch * 64
        for start in range(0, context.shape[-1], width):
            values = self._normalize(context[:, start : start + width])
            with torch.autocast(self._device.type, enabled=False):
                token, states = self._model.stream_tokens(
                    values.unfold(-1, self._patch, self._patch), states, self._layout
                )
        return token, states

    @torch.no_grad()
    def update(
        self,
        new_observations: ForecastInput,
        *,
        past_covariates: ForecastInput | None = None,
        timestamps: Tensor | None = None,
    ) -> ForecastStream:
        """Append observations; buffer incomplete patches and return this stream.

        Supply NaNs for missing steps. Dated updates must continue the regular
        grid. Omitted dates are generated using the stream frequency. Dated
        past covariates must match that grid. A failed update can be retried.
        Shape, channel roles and normalisation remain fixed for the stream.
        """
        history, columns, dates = _input(new_observations)
        history = self._rows(history, "new_observations")
        if len(history) != self._targets:
            raise ValueError("new_observations must retain the target row count")
        if columns is not None and self._columns is not None and not columns.equals(self._columns):
            raise ValueError("update columns must match the initial target order")
        grid = self._date_grid(dates, timestamps, history.shape[-1], initial=False)
        past = self._past(past_covariates, history.shape[-1], grid, self._past_count)
        context = torch.cat([self._pending, torch.cat([history, past])], dim=-1)
        complete = context.shape[-1] // self._patch * self._patch
        pending = context[:, complete:].clone()
        last_date = grid[-1] if grid is not None else None
        observations = self._observations + history.shape[-1]
        # Prior flags may have been created under torch.inference_mode().
        seen, nonnegative, integer = _history_flags(history)
        seen = self._seen | seen
        nonnegative = self._nonnegative & nonnegative
        integer = self._integer & integer
        token, states = self._consume(context[:, :complete])

        # Commit only after all tensor operations succeed so retries never replay a prefix.
        self._last_token, self._states = token, states
        self._seen, self._nonnegative, self._integer = seen, nonnegative, integer
        self._pending = pending
        self._observations = observations
        self._last_date = last_date
        return self

    @torch.no_grad()
    def forecast(self, horizon: int = 320) -> ForecastOutput:
        """Predict without changing observed state; requires ``pending_steps == 0``."""
        with torch.autocast(self._device.type, enabled=False):
            return self._forecast(horizon)

    def _forecast(self, horizon: int) -> ForecastOutput:
        if type(horizon) is not int or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        if self.pending_steps:
            raise ValueError("forecast requires a complete patch; add more observations")
        states, token = self._states, self._last_token
        parts = []
        missing = self._pending.new_full((len(self._pending), 1, self._patch), torch.nan)
        for start in range(0, horizon, self._patch):
            parts.append(
                self._model.stream_project(token)[
                    : self._targets, :, : min(self._patch, horizon - start)
                ]
            )
            if start + self._patch < horizon:
                token, states = self._model.stream_tokens(missing, states, self._layout)
        prediction = torch.cat(parts, dim=-1)
        if self._model.config.scaler_cfg.get("use_arcsinh", False):
            prediction = torch.where(
                self._binary[: self._targets, None], prediction, prediction.clamp(-20, 20).sinh()
            )
        prediction = (
            prediction * self._scale[: self._targets, None].float()
            + self._loc[: self._targets, None].float()
        )
        if self._calibrate:
            from ._forecast import _calibrate

            if self._tta["postprocess"]:
                prediction = _calibrate(
                    prediction,
                    prediction.new_empty((self._targets, 0)),
                    torch.zeros_like(self._seen),
                    self._tta,
                    has_trend=False,
                )
            else:
                prediction = prediction.sort(dim=1).values
            if self._tta["clip_nonnegative"]:
                prediction = torch.where(
                    (self._seen & self._nonnegative)[:, None, None],
                    prediction.clamp_min(0),
                    prediction,
                )
            if self._tta["integer_round"]:
                prediction = torch.where(
                    (self._seen & self._integer)[:, None, None], prediction.round(), prediction
                )
        if not bool(prediction.isfinite().all()):
            raise ValueError("stream returned nonfinite forecast values")
        if self._columns is not None:
            index = (
                pd.RangeIndex(horizon, name="step")
                if self._last_date is None
                else pd.date_range(self._last_date, periods=horizon + 1, freq=self._freq)[1:]
            )
            levels = [round(q, 6) for q in self._model.quantiles.cpu().tolist()]
            columns = pd.MultiIndex.from_product(
                [self._columns, levels], names=["variable", "quantile"]
            )
            return pd.DataFrame(
                prediction.permute(2, 0, 1).cpu().numpy().reshape(horizon, -1),
                index=index,
                columns=columns,
            )
        if self._numpy:
            return prediction.cpu().numpy()
        return prediction.to(self._output_device)
