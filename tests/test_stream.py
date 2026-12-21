"""Streaming continuity, information boundaries and preprocessing contracts."""

import copy

import numpy as np
import pandas as pd
import pytest
import torch
from torch.nn.functional import pad

from continuousintelligence import load_model
from continuousintelligence.ci_proto._forecast import Forecaster
from continuousintelligence.ci_proto._mamba import Mamba3, Mamba3Reference
from continuousintelligence.ci_proto._model import Model


@pytest.fixture
def forecaster(release_files):
    result = load_model(release_files[0], tta_config=release_files[1], device="cpu")
    # Multiple blocks catch state/variate ordering bugs hidden by a single layer.
    cfg = copy.deepcopy(vars(result._model.config))
    cfg["num_blocks"] = 2
    cfg["stack_config"]["recipe"] *= 2
    torch.manual_seed(19)
    return Forecaster(Model(cfg).eval(), result._tta)


@pytest.mark.parametrize("rank", [None, 1, 2, 4])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_mamba_continuation_matches_full_and_keeps_input_state(rank, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA hardware is unavailable")
    torch.manual_seed(31)
    cell = (
        Mamba3Reference(8, d_state=8, headdim=8, is_mimo=rank is not None, mimo_rank=rank or 1)
        .to(device)
        .eval()
    )
    values = torch.randn(3, 21, 8, device=device)
    with torch.no_grad():
        full = cell(values)
        first, state = cell.forward_state(values[:, :7])
        saved = [t.clone() for t in state.tensors]
        second, _ = cell.forward_state(values[:, 7:], state)
    torch.testing.assert_close(torch.cat([first, second], dim=1), full, atol=2e-6, rtol=2e-5)
    for actual, expected in zip(state.tensors, saved, strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def oracle(stream, warmup, updates, horizon, past=None, past_updates=None):
    """Independent whole-sequence stack pass with frozen scaling and fixed alignment."""
    model = stream._model
    context = warmup if past is None else torch.cat([warmup, past])
    context = pad(context, ((-context.shape[-1]) % stream._patch, 0), value=torch.nan)
    appended = updates if past_updates is None else torch.cat([updates, past_updates])
    context = torch.cat([context, appended], dim=-1)
    future = stream._patch * ((horizon - 1) // stream._patch)
    context = pad(context, (0, future), value=torch.nan)
    values = stream._normalize(context).unfold(-1, stream._patch, stream._patch)
    present = (~values.isnan()).float()
    with torch.no_grad():
        x = model.input_patch_embedding(torch.cat([values.nan_to_num(), present], -1))
        for block in model.stack:
            x = block(
                x, stream._layout.packing, stream._layout.future, stream._layout.reverse_indices
            )
        count = (horizon + stream._patch - 1) // stream._patch
        x = model.output_patch_embedding(model.stack_out_norm(x[:, -count:]))
        prediction = (
            x.unflatten(-1, (len(model.quantiles), stream._patch)).transpose(1, 2).flatten(2)
        )
        prediction = prediction[: stream._targets, :, :horizon]
        if model.config.scaler_cfg.get("use_arcsinh"):
            prediction = torch.where(
                stream._binary[: stream._targets, None],
                prediction,
                prediction.clamp(-20, 20).sinh(),
            )
        return (
            prediction * stream._scale[: stream._targets, None].float()
            + stream._loc[: stream._targets, None].float()
        )


@pytest.mark.parametrize("chunks", [[24], [1] * 24, [2, 7, 3, 12], [4, 4, 4, 4, 8]])
@pytest.mark.parametrize("length", [7, 8, 260])
def test_updates_match_whole_pass_with_same_frozen_preprocessing(forecaster, chunks, length):
    torch.manual_seed(30)
    warmup, updates = torch.randn(3, length), torch.randn(3, 24)
    warmup[0, :3] = torch.nan
    warmup[1] = torch.nan
    updates[2, ::3] = torch.nan
    past, past_updates = torch.randn(2, length), torch.randn(2, 24)
    stream = forecaster.stream(warmup, past_covariates=past, calibrate=False)
    start = 0
    for width in chunks:
        stream.update(
            updates[:, start : start + width],
            past_covariates=past_updates[:, start : start + width],
        )
        start += width
        if stream.pending_steps:
            with pytest.raises(ValueError, match="complete patch"):
                stream.forecast(1)
    assert stream.pending_steps == 0
    for horizon in (1, 3, 4, 5, 13):
        expected = oracle(stream, warmup, updates, horizon, past, past_updates)
        torch.testing.assert_close(stream.forecast(horizon), expected, atol=4e-5, rtol=3e-5)


def test_batch_agreement_at_warmup_with_identical_policy(forecaster):
    history = torch.randn(3, 8)
    stream = forecaster.stream(history, calibrate=False)
    # Disable batch TTA and group the same cohort, context width is already power-of-two.
    tta = dict(
        forecaster._tta,
        postprocess=False,
        clip_nonnegative=False,
        integer_round=False,
        bfloat16=False,
        chunk_joint=3,
    )
    expected = Forecaster(forecaster._model, tta).forecast(history, 11)
    torch.testing.assert_close(stream.forecast(11), expected, atol=1e-5, rtol=2e-5)


def test_forecasts_are_repeatable_and_do_not_contaminate_updates(forecaster):
    history = torch.randn(2, 9)
    stream = forecaster.stream(history, calibrate=False)
    control = forecaster.stream(history.clone(), calibrate=False)
    saved = copy.deepcopy(stream._states)
    for width in (1, 9, 2, 4, 13):
        first = stream.forecast(width)
        torch.testing.assert_close(stream.forecast(width), first, atol=0, rtol=0)
    for a, b in zip(stream._states, saved, strict=True):
        for name in ("ssm", "key", "value", "phase"):
            torch.testing.assert_close(getattr(a, name), getattr(b, name), atol=0, rtol=0)
    for width in (1, 7, 3, 13):
        update = torch.randn(2, width)
        stream.update(update)
        control.update(update)
        if not stream.pending_steps:
            stream.forecast(30)
    torch.testing.assert_close(stream.forecast(9), control.forecast(9), atol=0, rtol=0)
    # An unrelated stream cannot mutate either instance.
    independent = forecaster.stream(history + 10)
    independent.update(torch.zeros(2, 100))
    torch.testing.assert_close(stream.forecast(9), control.forecast(9), atol=0, rtol=0)


def test_partial_buffer_is_owned_and_bounded(forecaster):
    stream = forecaster.stream(torch.randn(2, 7))
    size = stream.memory_bytes
    for _ in range(40):
        update = torch.randn(2, 7)
        stream.update(update)
        update.fill_(10000)  # caller mutation must not reach the pending buffer
        assert stream.pending_steps < stream._patch
        assert stream._pending.abs().max() < 100 if stream.pending_steps else True
        assert stream._pending.untyped_storage().nbytes() == stream._pending.numel() * 4
        assert stream.memory_bytes["recurrent"] == size["recurrent"]
        for state in stream._states:
            for tensor in state.tensors:
                assert tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()
    assert stream.memory_bytes == size
    assert stream._last_token.untyped_storage().nbytes() == stream._last_token.numel() * 4


@pytest.mark.parametrize("kind", ["binary", "constant", "missing"])
def test_frozen_scaling_missing_values_and_calibration(forecaster, kind):
    history = {
        "binary": torch.tensor([[0.0, 1.0] * 4]),
        "constant": torch.full((1, 8), 3.0),
        "missing": torch.full((1, 8), torch.nan),
    }[kind]
    stream = forecaster.stream(history)
    loc, scale, binary = stream._loc.clone(), stream._scale.clone(), stream._binary.clone()
    stream.update(torch.tensor([[2.0, torch.nan, -0.5, 8.0]]))
    for actual, expected in ((stream._loc, loc), (stream._scale, scale), (stream._binary, binary)):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    prediction = stream.forecast(9)
    assert torch.isfinite(prediction).all()
    assert (prediction[:, 1:] >= prediction[:, :-1]).all()
    assert not stream._nonnegative.item()
    assert not stream._integer.item()


def test_large_update_after_constant_warmup_keeps_state_finite(forecaster):
    stream = forecaster.stream(torch.full((1, 8), 3.0), calibrate=False)
    # The frozen scale is 1e-8. Dividing by it exceeds float32 range before asinh.
    update = torch.full((1, 4), 1e32)
    assert stream._normalize(update).isfinite().all()
    stream.update(update)
    assert all(t.isfinite().all() for state in stream._states for t in state.tensors)
    stream.update(torch.full((1, 4), 3.0))
    assert stream.forecast(9).isfinite().all()


def test_stream_without_covariates_uses_float32_with_float64_default(forecaster):
    history, update = torch.randn(1, 8), torch.randn(1, 4)
    expected = forecaster.stream(history).update(update).forecast(9)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        stream = forecaster.stream(history)
        stream.update(update[:, :1]).update(update[:, 1:])
        actual = stream.forecast(9)
    finally:
        torch.set_default_dtype(previous)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_raw_band_calibration_and_history_flags(forecaster):
    history = torch.arange(8).float()[None]
    raw = forecaster.stream(history, calibrate=False)
    calibrated = forecaster.stream(history)
    pred = raw.forecast(6)
    expected = pred.sort(1).values.clamp_min(0).round()
    torch.testing.assert_close(calibrated.forecast(6), expected)
    # Predicted negatives/fractions must not alter eligibility.
    calibrated.forecast(50)
    assert calibrated._nonnegative.item() and calibrated._integer.item()


@pytest.mark.parametrize("fmt", ["numpy", "pandas", "tensor", "csv"])
def test_formats_and_regular_dates(forecaster, fmt, tmp_path):
    dates = pd.date_range("2026-03-28 20:00", periods=9, freq="h", tz="Europe/London")
    frame = pd.DataFrame({"a": np.arange(9) * 0.3, "b": np.arange(9) * 0.7}, index=dates)
    if fmt == "numpy":
        initial = frame.to_numpy().T
    elif fmt == "tensor":
        initial = torch.from_numpy(frame.to_numpy().T.copy())
    elif fmt == "csv":
        initial = tmp_path / "warmup.csv"
        frame.rename_axis("timestamp").to_csv(initial)
    else:
        initial = frame
    kwargs = (
        {}
        if fmt in ("pandas", "csv")
        else {"timestamps": torch.tensor(dates.as_unit("ns").asi8.copy()), "freq": "h"}
    )
    stream = forecaster.stream(initial, **kwargs)
    following = pd.date_range(dates[-1], periods=4, freq="h")[1:]
    stream.update(pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [2.0, 3.0, 4.0]}, index=following))
    stream.update(torch.zeros(2, 1))  # Omitted dates are generated, completing the patch.
    pred = stream.forecast(5)
    if fmt in ("pandas", "csv"):
        assert isinstance(pred, pd.DataFrame)
        assert pred.index[0] == following[-1] + pd.Timedelta(hours=2)
        assert list(pred.columns.get_level_values(0).unique()) == ["a", "b"]
    else:
        assert isinstance(pred, np.ndarray if fmt == "numpy" else torch.Tensor)
        assert pred.shape == (2, 3, 5)
    # Supplied gaps fail before state changes.
    before = stream.forecast(2).copy() if isinstance(pred, np.ndarray) else stream.forecast(2)
    with pytest.raises(ValueError, match="regular stream grid"):
        stream.update(torch.zeros(2, 1), timestamps=torch.tensor([1], dtype=torch.int64))
    if isinstance(before, pd.DataFrame):
        pd.testing.assert_frame_equal(before, stream.forecast(2))
    else:
        np.testing.assert_array_equal(before, stream.forecast(2))


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"future_covariates": torch.ones(1, 9)}, "future-known"),
        ({"categorical_past": (0,)}, "categorical"),
        ({"static_features": {}}, "static_features"),
        ({"series_ids": ["a"]}, "series_ids"),
        ({"freq": "h"}, "requires timestamps"),
        ({"timestamps": torch.zeros(1, 8, dtype=torch.int64)}, "shared int64"),
        ({"past_covariates": torch.ones(2, 1, 8)}, "nonempty"),
    ],
)
def test_unsupported_inputs_rejected(forecaster, kwargs, match):
    with pytest.raises(ValueError, match=match):
        forecaster.stream(torch.ones(1, 8), **kwargs)


def test_update_schema_errors_do_not_mutate_stream(forecaster):
    stream = forecaster.stream(torch.randn(2, 8), past_covariates=torch.ones(1, 8))
    before = stream.forecast(5)
    for observations, kwargs in [
        (torch.ones(1, 4), {}),
        (torch.ones(2, 4), {}),
        (torch.ones(2, 4), {"past_covariates": torch.ones(1, 3)}),
        (torch.full((2, 4), torch.inf), {"past_covariates": torch.ones(1, 4)}),
        (torch.empty(2, 0), {}),
    ]:
        with pytest.raises(ValueError):
            stream.update(observations, **kwargs)
        torch.testing.assert_close(stream.forecast(5), before, atol=0, rtol=0)
    for horizon in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="positive integer"):
            stream.forecast(horizon)


@pytest.mark.parametrize("pending", [0, 1])
def test_failed_update_can_be_retried(forecaster, monkeypatch, pending):
    """A failure after the first 64 patches must leave the entire update uncommitted."""
    dates = pd.date_range("2026-01-01", periods=8 + 65 * 4, freq="h")
    history = pd.Series(np.arange(8), index=dates[:8])
    updates = pd.Series(np.linspace(1, -2, 65 * 4), index=dates[8:])
    stream = forecaster.stream(history)
    control = forecaster.stream(history)
    if pending:
        stream.update(updates.iloc[:pending])
        control.update(updates.iloc[:pending])
    remaining = updates.iloc[pending:]
    original = stream._states
    process = forecaster._model.stream_tokens
    calls = 0

    def fail_second_chunk(*args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("second chunk failed")
        return process(*args)

    with monkeypatch.context() as patch:
        patch.setattr(forecaster._model, "stream_tokens", fail_second_chunk)
        with pytest.raises(RuntimeError, match="second chunk failed"):
            stream.update(remaining)

    assert stream._states is original
    assert stream.observations == len(history) + pending
    assert stream.pending_steps == pending
    assert stream._nonnegative.item() and stream._integer.item()
    if not pending:
        pd.testing.assert_frame_equal(stream.forecast(5), control.forecast(5), check_exact=True)
    stream.update(remaining)
    control.update(remaining)
    pd.testing.assert_frame_equal(stream.forecast(5), control.forecast(5), check_exact=True)


def test_stream_can_cross_inference_mode_boundaries(forecaster):
    history = torch.arange(8).float()[None]
    updates = torch.tensor([[1.0, torch.nan, -0.5, 2.0, 3.0, 4.0, 5.0, 6.0]])
    control = forecaster.stream(history)
    control.update(updates[:, :4]).update(updates[:, 4:5]).update(updates[:, 5:])
    with torch.inference_mode():
        stream = forecaster.stream(history)
    stream.update(updates[:, :4])
    with torch.inference_mode():
        stream.update(updates[:, 4:5])
    stream.update(updates[:, 5:])
    assert stream.observations == control.observations and stream.pending_steps == 0
    assert not stream._integer.item() and not stream._nonnegative.item()
    torch.testing.assert_close(stream.forecast(7), control.forecast(7), rtol=0, atol=0)


def test_past_covariate_dates_match_observations_and_generated_updates(forecaster):
    dates = pd.date_range("2026-03-28 20:00", periods=12, freq="h", tz="Europe/London")
    history = pd.Series(np.arange(12), index=dates)
    past = pd.Series(np.arange(12), index=dates.tz_convert("UTC"))
    shifted = past.shift(24, freq="h")
    with pytest.raises(ValueError, match="past_covariates.*dates"):
        forecaster.stream(history.iloc[:8], past_covariates=shifted.iloc[:8])
    stream = forecaster.stream(history.iloc[:8], past_covariates=past.iloc[:8])
    before = stream.forecast(3)
    with pytest.raises(ValueError, match="past_covariates.*dates"):
        stream.update(torch.ones(1, 4), past_covariates=shifted.iloc[8:])
    pd.testing.assert_frame_equal(stream.forecast(3), before, check_exact=True)
    stream.update(torch.ones(1, 4), past_covariates=past.iloc[8:])
    assert stream.forecast(3).index[0] == dates[-1] + pd.Timedelta(hours=1)


def test_dated_covariates_need_a_target_grid(forecaster, tmp_path):
    dates = pd.date_range("2026-01-01", periods=8, freq="h")
    path = tmp_path / "past.csv"
    pd.DataFrame({"timestamp": dates, "past": np.arange(8)}).to_csv(path, index=False)
    history = torch.ones(1, 8)
    with pytest.raises(ValueError, match="past_covariates.*dates"):
        forecaster.stream(history, past_covariates=path)
    stamps = torch.tensor(dates.as_unit("ns").asi8.copy())
    stream = forecaster.stream(history, timestamps=stamps, past_covariates=path)
    assert stream.observations == 8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware is unavailable")
@pytest.mark.parametrize("chunks", [[16], [1] * 16, [3, 7, 2, 4]])
@pytest.mark.parametrize("covariates", [False, True])
@pytest.mark.parametrize("kernel", [False, True])
def test_cpu_cuda_stream_agreement(forecaster, chunks, covariates, kernel):
    if kernel:
        _require_decode()
        config = copy.deepcopy(vars(forecaster._model.config))
        config.update(embedding_dim=128, input_ff_dim=128)
        time = config["stack_config"]["templates"]["mamba"]["time_mixer"]
        time.update(num_heads=4, mamba_state_dim=128)
        forecaster = Forecaster(Model(config).eval(), forecaster._tta)
    cuda = Forecaster(copy.deepcopy(forecaster._model).cuda(), forecaster._tta)
    torch.manual_seed(41)
    history, update = torch.randn(2, 13), torch.randn(2, 16)
    history[0, :3] = torch.nan
    history[1] = torch.nan
    update[0, ::3] = torch.nan
    past = torch.randn(1, 13) if covariates else None
    past_update = torch.randn(1, 16) if covariates else None
    cpu_stream = forecaster.stream(history, past_covariates=past, calibrate=False)
    cuda_stream = cuda.stream(
        history.cuda(), past_covariates=None if past is None else past.cuda(), calibrate=False
    )
    assert cuda_stream.backend == ("mamba3-step" if kernel else "torch")
    baseline_memory = cuda_stream.memory_bytes["recurrent"]
    start = 0
    for width in chunks:
        values = update[:, start : start + width]
        past_values = None if past_update is None else past_update[:, start : start + width]
        cpu_stream.update(values, past_covariates=past_values)
        cuda_stream.update(
            values.cuda(), past_covariates=None if past_values is None else past_values.cuda()
        )
        start += width
        if cuda_stream.pending_steps:
            continue
        actual = cuda_stream.forecast(13)
        torch.testing.assert_close(actual.cpu(), cpu_stream.forecast(13), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(cuda_stream.forecast(13), actual, atol=0, rtol=0)
        expected = oracle(
            cuda_stream,
            history.cuda(),
            update[:, :start].cuda(),
            13,
            None if past is None else past.cuda(),
            None if past_update is None else past_update[:, :start].cuda(),
        )
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
        assert cuda_stream.memory_bytes["recurrent"] == baseline_memory
    assert all(state.ssm.is_cuda for state in cuda_stream._states)
    independent = cuda.stream(torch.zeros(2, 8, device="cuda"), calibrate=False)
    independent.update(torch.ones(2, 5, device="cuda"))
    torch.testing.assert_close(cuda_stream.forecast(13), actual, atol=0, rtol=0)


def test_large_update_and_covariate_column_schema(forecaster):
    warmup = torch.randn(2, 9)
    update = torch.randn(2, 1028)
    stream = forecaster.stream(warmup, calibrate=False)
    stream.update(update)
    torch.testing.assert_close(
        stream.forecast(9), oracle(stream, warmup, update, 9), atol=1e-4, rtol=1e-4
    )
    past = pd.DataFrame({"a": [1.0] * 9, "b": [2.0] * 9})
    stream = forecaster.stream(warmup, past_covariates=past)
    before = stream.forecast(4)
    with pytest.raises(ValueError, match="past_covariate columns"):
        stream.update(torch.ones(2, 2), past_covariates=past[["b", "a"]].iloc[:2])
    torch.testing.assert_close(stream.forecast(4), before, atol=0, rtol=0)


def test_calibration_nontrivial_band_scale(forecaster):
    forecaster._tta.update(
        raw_band_scale=4.0, raw_band_exponent=0.7, clip_nonnegative=False, integer_round=False
    )
    history = torch.randn(2, 8)
    raw = forecaster.stream(history, calibrate=False).forecast(7)
    median = raw[:, 1:2]
    factor = 2 * torch.arange(1, 8).float() ** 0.2
    expected = (median + factor * (raw - median)).sort(1).values
    torch.testing.assert_close(forecaster.stream(history).forecast(7), expected)


def test_stream_float32_policy_ignores_ambient_autocast(forecaster):
    history, update = torch.randn(2, 9), torch.randn(2, 8)
    control = forecaster.stream(history, calibrate=False)
    control.update(update)
    expected = control.forecast(9)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        stream = forecaster.stream(history, calibrate=False)
        stream.update(update)
        actual = stream.forecast(9)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def _require_decode():
    if torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("CuTe decode is currently enabled on Hopper only")
    pytest.importorskip("cutlass", reason="install the cuda-streaming extra")
    pytest.importorskip("quack", reason="install the cuda-streaming extra")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware is unavailable")
@pytest.mark.parametrize("rank", [None, 1, 2, 4, 8])
@pytest.mark.parametrize("device_index", [0, 1])
@pytest.mark.parametrize("head_dim,state_dim", [(32, 32), (64, 128), (128, 64)])
def test_decode_backend_matches_reference_without_mutating_cache(
    rank, device_index, head_dim, state_dim, monkeypatch
):
    if device_index >= torch.cuda.device_count():
        pytest.skip("Two CUDA devices are required")
    _require_decode()
    from continuousintelligence._vendor.mamba3 import mamba3_step_fn as vendor
    from continuousintelligence.ci_proto._cuda import configure_streaming

    device = f"cuda:{device_index}"
    torch.manual_seed(51)
    cell = (
        Mamba3(
            2 * head_dim,
            d_state=state_dim,
            headdim=head_dim,
            is_mimo=rank is not None,
            mimo_rank=rank or 1,
        )
        .to(device)
        .eval()
    )
    if rank is not None:
        with torch.no_grad():
            for parameter in (cell.mimo_x, cell.mimo_z, cell.mimo_o):
                parameter.normal_(std=0.3)
    reference = copy.deepcopy(cell)
    values = torch.randn(2, 19, 2 * head_dim, device=device)
    current_device = torch.cuda.current_device()
    uses_kernel = state_dim in (64, 128) and head_dim in (64, 128)
    assert configure_streaming(cell) == ("mamba3-step" if uses_kernel else "torch")
    calls = []
    kernel = vendor.mamba3_step_fn

    def checked_kernel(*args, **kwargs):
        assert kwargs["state_out"].data_ptr() != args[0].data_ptr()
        calls.append(True)
        return kernel(*args, **kwargs)

    checked_kernel.compile_cache = kernel.compile_cache
    monkeypatch.setattr(vendor, "mamba3_step_fn", checked_kernel)
    with torch.no_grad():
        expected, expected_state = reference.forward_state(values)
        first, state = cell.forward_state(values[:, :7])
        snapshot = [tensor.clone() for tensor in state.tensors]
        second, final = cell.forward_state(values[:, 7:], state)
        assert bool(calls) == uses_kernel
        torch.testing.assert_close(torch.cat([first, second], 1), expected, atol=2e-4, rtol=2e-4)
        for actual, saved in zip(state.tensors, snapshot, strict=True):
            torch.testing.assert_close(actual, saved, atol=0, rtol=0)
        for actual, saved in zip(final.tensors, expected_state.tensors, strict=True):
            torch.testing.assert_close(actual, saved, atol=2e-4, rtol=2e-4)
        # Merely enabling decode must not change the existing batch path.
        calls.clear()
        torch.testing.assert_close(cell(values), expected, atol=0, rtol=0)
        assert not calls
    assert torch.cuda.current_device() == current_device
