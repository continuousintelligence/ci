"""Run with: uv run python examples/streaming.py [--checkpoint /path/to/bundle]."""

import argparse

import numpy as np
import pandas as pd

import continuousintelligence as ci


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="ContinuousIntelligence/ci-proto")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()
    model = ci.load_model(args.checkpoint, device=args.device)
    dates = pd.date_range("2026-01-01", periods=160, freq="h")
    t = np.arange(len(dates))
    history = pd.DataFrame(
        {"load": 50 + 8 * np.sin(t / 12), "temperature": 12 + 4 * np.cos(t / 24)}, index=dates
    )
    history.iloc[135, 0] = np.nan
    stream = model.stream(history.iloc[:128])
    # Buffer partial updates; forecast() requires a complete patch (32 steps here).
    stream.update(history.iloc[128:135])
    stream.update(history.iloc[135:])
    prediction = stream.forecast(horizon=24)
    print(prediction.head())
    print("observations:", stream.observations, "pending:", stream.pending_steps)
    print("tensor memory in bytes:", stream.memory_bytes)


if __name__ == "__main__":
    main()
