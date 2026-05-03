"""Shared conventions for per-experiment / per-seed run artifacts.

Path layout
-----------
- Baseline (no --exp): ``trained_models/<version>/`` with ``ppo_btc_eth.zip``
  and ``best_model.zip``. Backwards-compatible with the original layout.
- Experiment + seed: ``trained_models/<version>/exp_<id>/seed_<N>/`` with
  the same artifact names plus ``logs/`` and a per-run ``results.json``.

Walk-forward adds a ``window_<W>/`` segment between exp and seed (see 0.3).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence


def run_dir(
    version: str,
    exp: str | None = None,
    seed: int | None = None,
    window: int | None = None,
) -> Path:
    """Resolve the directory holding artifacts for a (version, exp, seed) run.

    With no ``exp``, returns the baseline directory ``trained_models/<version>/``.
    """
    base = Path("trained_models") / version
    if exp is None:
        return base
    base = base / f"exp_{exp}"
    if window is not None:
        base = base / f"window_{window}"
    if seed is not None:
        base = base / f"seed_{seed}"
    return base


def list_seed_dirs(version: str, exp: str, window: int | None = None) -> list[Path]:
    """Find every ``seed_N`` directory under an experiment, sorted by N."""
    parent = run_dir(version, exp=exp, window=window)
    if not parent.exists():
        return []
    seeds: list[tuple[int, Path]] = []
    for child in parent.iterdir():
        if child.is_dir() and child.name.startswith("seed_"):
            try:
                seeds.append((int(child.name.split("_", 1)[1]), child))
            except ValueError:
                continue
    return [p for _, p in sorted(seeds)]


def list_window_dirs(version: str, exp: str) -> list[Path]:
    """Find every ``window_N`` directory under an experiment, sorted by N."""
    parent = run_dir(version, exp=exp)
    if not parent.exists():
        return []
    windows: list[tuple[int, Path]] = []
    for child in parent.iterdir():
        if child.is_dir() and child.name.startswith("window_"):
            try:
                windows.append((int(child.name.split("_", 1)[1]), child))
            except ValueError:
                continue
    return [p for _, p in sorted(windows)]


def list_experiments() -> dict[str, list[str]]:
    """Return ``{version: [exp_id, ...]}`` for every experiment on disk."""
    root = Path("trained_models")
    if not root.exists():
        return {}
    out: dict[str, list[str]] = {}
    for ver_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        exps: list[str] = []
        for child in sorted(ver_dir.iterdir()):
            if child.is_dir() and child.name.startswith("exp_"):
                exps.append(child.name[len("exp_"):])
        if exps:
            out[ver_dir.name] = exps
    return out


def save_results(path: Path | str, results: dict) -> None:
    """Atomic-ish JSON dump. ``results`` may include numpy arrays via ``values``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {}
    for k, v in results.items():
        if hasattr(v, "tolist"):
            payload[k] = v.tolist()
        else:
            payload[k] = v
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(path)


def load_results(path: Path | str) -> dict:
    return json.loads(Path(path).read_text())


def aggregate_seeds(per_seed: Sequence[dict], scalar_keys: Iterable[str]) -> dict:
    """Aggregate scalar metrics across seeds into ``{key: (mean, std, n)}``."""
    import numpy as np

    out: dict[str, tuple[float, float, int]] = {}
    for k in scalar_keys:
        xs = [r[k] for r in per_seed if k in r]
        if not xs:
            continue
        arr = np.asarray(xs, dtype=np.float64)
        out[k] = (float(arr.mean()), float(arr.std(ddof=0)), len(arr))
    return out
