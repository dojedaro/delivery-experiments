"""Reproduce every result: ``python -m deliveryexp.run all``.

Runs all simulation tasks (in parallel processes; results do not depend on the worker count),
then writes JSON/CSV results, charts and the memo to ``results/``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

from . import report, tables
from .config import MarketConfig
from .decision import PLANS, decide
from .experiments import (
    DESIGNS,
    RunSpec,
    build_tasks,
    run_task,
    study_bias,
    study_cuped,
    study_peeking,
    study_sensitivity,
    study_window_diagnostic,
    study_windows,
)
from .simulator import build_city


def _json(obj: object, path: Path) -> None:
    def default(o):
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    path.write_text(json.dumps(obj, indent=2, default=default) + "\n", encoding="utf-8")


def _flat_comparison(summary: dict) -> list[dict]:
    """design_comparison.json flattened to one record per (treatment, design, metric)."""
    recs = []
    for tr, designs in summary["designs"].items():
        for d, metrics in designs.items():
            for m, v in metrics.items():
                recs.append({"treatment": tr, "design": d, "metric": m, **v})
    for d, metrics in summary["aa"].items():
        for m, v in metrics.items():
            recs.append({"treatment": "aa", "design": d, "metric": m, **v})
    return recs


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point: ``all`` simulates and analyzes, ``charts`` redraws from results."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "what",
        choices=["all", "charts"],
        help="all: simulate + analyze; charts: redraw charts, memo and headline from saved results",
    )
    ap.add_argument("--out", default="results")
    ap.add_argument("--reps", type=int, default=500, help="replications per design")
    ap.add_argument("--truth-reps", type=int, default=1000)
    ap.add_argument("--peeking-reps", type=int, default=2000)
    ap.add_argument("--sensitivity-reps", type=int, default=300)
    ap.add_argument("--ri-draws", type=int, default=1000, help="re-randomizations per replication")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.what == "all":
        import pandas as pd

        t0 = time.time()
        cfg = MarketConfig()
        spec = RunSpec(
            n_reps=args.reps,
            n_reps_truth=args.truth_reps,
            n_reps_peeking=args.peeking_reps,
            chunk=100,
            base_seed=args.seed,
            n_reps_sensitivity=args.sensitivity_reps,
            ri_draws=args.ri_draws,
        )
        tasks = build_tasks()
        print(f"{len(tasks)} tasks on {args.workers} workers")
        # one BLAS thread per worker process; without this, parallel workers oversubscribe the CPU
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[var] = "1"
        results = {}
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futures = {t: ex.submit(run_task, t, cfg, spec) for t in tasks}
            for t, f in futures.items():
                results[t] = f.result()
                print(
                    f"  done: {t.study} {t.treatment} {t.name or t.kind} {t.window or ''} {t.burn_in or ''}"
                )

        summary, reps = study_bias(results)
        _json(summary["truth"], out / "ground_truth.json")
        _json(summary, out / "design_comparison.json")
        pd.DataFrame(_flat_comparison(summary)).to_csv(
            out / "design_comparison.csv", index=False, float_format="%.6g"
        )
        reps.to_csv(out / "replications.csv", index=False, float_format="%.6g")
        study_sensitivity(results).to_csv(out / "sensitivity.csv", index=False, float_format="%.6g")
        study_windows(results, summary["truth"]["fee_cut"]).to_csv(
            out / "switchback_windows.csv", index=False, float_format="%.6g"
        )
        _json(
            study_window_diagnostic(results, summary["truth"]["fee_cut"]),
            out / "switchback_window_diagnostic.json",
        )
        _json(study_cuped(results, summary), out / "cuped.json")
        _json(study_peeking(results, cfg), out / "peeking.json")

        memo_rows = {}
        for t, rows in results.items():
            if t.study == "design" and t.treatment in PLANS:
                r0 = rows[0]
                entry = {k: v.to_dict() for k, v in r0.estimates.items()}
                entry["srm_p"] = r0.srm_p
                entry["decision"], entry["reasons"] = decide(r0.estimates, PLANS[t.treatment], r0.srm_p)
                memo_rows[(t.treatment, t.name)] = entry
        _json({f"{k[0]}/{k[1]}": v for k, v in memo_rows.items()}, out / "memo_replication0.json")

        city = build_city(cfg)
        elapsed = time.time() - t0
        info = {
            "command": " ".join(["python -m deliveryexp.run all", *sys.argv[2:]]),
            "base_seed": args.seed,
            "replications_per_design": args.reps,
            "replications_ground_truth": args.truth_reps,
            "replications_peeking": args.peeking_reps,
            "replications_sensitivity": args.sensitivity_reps,
            "randomization_inference_draws": args.ri_draws,
            "designs": {
                k: {"kind": v[0], "window_min": v[1], "burn_in_min": v[2]} for k, v in DESIGNS.items()
            },
            "n_tasks": len(tasks),
            "workers": args.workers,
            "runtime_seconds": round(elapsed, 1),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "libraries": {p: version(p) for p in ("numpy", "scipy", "pandas", "matplotlib")},
            "market_config": asdict(cfg),
            "city": {
                "zones": cfg.n_zones,
                "customers": cfg.customers_per_zone * cfg.n_zones,
                "peak_couriers_total": float(city.couriers.max(1).sum()),
                "zone_size_multiplier": city.zone_size.round(3).tolist(),
            },
        }
        _json(info, out / "run_info.json")
        print(f"simulation + analysis: {elapsed:.0f} s")

    report.chart_bias(out)
    report.chart_windows(out)
    report.chart_peeking(out)
    report.chart_cuped(out)
    report.chart_sensitivity(out)
    report.write_memo(out)
    tables.write_headline(out)
    print(f"results in {out}/")


if __name__ == "__main__":
    main()
