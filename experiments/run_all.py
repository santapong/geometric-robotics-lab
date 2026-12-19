"""Run all four Geometric Robotics Lab experiments and save results/summary.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import (
    exp01_topology_rotations,
    exp02_lie_poe_ik,
    exp03_manifolds_dynamics,
    exp04_tensors_equivariance_rfm,
)


def main() -> None:
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    summaries = [
        exp01_topology_rotations.run(results_dir),
        exp02_lie_poe_ik.run(results_dir),
        exp03_manifolds_dynamics.run(results_dir),
        exp04_tensors_equivariance_rfm.run(results_dir),
    ]
    out = results_dir / "summary.json"
    out.write_text(json.dumps(summaries, indent=2))
    print(f"Wrote {out}")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
