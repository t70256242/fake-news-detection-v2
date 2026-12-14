"""Command line.

python -m fnd2 audit  --raw data/raw                 # leakage audit of the raw data
python -m fnd2 run    --raw data/raw --seeds 0 1 2   # all protocols, all seeds
python -m fnd2 report --out reports                  # tables + figures from saved runs
"""

from __future__ import annotations

import argparse
from pathlib import Path

from fnd2.data import PROTOCOLS, load_isot


def main() -> None:
    p = argparse.ArgumentParser(prog="fnd2")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("audit", help="measure duplicates and source-cue leakage")
    a.add_argument("--raw", type=Path, default=Path("data/raw"))
    a.add_argument("--out", type=Path, default=Path("reports"))

    r = sub.add_parser("run", help="train agents, evaluate adjudicators, run ablations")
    r.add_argument("--raw", type=Path, default=Path("data/raw"))
    r.add_argument("--out", type=Path, default=Path("reports"))
    r.add_argument("--protocols", nargs="+", default=list(PROTOCOLS), choices=list(PROTOCOLS))
    r.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    r.add_argument("--sample", type=int, help="stratified subsample size, for quick checks")
    r.add_argument("--n-estimators", type=int, default=100)

    rep = sub.add_parser("report", help="aggregate saved runs into tables and figures")
    rep.add_argument("--out", type=Path, default=Path("reports"))

    args = p.parse_args()

    if args.cmd == "audit":
        from fnd2.audit import run_audit

        run_audit(load_isot(args.raw), args.out)
    elif args.cmd == "run":
        from fnd2.experiment import run_experiment

        df = load_isot(args.raw)
        if args.sample:
            df = df.groupby("label", group_keys=False).sample(
                frac=args.sample / len(df), random_state=0
            )
        for name in args.protocols:
            protocol = PROTOCOLS[name]
            seeds = [protocol.fixed_seed] if protocol.fixed_seed is not None else args.seeds
            for seed in seeds:
                run_experiment(df, protocol, seed, args.out, n_estimators=args.n_estimators)
    elif args.cmd == "report":
        from fnd2.report import build_report

        build_report(args.out)


if __name__ == "__main__":
    main()
