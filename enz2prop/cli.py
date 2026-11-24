"""Explicit commands; no implicit model downloads or experiment launches."""

import argparse
import json


def main(argv=None):
    parser = argparse.ArgumentParser(prog="enz2prop")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("config", help="Resolve configuration without model calls")
    p.add_argument("path")
    p = commands.add_parser("train", help="Train one seed into a new directory")
    p.add_argument("--molecule-checkpoint", "--chemeleon", dest="molecule_checkpoint")
    for option in ("config", "dataset", "output"):
        p.add_argument("--" + option, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", default="cuda")
    p = commands.add_parser("evaluate", help="Evaluate one selected checkpoint")
    for option in ("checkpoint", "sha256", "dataset", "split", "output"):
        p.add_argument("--" + option, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--frozen-manifest", help="Required for TEST/OOD splits")
    p.add_argument("--metrics", nargs="+", default=["mae", "rmse", "r2", "spearman"])
    p = commands.add_parser("freeze", help="Freeze an explicit member selection; no forwards")
    p.add_argument("spec")
    p.add_argument("output")
    p = commands.add_parser("aggregate", help="Aggregate exactly selected saved vectors")
    p.add_argument("--manifest", required=True)
    p.add_argument("--endpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--metrics", nargs="+", default=["mae", "rmse", "r2", "spearman"])
    p.add_argument("predictions", nargs="+")
    p = commands.add_parser("export-legacy", help="Export an archived checkpoint on its owner host")
    p.add_argument("spec")
    p.add_argument("output")
    p = commands.add_parser("plan", help="Resolve finite ablation runs without executing")
    p.add_argument("spec")
    p.add_argument("output")
    p = commands.add_parser("run-plan", help="Execute a resolved plan serially; no retries")
    p.add_argument("plan")
    p.add_argument("--receipt", required=True)
    p = commands.add_parser("compare", help="Compare matched saved aggregate results")
    p.add_argument("reference")
    p.add_argument("candidate")
    args = parser.parse_args(argv)
    from .provenance import read_json, write_json

    if args.command == "config":
        from .config import load_config

        result = load_config(args.path).to_dict()
    elif args.command == "train":
        from .config import load_config
        from .train import fit

        result = str(
            fit(
                load_config(args.config),
                args.dataset,
                args.molecule_checkpoint,
                args.output,
                seed=args.seed,
                device=args.device,
            )
        )
    elif args.command == "evaluate":
        from .data import Dataset
        from .evaluate import evaluate_bundle

        result = evaluate_bundle(
            args.checkpoint,
            args.sha256,
            Dataset(args.dataset),
            args.split,
            args.output,
            device=args.device,
            names=args.metrics,
            frozen_manifest=args.frozen_manifest,
        )
    elif args.command == "freeze":
        from .ensemble import freeze

        result = freeze(args.spec, args.output)
    elif args.command == "aggregate":
        from .ensemble import aggregate

        result = aggregate(
            args.manifest, args.predictions, args.endpoint, args.output, names=args.metrics
        )
    elif args.command == "export-legacy":
        from .checkpoints import export_legacy

        export_legacy(args.spec, args.output)
        result = {"exported": args.output}
    elif args.command == "plan":
        from .experiments import resolve_plan

        result = resolve_plan(args.spec)
        write_json(args.output, result, exclusive=True)
    elif args.command == "run-plan":
        from .experiments import execute_plan

        execute_plan(read_json(args.plan), args.receipt)
        result = {"receipt": args.receipt}
    else:
        from .experiments import compare

        result = compare(args.reference, args.candidate)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
