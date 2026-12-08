"""Fit a small monkey reversal model: python -m monkey_reversal --help."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .baseline import fit_q, nll
from .data import load_bartolo, split_blocks, synthetic_blocks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path,
                        help="Directory with all four SPKcounts_<monkey>*.mat sessions")
    parser.add_argument("--monkey", choices=["V", "W"], default="V")
    parser.add_argument("--demo", action="store_true",
                        help="Use synthetic data for a software smoke run")
    parser.add_argument("--models", nargs="+", choices=["q", "gru1", "gru2"],
                        default=["q", "gru1", "gru2"])
    parser.add_argument("--output", type=Path, default=Path("results/monkey-v"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20000)
    parser.add_argument("--patience", type=int, default=200)
    parser.add_argument("--simulation-rollouts", type=int, default=200)
    args = parser.parse_args()
    if not args.demo and args.data_dir is None:
        parser.error("provide --data-dir for actual monkey data, or --demo")

    blocks = synthetic_blocks(seed=args.seed) if args.demo else load_bartolo(
        args.data_dir, monkey=args.monkey)
    label = "SYNTHETIC DEMO" if args.demo else f"Monkey {args.monkey}"
    split = split_blocks(blocks, seed=args.seed)
    train, validation, test = ([blocks[i] for i in split[name]]
                               for name in ("train", "validation", "test"))
    args.output.mkdir(parents=True, exist_ok=True)
    figures = args.output / "figures"
    figures.mkdir(exist_ok=True)
    manifest = {
        "source": "synthetic RL agent; not a reproduction" if args.demo else
                  "Bartolo et al. Mendeley Data DOI:10.17632/p7ft2bvphx.1",
        "label": label, "seed": args.seed, "retained_trials_zero_based": [10, 70],
        "split_protocol": "blocks shuffled within session; one 70/15/15 split",
    }
    # Store IDs only: do not accidentally serialize observed test choices.
    manifest["blocks"] = {name: [{"session": blocks[i].session,
                                   "block_index": blocks[i].block_index,
                                   "block_type": blocks[i].block_type,
                                   "best_initial": blocks[i].best_initial,
                                   "reversal_index": blocks[i].reversal_index}
                                  for i in indices] for name, indices in split.items()}
    (args.output / "split.json").write_text(json.dumps(manifest, indent=2) + "\n")
    results: dict[str, dict] = {}
    simulation_model = None
    simulation_name = ""

    if "q" in args.models:
        q, val_nll = fit_q(train, validation, seed=args.seed)
        q_correct = sum(np.count_nonzero(np.where(q.logits(block) >= 0, 0, 1)
                                         == block.action) for block in test)
        results["q"] = {"description": "two-value model-free Q-learning",
                        "parameters": asdict(q),
                        "train": {"nll": nll(q, train)},
                        "validation": {"nll": val_nll},
                        "test": {"nll": nll(q, test),
                                 "accuracy": q_correct / sum(len(b.action) for b in test)}}
        print(f"Q-learning test NLL/trial: {results['q']['test']['nll']:.4f}")
        simulation_model, simulation_name = q, "Q-learning"

    if "gru1" in args.models or "gru2" in args.models:
        try:
            import torch
            from .fit import fit_gru, score
            from .plot import plot_phase
        except ImportError as exc:
            raise SystemExit("Install project dependencies first: python -m pip install -e .") from exc

        for name, units, switching in (("gru1", 1, True), ("gru2", 2, False)):
            if name not in args.models:
                continue
            model, history = fit_gru(train, validation, units, switching,
                                     seed=args.seed, epochs=args.epochs,
                                     patience=args.patience)
            results[name] = {"description": f"{units}-unit " +
                             ("switching" if switching else "vanilla") + " GRU",
                             "parameter_count": sum(p.numel() for p in model.parameters()),
                             "train": score(model, train),
                             "validation": score(model, validation),
                             "test": score(model, test), "history": history}
            torch.save({"state_dict": model.state_dict(), "units": units,
                        "switching": switching, "seed": args.seed},
                       args.output / f"{name}.pt")
            if name == "gru1":
                plot_phase(model, test, figures / "one_unit_phase.png", label)
            if name == "gru2":
                simulation_model, simulation_name = model, "two-unit GRU"
            print(f"{name} test NLL/trial: {results[name]['test']['nll']:.4f}")

    from .summary_plot import plot_reversal, plot_scores
    plot_scores(results, figures / "heldout_nll.png", label)
    if simulation_model is not None:
        from .simulate import reversal_curve
        curve = reversal_curve(simulation_model, test,
                               rollouts=args.simulation_rollouts, seed=args.seed + 1)
        (args.output / "reversal_curve.json").write_text(json.dumps(curve, indent=2) + "\n")
        plot_reversal(curve, figures / "reversal_behavior.png", label, simulation_name)
    (args.output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"Results saved in {args.output}")


if __name__ == "__main__":
    main()
