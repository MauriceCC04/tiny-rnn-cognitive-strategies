"""Nested, whole-block cross-validation of monkey reversal choice prediction.

The outer test blocks are never used to fit a model, stop training, or select
hyperparameters. A completed outer fold is saved immediately for resuming.
Run ``python -m monkey_reversal.nested_cv --help`` for local commands.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from .baseline import fit_q_full, nll
from .data import TrialBlock, load_bartolo

MODEL_SETTINGS = {"gru1": (1, True), "gru2": (2, False)}
ALL_MODELS = ("q", "gru1", "gru2")


def block_id(block: TrialBlock) -> dict:
    return {"session": block.session, "block_index": block.block_index}


def fingerprint(blocks: list[TrialBlock]) -> str:
    """Prevent resuming old folds with different data or preprocessing."""
    h = hashlib.sha256()
    for block in blocks:
        metadata = (block.session, block.block_index, block.block_type,
                    block.best_initial, block.reversal_index, len(block.action))
        h.update(json.dumps(metadata).encode("utf-8"))
        h.update(block.action.astype("<i8").tobytes())
        h.update(block.reward.astype("<i8").tobytes())
    return h.hexdigest()


def assign_folds(blocks: list[TrialBlock], eligible: list[int],
                 n_folds: int, seed: int) -> list[list[int]]:
    """Partition complete blocks, balancing each of the four sessions."""
    if n_folds < 2 or not eligible or len(set(eligible)) != len(eligible):
        raise ValueError("Expected at least two folds and distinct source blocks")
    rng = np.random.default_rng(seed)
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    sessions = sorted({blocks[i].session for i in eligible})
    for shift, session in enumerate(sessions):
        group = np.array([i for i in eligible if blocks[i].session == session])
        if len(group) < n_folds:
            raise ValueError(f"Session {session} has too few blocks for {n_folds} folds")
        rng.shuffle(group)
        for j, index in enumerate(group):
            folds[(j + shift) % n_folds].append(int(index))
    for fold in folds:
        fold.sort()
    assert sorted(sum(folds, [])) == sorted(eligible)
    return folds


def make_plan(blocks: list[TrialBlock], settings: dict) -> dict:
    outer = assign_folds(blocks, list(range(len(blocks))),
                         settings["outer_folds"], settings["seed"])
    rounds = []
    for i, test in enumerate(outer):
        test_set = set(test)
        train = [j for j in range(len(blocks)) if j not in test_set]
        inner = assign_folds(blocks, train, settings["inner_folds"],
                             settings["seed"] + 1000 + i)
        rounds.append({"outer_fold": i, "train_indices": train, "test_indices": test,
                       "inner_validation_indices": inner,
                       "test_block_ids": [block_id(blocks[j]) for j in test]})
    return {"schema_version": 1, "settings": settings, "data_sha256": fingerprint(blocks),
            "n_blocks": len(blocks), "n_trials": sum(len(b.action) for b in blocks),
            "folds": rounds}


def validate_plan(plan: dict) -> None:
    """Check every trial history occurs in one and only one outer test fold."""
    n = plan["n_blocks"]
    every_test = []
    for round_ in plan["folds"]:
        train = round_["train_indices"]
        test = round_["test_indices"]
        inner = round_["inner_validation_indices"]
        if (not train or not test or set(train) & set(test)
                or sorted(train + test) != list(range(n))
                or any(not val or set(val) & set(test) for val in inner)
                or sorted(sum(inner, [])) != train):
            raise ValueError("Cross-validation plan mixes training and test blocks")
        every_test.extend(test)
    if sorted(every_test) != list(range(n)):
        raise ValueError("An outer test block is missing or evaluated twice")


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temporary, path)


def prepare_plan(destination: Path, plan: dict) -> str:
    path = destination / "plan.json"
    serialized = json.dumps(plan, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    if path.exists():
        saved = json.loads(path.read_text())
        if saved != plan:
            raise ValueError(f"{path} describes different data or settings; use a new --output directory")
    else:
        write_json(path, plan)
    return digest


def evaluate_q(train: list[TrialBlock], test: list[TrialBlock],
               seed: int, restarts: int) -> dict:
    fitted = fit_q_full(train, seed=seed, restarts=restarts)
    return {"parameters": asdict(fitted), "train_nll": nll(fitted, train),
            "test_nll_per_block": [nll(fitted, [block]) for block in test]}


def evaluate_gru(name: str, blocks: list[TrialBlock], round_: dict,
                 settings: dict, destination: Path) -> dict:
    """Select seed, regularization and training length using inner folds only."""
    try:
        import torch
        from .fit import fit_gru, fit_gru_fixed_epochs, score
    except ImportError as exc:
        raise RuntimeError("PyTorch is needed to train the GRUs; install project dependencies") from exc

    units, switching = MODEL_SETTINGS[name]
    outer_train = round_["train_indices"]
    all_candidates = []
    for strength in settings["l1"]:
        for seed_index in range(settings["seeds"]):
            model_seed = settings["seed"] + seed_index
            inner_results = []
            for inner_index, validation_indices in enumerate(round_["inner_validation_indices"]):
                validation_set = set(validation_indices)
                training_indices = [j for j in outer_train if j not in validation_set]
                print(f"  {name}: inner {inner_index + 1}/{settings['inner_folds']}, "
                      f"seed={model_seed}, L1={strength:g}", flush=True)
                model, history = fit_gru(
                    [blocks[j] for j in training_indices],
                    [blocks[j] for j in validation_indices],
                    units=units, switching=switching, seed=model_seed,
                    epochs=settings["epochs"], patience=settings["patience"],
                    lr=settings["lr"], l1_weight=strength)
                del model
                inner_results.append({"validation_nll": history["best_validation_nll"],
                                      "best_epoch": history["best_epoch"],
                                      "epochs_run": len(history["validation_nll"]),
                                      "best_at_epoch_cap": history["best_epoch"] >= settings["epochs"],
                                      "n_validation_trials": sum(len(blocks[j].action)
                                                                 for j in validation_indices)})
                print(f"    best epoch {history['best_epoch']}, "
                      f"validation NLL {history['best_validation_nll']:.4f}", flush=True)
            weights = [entry["n_validation_trials"] for entry in inner_results]
            all_candidates.append({"l1": strength, "seed": model_seed,
                                   "validation_nll": float(np.average(
                                       [x["validation_nll"] for x in inner_results],
                                       weights=weights)),
                                   "final_epochs": max(1, int(np.rint(np.average(
                                       [x["best_epoch"] for x in inner_results],
                                       weights=weights)))),
                                   "inner_folds": inner_results})
    selected = min(all_candidates, key=lambda c: c["validation_nll"])
    print(f"  {name}: refitting all outer training blocks for "
          f"{selected['final_epochs']} epochs", flush=True)
    outer_train_blocks = [blocks[j] for j in outer_train]
    fitted = fit_gru_fixed_epochs(
        outer_train_blocks, units=units, switching=switching,
        seed=selected["seed"], epochs=selected["final_epochs"],
        lr=settings["lr"], l1_weight=selected["l1"])
    checkpoint = destination / f"{name}.pt"
    temporary = destination / f"{name}.pt.tmp"
    torch.save({"state_dict": fitted.state_dict(), "units": units,
                "switching": switching, "seed": selected["seed"],
                "epochs": selected["final_epochs"], "l1": selected["l1"]}, temporary)
    os.replace(temporary, checkpoint)
    test = [blocks[j] for j in round_["test_indices"]]
    return {"selected": selected, "candidates": all_candidates,
            "train_nll": score(fitted, outer_train_blocks)["nll"],
            "test_nll_per_block": [score(fitted, [b])["nll"] for b in test],
            "checkpoint": checkpoint.name}


def run_round(blocks: list[TrialBlock], round_: dict, settings: dict,
              output: Path, plan_hash: str) -> dict:
    fold = round_["outer_fold"]
    directory = output / f"fold_{fold:02d}"
    directory.mkdir(parents=True, exist_ok=True)
    train = [blocks[i] for i in round_["train_indices"]]
    test = [blocks[i] for i in round_["test_indices"]]
    result = {"plan_sha256": plan_hash, "outer_fold": fold,
              "n_train_blocks": len(train), "n_test_blocks": len(test),
              "test_block_ids": round_["test_block_ids"], "models": {}}
    start = time.monotonic()
    for name in settings["models"]:
        if name == "q":
            result["models"][name] = evaluate_q(
                train, test, settings["seed"] + fold, settings["q_restarts"])
        else:
            result["models"][name] = evaluate_gru(
                name, blocks, round_, settings, directory)
            selected = result["models"][name]["selected"]
            if any(x["best_at_epoch_cap"] for x in selected["inner_folds"]):
                print(f"  {name}: an inner fit improved through the epoch limit; "
                      "consider a higher --epochs in a new run", flush=True)
        values = result["models"][name]["test_nll_per_block"]
        print(f"  {name}: outer test NLL/choice = {np.mean(values):.4f}", flush=True)
    result["elapsed_seconds"] = round(time.monotonic() - start, 2)
    write_json(directory / "fold.json", result)
    return result


def summarize(plan: dict, completed: list[dict], blocks: list[TrialBlock],
              bootstrap: int, seed: int) -> dict:
    """Each block is scored exactly once after all outer folds have completed."""
    if len(completed) != len(plan["folds"]):
        raise ValueError("Cannot summarize a partial outer CV run")
    models = plan["settings"]["models"]
    losses = np.empty((len(blocks), len(models)))
    seen = set()
    fold_means = {name: [] for name in models}
    for round_, result in zip(plan["folds"], completed):
        indices = round_["test_indices"]
        if result["test_block_ids"] != round_["test_block_ids"]:
            raise ValueError("A completed fold does not match its plan")
        seen.update(indices)
        for k, name in enumerate(models):
            values = np.asarray(result["models"][name]["test_nll_per_block"])
            if values.shape != (len(indices),) or not np.isfinite(values).all():
                raise ValueError("Missing or non-finite outer test scores")
            losses[indices, k] = values
            fold_means[name].append(float(np.average(
                values, weights=[len(blocks[j].action) for j in indices])))
    if len(seen) != len(blocks):
        raise ValueError("An outer test block was not evaluated")

    labels = np.asarray([block.session for block in blocks])
    rng = np.random.default_rng(seed)
    draws = np.concatenate([rng.choice(np.flatnonzero(labels == s),
                                       size=(bootstrap, np.count_nonzero(labels == s)),
                                       replace=True)
                            for s in sorted(set(labels))], axis=1)
    sampled = losses[draws]
    weights = np.asarray([len(block.action) for block in blocks])
    sampled_mean = (sampled * weights[draws, None]).sum(axis=1) / weights[draws].sum(axis=1)[:, None]
    complete_mean = np.average(losses, axis=0, weights=weights)

    def interval(values: np.ndarray, mean: float) -> dict:
        lo, hi = np.quantile(values, [0.025, 0.975])
        return {"mean": float(mean), "ci_low": float(lo), "ci_high": float(hi)}

    report = {"description": "Nested block CV; session-stratified paired block intervals conditional on these folds",
              "data_sha256": plan["data_sha256"], "settings": plan["settings"],
              "n_blocks": len(blocks), "n_outer_folds": len(completed),
              "models": {}, "paired_q_minus_gru": {}}
    for k, name in enumerate(models):
        report["models"][name] = {**interval(sampled_mean[:, k], complete_mean[k]),
                                   "outer_fold_nll": fold_means[name],
                                   "outer_fold_sem": float(np.std(fold_means[name], ddof=1)
                                                           / np.sqrt(len(completed)))}
    if "q" in models:
        q_index = models.index("q")
        for name in ("gru1", "gru2"):
            if name in models:
                j = models.index(name)
                report["paired_q_minus_gru"][name] = interval(
                    sampled_mean[:, q_index] - sampled_mean[:, j],
                    complete_mean[q_index] - complete_mean[j])
    return report


def plot_summary(summary: dict, destination: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(summary["models"])
    colors = {"q": "#858585", "gru1": "#8ab8d5", "gru2": "#23689d"}
    values = [summary["models"][name]["mean"] for name in names]
    errors = [summary["models"][name]["outer_fold_sem"] for name in names]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(len(names)), values, yerr=errors,
           color=[colors[name] for name in names],
           error_kw={"capsize": 4, "elinewidth": 1.3, "ecolor": "#222222"})
    ax.set(xticks=range(len(names)), xticklabels=[{"q": "Q-learning", "gru1": "1-unit GRU",
                                                  "gru2": "2-unit GRU"}[x] for x in names],
           ylabel="Held-out negative log-likelihood per choice",
           title=f"Monkey {summary['settings']['monkey']}: {summary['n_outer_folds']} outer folds")
    fig.text(0.5, 0.01, "Error bars: s.e.m. across outer folds; each block tested once",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--monkey", choices=("V", "W"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=2)
    parser.add_argument("--seeds", type=int, default=1,
                        help="Number of candidate GRU random initializations")
    parser.add_argument("--seed", type=int, default=2026,
                        help="Seed for fold allocation and GRU initializations")
    parser.add_argument("--l1", nargs="+", type=float, default=[1e-5],
                        help="Candidate recurrent L1 strengths; one value for a quick run")
    parser.add_argument("--models", nargs="+", choices=ALL_MODELS,
                        default=list(ALL_MODELS))
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--patience", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--q-restarts", type=int, default=4)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--limit-outer", type=int,
                        help="Run only the first N outer folds now; rerun without it to resume")
    parser.add_argument("--plan-only", action="store_true",
                        help="Write and validate plan.json without needing PyTorch")
    args = parser.parse_args()
    if (args.outer_folds < 2 or args.inner_folds < 2 or args.seeds < 1
            or args.epochs < 1 or args.patience < 1 or args.bootstrap < 1
            or args.lr <= 0 or args.q_restarts < 1 or not args.l1
            or any(v < 0 for v in args.l1) or len(set(args.l1)) != len(args.l1)
            or args.limit_outer is not None and args.limit_outer < 1
            or len(set(args.models)) != len(args.models)):
        parser.error("Folds >= 2, positive training parameters and unique models/L1 values required")
    settings = {"monkey": args.monkey, "outer_folds": args.outer_folds,
                "inner_folds": args.inner_folds, "seeds": args.seeds,
                "seed": args.seed, "l1": args.l1, "models": args.models,
                "epochs": args.epochs, "patience": args.patience,
                "lr": args.lr, "q_restarts": args.q_restarts}
    blocks = load_bartolo(args.data_dir, monkey=args.monkey)
    plan = make_plan(blocks, settings)
    validate_plan(plan)
    plan_hash = prepare_plan(args.output, plan)
    fit_count = settings["outer_folds"] * sum(
        1 if name == "q" else (settings["inner_folds"] * settings["seeds"]
                               * len(settings["l1"]) + 1)
        for name in settings["models"])
    print(f"Monkey {args.monkey}: {len(blocks)} blocks, "
          f"{settings['outer_folds']} outer / {settings['inner_folds']} inner folds; "
          f"up to {fit_count} model fits.", flush=True)
    if args.plan_only:
        print(f"Validated split plan at {args.output / 'plan.json'}")
        return
    limit = min(args.limit_outer or len(plan["folds"]), len(plan["folds"]))
    completed = []
    for round_ in plan["folds"][:limit]:
        i = round_["outer_fold"]
        file = args.output / f"fold_{i:02d}" / "fold.json"
        if file.exists():
            result = json.loads(file.read_text())
            if (result.get("plan_sha256") != plan_hash or result.get("outer_fold") != i
                    or result.get("test_block_ids") != round_["test_block_ids"]
                    or set(result.get("models", {})) != set(settings["models"])):
                raise ValueError(f"Completed {file} does not match this run's plan")
            print(f"Outer fold {i + 1}/{len(plan['folds'])}: already completed", flush=True)
        else:
            print(f"Outer fold {i + 1}/{len(plan['folds'])}: fitting", flush=True)
            result = run_round(blocks, round_, settings, args.output, plan_hash)
            print(f"  completed in {result['elapsed_seconds']:.1f} seconds", flush=True)
        completed.append(result)
        write_json(args.output / "progress.json", {
            "completed_outer_folds": [v["outer_fold"] for v in completed],
            "total_outer_folds": len(plan["folds"]), "plan_sha256": plan_hash})
    if len(completed) == len(plan["folds"]):
        report = summarize(plan, completed, blocks, args.bootstrap, args.seed + 5000)
        write_json(args.output / "summary.json", report)
        plot_summary(report, args.output / "crossval_nll.png")
        for name, stat in report["models"].items():
            print(f"{name} cross-validated NLL/choice: {stat['mean']:.4f} "
                  f"(outer-fold s.e.m. {stat['outer_fold_sem']:.4f})", flush=True)
        print(f"Saved {args.output / 'summary.json'} and crossval_nll.png")
    else:
        print("Partial run saved; rerun the same command without --limit-outer to resume.")


if __name__ == "__main__":
    main()
