"""Nested cross-validation over whole task blocks (paper Fig. 1c, Methods).

python -m monkey_reversal.cv --data-dir data/bartolo-monkey --monkey V \
    --output results/cv

Each monkey's blocks, in recording order, are cut into ten folds of
consecutive blocks. Outer round k holds out fold k for testing. Inner round j
uses one of the nine remaining folds for validation (early stopping) and the
other eight for training. For each outer round, the inner model (across inner
rounds and seeds) with the lowest NLL on its training + validation trials is
selected and scored once on fold k. Test blocks never enter fitting,
early stopping or selection.

Simplification versus the paper: the RNN L1 coefficient is fixed at 1e-5
instead of being searched over {1e-5, ..., 1e-1}.

Recovery test (--synthetic mf1 or bayes): the named classical model is first
fitted to ALL of the monkey's blocks, then used to generate a synthetic monkey
that plays the same blocks (same initial best option and reversal trial,
70/30 rewards). Everything else runs unchanged on the synthetic choices. The
output is SYNTHETIC: it tests whether the method can tell the strategies
apart, not what the monkey does.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import cognitive
from .data import load_bartolo

N_FOLDS = 10


def make_folds(n_blocks: int, n_folds: int = N_FOLDS) -> np.ndarray:
    """Fold id per block: consecutive blocks, as in the paper's Fig. 1c."""
    fold = np.empty(n_blocks, dtype=int)
    for k, chunk in enumerate(np.array_split(np.arange(n_blocks), n_folds)):
        fold[chunk] = k
    return fold


def inner_rounds(n_folds: int = N_FOLDS):
    """(outer test fold, inner validation fold) pairs: 10 x 9."""
    return [(k, v) for k in range(n_folds) for v in range(n_folds) if v != k]


def masks(fold: np.ndarray, rounds, seeds: int):
    members = [(k, v, s) for (k, v) in rounds for s in range(seeds)]
    train = np.array([(fold != k) & (fold != v) for k, v, _ in members])
    val = np.array([fold == v for _, v, _ in members])
    return members, train, val


def select(members, train_nll, val_nll, train_mask, val_mask, trials):
    """Index of the chosen member for each outer fold (paper's criterion)."""
    n_tr = train_mask.sum(1) * trials
    n_va = val_mask.sum(1) * trials
    combined = (train_nll * n_tr + val_nll * n_va) / (n_tr + n_va)
    chosen = {}
    for i, (k, _, _) in enumerate(members):
        if k not in chosen or combined[i] < combined[chosen[k]]:
            chosen[k] = i
    return [chosen[k] for k in sorted(chosen)]


def summarize(fold_nll_sum, fold_trials):
    per_fold = np.asarray(fold_nll_sum) / np.asarray(fold_trials)
    return {
        "test_nll": float(np.sum(fold_nll_sum) / np.sum(fold_trials)),  # trial-weighted
        "test_nll_per_fold": per_fold.tolist(),
        "test_nll_sem": float(per_fold.std(ddof=1) / np.sqrt(len(per_fold))),
        "test_trials_per_fold": [int(t) for t in fold_trials],
    }


def run_cognitive(name, actions, rewards, fold, seeds, seed):
    rng = np.random.default_rng(seed)
    members, train_mask, val_mask = masks(fold, inner_rounds(), seeds)
    params, tr, va = [], [], []
    for i, (k, v, s) in enumerate(members):
        p = cognitive.fit(name, actions[train_mask[i]], rewards[train_mask[i]], rng)
        nll = cognitive.block_nll(name, p, actions, rewards)
        params.append(p)
        tr.append(nll[train_mask[i]].sum() / actions[train_mask[i]].size)
        va.append(nll[val_mask[i]].sum() / actions[val_mask[i]].size)
    chosen = select(members, np.array(tr), np.array(va), train_mask, val_mask,
                    actions.shape[1])
    sums, counts, folds = [], [], []
    for k, i in enumerate(chosen):
        test = fold == k
        sums.append(float(cognitive.block_nll(name, params[i], actions[test], rewards[test]).sum()))
        counts.append(int(actions[test].size))
        folds.append({"outer_fold": k, "inner_validation_fold": members[i][1],
                      "seed": members[i][2], "params": params[i],
                      "train_nll": tr[i], "validation_nll": va[i]})
    spec = cognitive.SPECS[name]
    return {"model": name, "label": spec.label, "dimensions": spec.dimensions,
            "family": "bayes" if name.startswith("bayes") else "model-free",
            "parameter_count": len(spec.params),
            "folds": folds, **summarize(sums, counts)}


def run_gru(units, actions, rewards, fold, seeds, seed, patience, max_epochs,
            checkpoint: Path):
    from .ensemble import fit_ensemble

    switching = units == 1  # paper: switching GRU for d = 1, vanilla for d >= 2
    members, train_mask, val_mask = masks(fold, inner_rounds(), seeds)
    a = torch.as_tensor(actions)
    r = torch.as_tensor(rewards)
    result = fit_ensemble(a, r, train_mask, val_mask, units, switching,
                          seed=seed, patience=patience, max_epochs=max_epochs)
    capped = int(((result.epochs_run - 1 - result.best_epoch) < patience).sum())
    chosen = select(members, result.train_nll, result.validation_nll,
                    train_mask, val_mask, actions.shape[1])
    sums, counts, folds, states = [], [], [], []
    for k, i in enumerate(chosen):
        model = result.model.member(i)
        test = fold == k
        with torch.no_grad():
            scores = model(a[test], r[test])
            logp = torch.log_softmax(scores, -1).gather(-1, a[test][..., None])
        sums.append(float(-logp.sum()))
        counts.append(int(test.sum() * actions.shape[1]))
        folds.append({"outer_fold": k, "inner_validation_fold": members[i][1],
                      "seed": members[i][2], "best_epoch": int(result.best_epoch[i]),
                      "train_nll": float(result.train_nll[i]),
                      "validation_nll": float(result.validation_nll[i])})
        states.append(model.state_dict())
    torch.save({"units": units, "switching": switching, "fold_models": states},
               checkpoint)
    n_params = sum(p.numel() for p in result.model.member(0).parameters())
    return {"model": f"gru{units}",
            "label": f"{units}-unit {'switching' if switching else 'vanilla'} GRU",
            "dimensions": units, "family": "rnn", "parameter_count": n_params,
            "epochs_run": result.epochs_run,
            "members_hitting_epoch_cap": capped, "members": len(members),
            "folds": folds, **summarize(sums, counts)}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=Path("data/bartolo-monkey"))
    p.add_argument("--monkey", choices=["V", "W"], required=True)
    p.add_argument("--output", type=Path, default=Path("results/cv"))
    p.add_argument("--models", nargs="+",
                   default=["mf1", "bayes", "mf2", "gru1", "gru2", "gru3", "gru4"])
    p.add_argument("--seeds", type=int, default=1,
                   help="random seeds per inner round (paper: 3; 1 keeps runtime manageable)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--patience", type=int, default=200)
    p.add_argument("--max-epochs", type=int, default=20000)
    p.add_argument("--synthetic", choices=sorted(cognitive.SPECS),
                   help="replace the monkey's choices by this fitted model's (recovery test)")
    args = p.parse_args()
    torch.set_num_threads(1)

    blocks = load_bartolo(args.data_dir, args.monkey)
    actions = np.stack([b.action for b in blocks])
    rewards = np.stack([b.reward for b in blocks])
    fold = make_folds(len(blocks))
    generator = None
    if args.synthetic:
        rng = np.random.default_rng(args.seed + 100)
        fits = [cognitive.fit(args.synthetic, actions, rewards, rng) for _ in range(5)]
        params = min(fits, key=lambda q: cognitive.block_nll(
            args.synthetic, q, actions, rewards).sum())
        actions, rewards = cognitive.simulate(
            args.synthetic, params, [b.best_initial for b in blocks],
            [b.reversal_index for b in blocks], actions.shape[1], rng)
        generator = {"model": args.synthetic,
                     "params": dict(zip(cognitive.SPECS[args.synthetic].params, params)),
                     "note": "SYNTHETIC choices generated by this model fitted to all "
                             "of the monkey's blocks; not monkey data"}
    out = args.output / f"monkey-{args.monkey}"
    out.mkdir(parents=True, exist_ok=True)
    if generator:
        np.savez_compressed(out / "synthetic_data.npz", actions=actions, rewards=rewards)
    (out / "folds.json").write_text(json.dumps({
        "source": "Bartolo & Averbeck, Mendeley Data doi:10.17632/p7ft2bvphx.1",
        "synthetic_generator": generator,
        "monkey": args.monkey, "n_blocks": len(blocks),
        "trials_per_block": int(actions.shape[1]),
        "protocol": "10 folds of consecutive blocks; nested CV (10 outer x 9 inner)",
        "seeds_per_inner_round": args.seeds, "patience": args.patience,
        "max_epochs": args.max_epochs, "l1_recurrent": 1e-5, "lr": 0.005,
        "blocks": [{"session": b.session, "block_index": b.block_index,
                    "fold": int(f), "best_initial": b.best_initial,
                    "reversal_index": b.reversal_index}
                   for b, f in zip(blocks, fold)]}, indent=1) + "\n")
    for name in args.models:
        start = time.time()
        print(f"Monkey {args.monkey}: {name}", flush=True)
        if name.startswith("gru"):
            res = run_gru(int(name[3:]), actions, rewards, fold, args.seeds,
                          args.seed, args.patience, args.max_epochs,
                          out / f"{name}.pt")
        else:
            res = run_cognitive(name, actions, rewards, fold, args.seeds, args.seed)
        res["seconds"] = round(time.time() - start, 1)
        (out / f"{name}.json").write_text(json.dumps(res, indent=1) + "\n")
        print(f"  test NLL {res['test_nll']:.4f} ± {res['test_nll_sem']:.4f} "
              f"({res['seconds']} s)", flush=True)


if __name__ == "__main__":
    main()
