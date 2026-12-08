"""Robustness checks on the nested-CV results.

python -m monkey_reversal.checks

Needs results/cv (python -m monkey_reversal.cv, including the bias and
perseveration variants mf1b, bayesb, mfp), results/recovery/gen-{mf1,bayes}
(--synthetic runs) and, optionally, results/cv-seeds3 (--seeds 3). Writes to
results/checks/:
  recovery_phase.png       GRU phase portraits on SYNTHETIC model-free and
                           Bayesian monkeys, next to the generating model
  closed_loop_models.png   Fig. 1f closed-loop simulation for GRU, model-free
                           RL and model-free RL + perseveration
  checks.md / checks.json  all numbers: baselines with bias/perseveration,
                           NLL by block type, choice bias by block type,
                           recovery scores, seed robustness
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from . import cognitive
from .cv import make_folds
from .data import load_bartolo
from .figures import (CITE, INPUT_COLORS, MONKEYS, dimensionality,
                      gru_logit_and_change, load_fold_models, mean_ci,
                      observed_points)

CLASSICAL = ("mf1", "mf1b", "mfp", "mf2", "bayes", "bayesb")
GRUS = ("gru1", "gru2", "gru3", "gru4")
BLOCK_TYPES = {1: "object (what)", 2: "location (where)"}


def load(cv: Path, monkey: str, name: str):
    path = cv / f"monkey-{monkey}" / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def paired(a, b):
    from scipy import stats
    a, b = np.asarray(a), np.asarray(b)
    return float((a - b).mean()), float(stats.ttest_rel(a, b).pvalue)


# ---------------------------------------------------------------- 1. baselines
def baselines(cv: Path):
    rows, out = [], {}
    for m in MONKEYS:
        g2 = load(cv, m, "gru2")
        out[m] = {}
        for name in CLASSICAL:
            r = load(cv, m, name)
            if r is None:
                continue
            diff, p = paired(r["test_nll_per_fold"], g2["test_nll_per_fold"])
            out[m][name] = {"test_nll": r["test_nll"], "sem": r["test_nll_sem"],
                            "minus_gru2": diff, "p": p}
    for name in CLASSICAL:
        if name not in out["V"]:
            continue
        spec = cognitive.SPECS[name]
        cells = [f"{out[m][name]['test_nll']:.4f} (GRU2 better by "
                 f"{out[m][name]['minus_gru2']:+.4f}, p={out[m][name]['p']:.2g})"
                 for m in MONKEYS]
        rows.append(f"| {spec.label} | {spec.dimensions} | {len(spec.params)} | "
                    + " | ".join(cells) + " |")
    return out, rows


# -------------------------------------------------------------- 2. block type
def block_type_tables(data_dir: Path, cv: Path):
    out = {}
    for m in MONKEYS:
        blocks = load_bartolo(data_dir, m)
        A = np.stack([b.action for b in blocks])
        R = np.stack([b.reward for b in blocks])
        kind = np.array([b.block_type for b in blocks])
        fold = make_folds(len(blocks))
        out[m] = {"p_choose_A1": {BLOCK_TYPES[k]: float((A[kind == k] == 0).mean())
                                  for k in BLOCK_TYPES},
                  "n_blocks": {BLOCK_TYPES[k]: int((kind == k).sum()) for k in BLOCK_TYPES},
                  "test_nll": {}}
        for name in ("mf1", "mf1b", "mfp", "bayes", "gru1", "gru2"):
            per_block = np.zeros(len(blocks))
            if name.startswith("gru"):
                models = load_fold_models(cv, m, name)
                for k, model in enumerate(models):
                    test = fold == k
                    a = torch.as_tensor(A[test])
                    with torch.no_grad():
                        logp = torch.log_softmax(model(a, torch.as_tensor(R[test])), -1)
                    per_block[test] = -logp.gather(-1, a[..., None]).squeeze(-1).sum(1).numpy()
            else:
                r = load(cv, m, name)
                if r is None:
                    continue
                for k, f in enumerate(r["folds"]):
                    test = fold == k
                    per_block[test] = cognitive.block_nll(name, f["params"], A[test], R[test])
            out[m]["test_nll"][name] = {BLOCK_TYPES[k]: float(per_block[kind == k].sum() /
                                                              A[kind == k].size)
                                        for k in BLOCK_TYPES}
        r = load(cv, m, "mf1b")
        if r is not None:
            out[m]["mf1b_bias_per_fold"] = [f["params"][2] for f in r["folds"]]
    return out


# -------------------------------------------------------------- 3. recovery
def recovery(rec: Path, out_png: Path):
    gens = [("mf1", "Synthetic model-free RL monkey"), ("bayes", "Synthetic Bayesian monkey")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    summary = {}
    for row, (gen, title) in enumerate(gens):
        cv = rec / f"gen-{gen}"
        meta = json.loads((cv / "monkey-V" / "folds.json").read_text())
        truth = tuple(meta["synthetic_generator"]["params"].values())
        data = np.load(cv / "monkey-V" / "synthetic_data.npz")
        A, R = data["actions"], data["rewards"]
        fold = make_folds(len(A))
        scores = {n: load(cv, "V", n) for n in ("mf1", "bayes", "gru1")}
        summary[gen] = {"generator_params": meta["synthetic_generator"]["params"],
                        "test_nll": {n: r["test_nll"] for n, r in scores.items() if r},
                        "true_model_nll": float(cognitive.block_nll(gen, truth, A, R).sum() / A.size)}
        # left: generating model; right: GRU fitted to its synthetic choices
        ax = axes[row, 0]
        L = cognitive.logits(gen, truth, A, R)
        lo, hi = np.quantile(L, [0.005, 0.995])
        for (ai, ri), color in INPUT_COLORS.items():
            x, y = cognitive.phase_curve(gen, truth, ai, ri, grid=401)
            keep = (x >= lo) & (x <= hi)
            ax.plot(x[keep], y[keep], color=color, linewidth=2.2,
                    label=f"A{ai + 1}, {'reward' if ri else 'no reward'}")
        ax.set_title(f"{title}: generating model", fontsize=10)
        ax = axes[row, 1]
        for k, model in enumerate(load_fold_models(cv, "V", "gru1")):
            test = fold == k
            with torch.no_grad():
                s = model(torch.as_tensor(A[test]), torch.as_tensor(R[test]))
            Lk = (s[..., 0] - s[..., 1]).numpy()
            l, dl, a, r = observed_points(Lk, A[test], R[test])
            for (ai, ri), color in INPUT_COLORS.items():
                sel = (a == ai) & (r == ri)
                ax.scatter(l[sel], dl[sel], s=3, color=color, alpha=0.15, linewidths=0)
            lo, hi = np.quantile(Lk, [0.005, 0.995])
            h = torch.linspace(-1, 1, 401, dtype=torch.float64)[:, None]
            for (ai, ri), color in INPUT_COLORS.items():
                x, y = gru_logit_and_change(model, h, ai, ri)
                keep = (x >= lo) & (x <= hi)
                o = np.argsort(x[keep])
                ax.plot(x[keep][o], y[keep][o], color=color, linewidth=1, alpha=0.55)
        ax.set_title(f"One-unit GRU fitted to that synthetic monkey (10 folds)", fontsize=10)
        for ax in axes[row]:
            ax.axhline(0, color="black", linewidth=0.7)
            ax.axvline(0, color="gray", linewidth=0.6, linestyle=":")
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlabel("Logit L")
        axes[row, 0].set_ylabel("Logit change ΔL")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Recovery test on SYNTHETIC data: monkey V's block structure, choices "
                 "generated by fitted classical models", fontsize=10)
    fig.text(0.5, 0.005, CITE, ha="center", fontsize=6.5, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    return summary


# ------------------------------------------------------------ 4. closed loop
def closed_loop(data_dir: Path, cv: Path, out_png: Path, rollouts=200, seed=3):
    from .simulate import simulate_choices
    rng = np.random.default_rng(seed)
    offsets = np.arange(-20, 21)
    rows = {"data": [], "gru2": [], "mf1": [], "mfp": [], "bayes": []}
    for m in MONKEYS:
        blocks = load_bartolo(data_dir, m)
        fold = make_folds(len(blocks))
        grus = load_fold_models(cv, m, "gru2")
        params = {n: [f["params"] for f in load(cv, m, n)["folds"]] for n in ("mf1", "mfp", "bayes")}
        for block, k in zip(blocks, fold):
            idx = offsets + block.reversal_index
            ok = (idx >= 0) & (idx < len(block.action))
            best = block.best_initial
            row = {key: np.full(len(offsets), np.nan) for key in rows}
            row["data"][ok] = block.action[idx[ok]] == best
            sims = simulate_choices(grus[k], block, rollouts, rng)
            row["gru2"][ok] = (sims[:, idx[ok]] == best).mean(0)
            for n in ("mf1", "mfp", "bayes"):
                acts, _ = cognitive.simulate(n, params[n][k], np.full(rollouts, best),
                                             np.full(rollouts, block.reversal_index),
                                             len(block.action), rng)
                row[n][ok] = (acts[:, idx[ok]] == best).mean(0)
            for key in rows:
                rows[key].append(row[key])
    rows = {k: np.array(v) for k, v in rows.items()}
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    styles = {"data": ("Monkeys (data)", "#1f1f1f"), "gru2": ("d = 2 GRU", "#2f6db5"),
              "mf1": ("Model-free RL (d = 1)", "#b8741a"),
              "mfp": ("Model-free RL + bias + perseveration", "#7a4fa0"),
              "bayes": ("Bayesian inference (d = 1)", "#4f8f4a")}
    summary = {}
    for key, (label, color) in styles.items():
        mean, lo, hi = mean_ci(rows[key], np.random.default_rng(7))
        ax.plot(offsets, mean, color=color, label=label, linewidth=2)
        ax.fill_between(offsets, lo, hi, color=color, alpha=0.15, linewidth=0)
        v = np.nanmean(rows[key], 0)
        summary[key] = {"pre_reversal": float(v[offsets < 0].mean()),
                        "trials_10_to_20": float(v[offsets >= 10].mean())}
    ax.axvline(0, color="gray", linestyle="--", linewidth=1)
    ax.set(xlabel="Trials from reversal", ylabel="P(choose initially better option)",
           ylim=(0, 1), title="Closed-loop simulation, 190 blocks, held-out-fold models")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.5, 0.005, CITE, ha="center", fontsize=6, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    return summary


# ------------------------------------------------------------------ 5. seeds
def seeds(cv1: Path, cv3: Path):
    """Compare 1 vs 3 seeds per inner round for the GRUs that were rerun.

    The 3-seed rerun covers gru1 and gru2 (the selected dimensionality); the
    question is whether more restarts change held-out NLL or the gru2 > gru1 gap.
    """
    out = {}
    for m in MONKEYS:
        names = [n for n in GRUS if load(cv3, m, n)]
        if not names:
            continue
        r1 = {n: load(cv1, m, n) for n in names}
        r3 = {n: load(cv3, m, n) for n in names}
        row = {"models": names,
               "test_nll_1_seed": {n: r1[n]["test_nll"] for n in names},
               "test_nll_3_seeds": {n: r3[n]["test_nll"] for n in names},
               "diff_3_minus_1": {}}
        for n in names:
            d, p = paired(r3[n]["test_nll_per_fold"], r1[n]["test_nll_per_fold"])
            row["diff_3_minus_1"][n] = {"mean": d, "p": p}
        if {"gru1", "gru2"} <= set(names):
            d, p = paired(r3["gru2"]["test_nll_per_fold"], r3["gru1"]["test_nll_per_fold"])
            row["gru2_minus_gru1_3_seeds"] = {"mean": d, "p": p}
        if set(GRUS) <= set(names):
            row["d_star_1_seed"] = dimensionality(r1)["d_star"]
            row["d_star_3_seeds"] = dimensionality(r3)["d_star"]
        out[m] = row
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=Path("data/bartolo-monkey"))
    p.add_argument("--cv", type=Path, default=Path("results/cv"))
    p.add_argument("--cv-seeds3", type=Path, default=Path("results/cv-seeds3"))
    p.add_argument("--recovery", type=Path, default=Path("results/recovery"))
    p.add_argument("--output", type=Path, default=Path("results/checks"))
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result = {}
    result["baselines"], base_rows = baselines(args.cv)
    result["block_type"] = block_type_tables(args.data_dir, args.cv)
    result["recovery"] = recovery(args.recovery, args.output / "recovery_phase.png")
    result["closed_loop"] = closed_loop(args.data_dir, args.cv,
                                        args.output / "closed_loop_models.png")
    result["seeds"] = seeds(args.cv, args.cv_seeds3)
    (args.output / "checks.json").write_text(json.dumps(result, indent=1) + "\n")

    L = ["# Robustness checks (generated by `python -m monkey_reversal.checks`)", "",
         "## 1. Classical baselines with side bias and perseveration", "",
         "Held-out NLL per trial (nested CV); difference to the 2-unit GRU and paired "
         "t-test over the 10 outer folds.", "",
         "| Model | d | Params | Monkey V | Monkey W |", "|---|---|---|---|---|", *base_rows, "",
         "## 2. By block type (object vs location)", ""]
    for m, r in result["block_type"].items():
        line = (f"Monkey {m}: blocks {r['n_blocks']}; P(choose A1) "
                + ", ".join(f"{k} {v:.3f}" for k, v in r["p_choose_A1"].items()))
        if "mf1b_bias_per_fold" in r:
            b = np.array(r["mf1b_bias_per_fold"])
            line += f"; fitted side bias (mf1b) {b.mean():+.3f} ± {b.std():.3f} across folds"
        L.append(line)
        L += ["", "| Model | " + " | ".join(BLOCK_TYPES.values()) + " |", "|---|---|---|"]
        for n, v in r["test_nll"].items():
            L.append(f"| {n} | " + " | ".join(f"{x:.4f}" for x in v.values()) + " |")
        L.append("")
    L += ["## 3. Recovery test (SYNTHETIC data, monkey V block structure)", ""]
    for gen, r in result["recovery"].items():
        L.append(f"- Generator **{gen}** {r['generator_params']}: held-out NLL "
                 + ", ".join(f"{n} {v:.4f}" for n, v in r["test_nll"].items())
                 + f"; true model with true parameters {r['true_model_nll']:.4f}")
    L += ["", "## 4. Closed-loop simulation (Fig. 1f gap)", ""]
    for k, v in result["closed_loop"].items():
        L.append(f"- {k}: before reversal {v['pre_reversal']:.3f}; trials +10..+20 "
                 f"{v['trials_10_to_20']:.3f}")
    L += ["", "## 5. Seeds per inner round (GRUs)", ""]
    for m, v in result["seeds"].items():
        parts = [f"{n} {v['test_nll_1_seed'][n]:.4f} → {v['test_nll_3_seeds'][n]:.4f} "
                 f"(paired diff {v['diff_3_minus_1'][n]['mean']:+.4f}, p = {v['diff_3_minus_1'][n]['p']:.2f})"
                 for n in v["models"]]
        line = f"- Monkey {m}, held-out NLL 1 seed → 3 seeds: " + "; ".join(parts) + "."
        if "gru2_minus_gru1_3_seeds" in v:
            g = v["gru2_minus_gru1_3_seeds"]
            line += f" With 3 seeds, gru2 − gru1 = {g['mean']:+.4f} (p = {g['p']:.3f})."
        if "d_star_3_seeds" in v:
            line += f" d* = {v['d_star_1_seed']} (1 seed), {v['d_star_3_seeds']} (3 seeds)."
        L.append(line)
    if not result["seeds"]:
        L.append("- Not available yet (run cv with --seeds 3 --output results/cv-seeds3).")
    (args.output / "checks.md").write_text("\n".join(L) + "\n")
    print((args.output / "checks.md").read_text())


if __name__ == "__main__":
    main()
