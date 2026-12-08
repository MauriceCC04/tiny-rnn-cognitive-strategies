"""Make all reproduction figures from saved nested-CV results.

python -m monkey_reversal.figures --cv results/cv --output results/figures

Reads results/cv/monkey-{V,W}/*.json and gru*.pt (written by
monkey_reversal.cv) and the raw data, and writes:
  fig1e_nll_vs_d.png       analogue of Fig. 1e (left): held-out NLL vs d
  fig1f_reversal_pooled.png analogue of Fig. 1f (left): both monkeys pooled
  fig3_phase_V.png         analogue of Fig. 3b,c (monkey V)
  fig3_phase_W.png         same for monkey W (cf. Supplementary Fig. 15g)
  summary.json / summary.md  numbers, d* estimate and paired t-tests
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats

from . import cognitive
from .cv import make_folds
from .data import load_bartolo
from .model import ChoiceGRU
from .simulate import simulate_choices

MONKEYS = ("V", "W")
GRUS = ("gru1", "gru2", "gru3", "gru4")
COGNITIVE = ("mf1", "bayes", "mf2", "mfp")
COLORS = {"rnn": "#1f1f1f", "model-free": "#d08c2c", "bayes": "#4f8f4a"}
INPUT_COLORS = {(0, 0): "#95b9df", (0, 1): "#205795",
                (1, 0): "#e6a3a0", (1, 1): "#a43132"}
CITE = ("Data: Bartolo & Averbeck (Mendeley Data, doi:10.17632/p7ft2bvphx.1). "
        "Method: Ji-An, Benna & Mattar, Nature 644 (2025). Our reimplementation.")


def load_results(cv_dir: Path):
    res = {}
    for m in MONKEYS:
        res[m] = {}
        for name in GRUS + COGNITIVE:
            path = cv_dir / f"monkey-{m}" / f"{name}.json"
            if path.exists():
                res[m][name] = json.loads(path.read_text())
    return res


def load_fold_models(cv_dir: Path, monkey: str, name: str) -> list[ChoiceGRU]:
    ckpt = torch.load(cv_dir / f"monkey-{monkey}" / f"{name}.pt", weights_only=True)
    models = []
    for state in ckpt["fold_models"]:
        model = ChoiceGRU(ckpt["units"], ckpt["switching"]).double()
        model.load_state_dict(state)
        model.eval()
        models.append(model)
    return models


# ---------------------------------------------------------------- statistics
def dimensionality(res_m: dict) -> dict:
    """Paper's d* rule with paired t-tests over the 10 outer folds (alpha 0.05)."""
    per_fold = {int(n[3:]): np.array(res_m[n]["test_nll_per_fold"])
                for n in GRUS if n in res_m}
    ds = sorted(per_fold)

    def better(d, others):  # d significantly better than every model in others
        return all(stats.ttest_rel(per_fold[d], per_fold[o]).pvalue < 0.05 and
                   per_fold[d].mean() < per_fold[o].mean() for o in others)

    candidates = [d for d in ds if better(d, [o for o in ds if o < d])]
    d_star = ds[0]
    for d in candidates:
        if all(not better(e, [o for o in ds if o < e]) for e in ds if e > d):
            d_star = d
            break
    tests = {f"gru{a}_vs_gru{b}": float(stats.ttest_rel(per_fold[a], per_fold[b]).pvalue)
             for a in ds for b in ds if a < b}
    return {"d_star": d_star, "paired_t_pvalues": tests}


def model_vs_baselines(res_m: dict, rnn="gru2") -> dict:
    out = {}
    for name in COGNITIVE:
        if name in res_m and rnn in res_m:
            a = np.array(res_m[name]["test_nll_per_fold"])
            b = np.array(res_m[rnn]["test_nll_per_fold"])
            t = stats.ttest_rel(a, b)
            out[f"{name}_minus_{rnn}"] = {"mean_diff": float((a - b).mean()),
                                          "pvalue": float(t.pvalue)}
    return out


# ------------------------------------------------------------------ Fig. 1e
def fig1e(res, path: Path):
    panels = [(m, f"Monkey {m}") for m in MONKEYS] + [("avg", "Average of 2 monkeys")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=False)
    for ax, (key, title) in zip(axes, panels):
        def per_fold(name):
            if key == "avg":
                return np.mean([res[m][name]["test_nll_per_fold"] for m in MONKEYS], 0)
            return np.array(res[key][name]["test_nll_per_fold"])

        def pooled(name):
            if key == "avg":
                return np.mean([res[m][name]["test_nll"] for m in MONKEYS])
            return res[key][name]["test_nll"]

        sem = lambda v: v.std(ddof=1) / np.sqrt(len(v))
        ds = [int(n[3:]) for n in GRUS]
        y = [pooled(n) for n in GRUS]
        e = [sem(per_fold(n)) for n in GRUS]
        ax.errorbar(ds, y, e, color=COLORS["rnn"], marker="o", capsize=3,
                    label="GRU (RNN)", zorder=3)
        for name, marker, dx in (("mf1", "s", -0.08), ("mf2", "s", -0.08),
                                 ("mfp", "D", 0.08), ("bayes", "^", 0.08)):
            fam = res[MONKEYS[0]][name]["family"]
            d = res[MONKEYS[0]][name]["dimensions"]
            ax.errorbar(d + dx, pooled(name), sem(per_fold(name)),
                        color="#7a4fa0" if name == "mfp" else COLORS[fam], marker=marker, capsize=3, linestyle="none",
                        label={"mf1": "Model-free RL", "mf2": None,
                               "mfp": "Model-free RL + bias + persev.",
                               "bayes": "Bayesian inference"}[name])
        ax.set_xticks(ds)
        ax.set_xlabel("No. of dynamical variables (d)")
        ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Held-out NLL per trial\n(lower is better)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Nested 10-fold CV on whole blocks; error bars: s.e.m. across 10 "
                 "outer folds", fontsize=9)
    fig.text(0.5, 0.005, CITE, ha="center", fontsize=6.5, color="#555555")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ Fig. 1f
def reversal_traces(data_dir: Path, cv_dir: Path, rollouts: int, seed: int):
    """Observed, simulated (closed-loop) and predicted (one-step) traces per block."""
    rng = np.random.default_rng(seed)
    offsets = np.arange(-20, 21)
    rows = {"observed": [], "simulated": [], "predicted": []}
    for m in MONKEYS:
        blocks = load_bartolo(data_dir, m)
        fold = make_folds(len(blocks))
        models = load_fold_models(cv_dir, m, "gru2")
        for block, k in zip(blocks, fold):
            model = models[k]  # never trained or selected on this block
            idx = offsets + block.reversal_index
            ok = (idx >= 0) & (idx < len(block.action))
            row = {key: np.full(len(offsets), np.nan) for key in rows}
            best = block.best_initial
            row["observed"][ok] = block.action[idx[ok]] == best
            sims = simulate_choices(model, block, rollouts, rng)
            row["simulated"][ok] = (sims[:, idx[ok]] == best).mean(0)
            with torch.no_grad():
                p = torch.softmax(model(torch.as_tensor(block.action[None]),
                                        torch.as_tensor(block.reward[None])), -1)[0]
            row["predicted"][ok] = p[idx[ok], best].numpy()
            for key in rows:
                rows[key].append(row[key])
    return offsets, {k: np.array(v) for k, v in rows.items()}


def mean_ci(values, rng, draws=2000):
    mean, lo, hi = [], [], []
    for col in values.T:
        c = col[np.isfinite(col)]
        boot = rng.choice(c, size=(draws, len(c))).mean(1)
        mean.append(c.mean())
        lo.append(np.quantile(boot, 0.025))
        hi.append(np.quantile(boot, 0.975))
    return np.array(mean), np.array(lo), np.array(hi)


def fig1f(offsets, traces, path: Path):
    rng = np.random.default_rng(7)
    n = len(traces["observed"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    specs = (("observed", "Monkeys (data)", "#1f1f1f"),
             ("simulated", "d = 2 GRU, simulated in the task", "#2f6db5"),
             ("predicted", "d = 2 GRU, next-trial prediction", "#c0392b"))
    for ax, keys, title in ((axes[0], ("observed", "simulated"),
                             "Closed-loop simulation (GRU makes its own choices)"),
                            (axes[1], ("observed", "predicted"),
                             "One-step prediction on the held-out data")):
        for key, label, color in specs:
            if key not in keys:
                continue
            m, lo, hi = mean_ci(traces[key], rng)
            ax.plot(offsets, m, color=color, label=label, linewidth=2)
            ax.fill_between(offsets, lo, hi, color=color, alpha=0.18, linewidth=0)
        ax.axvline(0, color="gray", linestyle="--", linewidth=1)
        ax.set_xlabel("Trials from reversal")
        ax.set_title(title, fontsize=9.5)
        ax.legend(frameon=False, fontsize=8, loc="lower left")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("P(choose initially better option)")
    axes[0].set_ylim(0, 1)
    fig.suptitle(f"{n} blocks from 2 monkeys, each scored with the model of its held-out "
                 "fold; mean ± 95% bootstrap CI across blocks", fontsize=9)
    fig.text(0.5, 0.005, CITE, ha="center", fontsize=6.5, color="#555555")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------- Fig. 3
def gru_logit_and_change(model: ChoiceGRU, h, action, reward):
    with torch.no_grad():
        s = model.readout(h)
        a = torch.full((len(h),), action, dtype=torch.long)
        r = torch.full((len(h),), reward, dtype=torch.long)
        s2 = model.readout(model.step(h, a, r))
    logit = (s[:, 0] - s[:, 1]).numpy()
    return logit, (s2[:, 0] - s2[:, 1]).numpy() - logit


def observed_points(logits_bt, actions, rewards):
    """(logit, change, action, reward) for every held-out trial transition."""
    l = logits_bt[:, :-1].ravel()
    dl = (logits_bt[:, 1:] - logits_bt[:, :-1]).ravel()
    return l, dl, actions[:, :-1].ravel(), rewards[:, :-1].ravel()


def fig3(data_dir: Path, cv_dir: Path, res_m: dict, monkey: str, path: Path):
    blocks = load_bartolo(data_dir, monkey)
    A = np.stack([b.action for b in blocks])
    R = np.stack([b.reward for b in blocks])
    fold = make_folds(len(blocks))
    grus = load_fold_models(cv_dir, monkey, "gru1")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9))
    titles = {"mf1": "Model-free RL (d = 1)", "bayes": "Bayesian inference (d = 1)",
              "gru1": "One-unit GRU (d = 1)"}
    for ax, name in zip(axes, ("mf1", "bayes", "gru1")):
        for k in range(len(set(fold))):
            test = fold == k
            if name == "gru1":
                model = grus[k]
                with torch.no_grad():
                    s = model(torch.as_tensor(A[test]), torch.as_tensor(R[test]))
                L = (s[..., 0] - s[..., 1]).numpy()
            else:
                params = res_m[name]["folds"][k]["params"]
                L = cognitive.logits(name, params, A[test], R[test])
            l, dl, a, r = observed_points(L, A[test], R[test])
            for (ai, ri), color in INPUT_COLORS.items():
                sel = (a == ai) & (r == ri)
                ax.scatter(l[sel], dl[sel], s=3, color=color, alpha=0.15, linewidths=0)
            lo, hi = np.quantile(L, [0.005, 0.995])
            for (ai, ri), color in INPUT_COLORS.items():
                if name == "gru1":
                    hgrid = torch.linspace(-1, 1, 401, dtype=torch.float64)[:, None]
                    x, y = gru_logit_and_change(model, hgrid, ai, ri)
                else:
                    x, y = cognitive.phase_curve(name, params, ai, ri, grid=401)
                keep = (x >= lo) & (x <= hi)
                order = np.argsort(x[keep])
                ax.plot(x[keep][order], y[keep][order], color=color, linewidth=1.1,
                        alpha=0.55,
                        label=(f"A{ai + 1}, {'reward' if ri else 'no reward'}"
                               if k == 0 else None))
        ax.axhline(0, color="black", linewidth=0.7)
        ax.axvline(0, color="gray", linewidth=0.6, linestyle=":")
        ax.set_title(f"{titles[name]}\nheld-out NLL {res_m[name]['test_nll']:.3f}",
                     fontsize=9.5)
        ax.set_xlabel("Logit  L = log P(A1)/P(A2)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Logit change  ΔL")
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.suptitle(f"Monkey {monkey}: phase portraits. Lines: the 10 outer-fold models; "
                 "dots: each model's held-out trials", fontsize=9)
    fig.text(0.5, 0.005, CITE, ha="center", fontsize=6.5, color="#555555")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ summary
def write_summary(res, traces, out: Path):
    summary = {}
    lines = ["# Nested-CV results (generated by `python -m monkey_reversal.figures`)",
             "", "Held-out NLL per trial (trial-weighted over 10 outer folds) "
             "± s.e.m. across folds.", "",
             "| Model | d | Params | Monkey V | Monkey W |", "|---|---|---|---|---|"]
    for name in COGNITIVE + GRUS:
        r = res["V"][name]
        n_params = (len(cognitive.SPECS[name].params) if name in COGNITIVE
                    else r.get("parameter_count", ""))
        cells = [f"{res[m][name]['test_nll']:.4f} ± {res[m][name]['test_nll_sem']:.4f}"
                 for m in MONKEYS]
        lines.append(f"| {r['label']} | {r['dimensions']} | {n_params} | "
                     f"{cells[0]} | {cells[1]} |")
    lines.append("")
    for m in MONKEYS:
        dim = dimensionality(res[m])
        comp = model_vs_baselines(res[m])
        capped = {n: f"{res[m][n]['members_hitting_epoch_cap']}/{res[m][n]['members']}"
                  for n in GRUS}
        summary[m] = {"dimensionality": dim, "gru2_vs_baselines": comp,
                      "members_hitting_epoch_cap": capped,
                      "test_nll": {n: res[m][n]["test_nll"] for n in COGNITIVE + GRUS}}
        lines += [f"## Monkey {m}", "",
                  f"- Estimated dimensionality d* (paper's rule, paired t-tests over "
                  f"outer folds): **{dim['d_star']}**",
                  "- 2-unit GRU vs classical models (paired t-test over folds): " +
                  "; ".join(f"{k}: Δ={v['mean_diff']:+.4f}, p={v['pvalue']:.3g}"
                            for k, v in comp.items()),
                  "- GRU p-values: " + ", ".join(f"{k} p={v:.3g}" for k, v in
                                                 dim["paired_t_pvalues"].items()),
                  f"- Inner models that hit the epoch cap without early stopping: {capped}",
                  ""]
    if traces is not None:
        off, tr = traces
        lines += ["## Pooled reversal curves", "",
                  f"- {len(tr['observed'])} blocks (both monkeys)."]
        for key in ("observed", "simulated", "predicted"):
            v = np.nanmean(tr[key], 0)
            pre, post = v[off < 0].mean(), v[(off >= 10)].mean()
            summary.setdefault("reversal", {})[key] = {
                "mean_pre_reversal": float(pre), "mean_trials_10_to_20": float(post)}
            lines.append(f"- {key}: mean P(initial best) before reversal {pre:.3f}; "
                         f"trials +10..+20 {post:.3f}")
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (out / "summary.md").write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=Path("data/bartolo-monkey"))
    p.add_argument("--cv", type=Path, default=Path("results/cv"))
    p.add_argument("--output", type=Path, default=Path("results/figures"))
    p.add_argument("--rollouts", type=int, default=200)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    res = load_results(args.cv)
    fig1e(res, args.output / "fig1e_nll_vs_d.png")
    traces = reversal_traces(args.data_dir, args.cv, args.rollouts, args.seed)
    fig1f(*traces, args.output / "fig1f_reversal_pooled.png")
    for m in MONKEYS:
        fig3(args.data_dir, args.cv, res[m], m, args.output / f"fig3_phase_{m}.png")
    write_summary(res, traces, args.output)
    print(f"Figures written to {args.output}")


if __name__ == "__main__":
    main()
