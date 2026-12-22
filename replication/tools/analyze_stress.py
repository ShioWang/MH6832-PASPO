"""Aggregate stress-test episodes (stress_results/eval_*.csv) into tables and figures.

    python tools\\analyze_stress.py --in stress_results --out stress_results\\summary

Tables  : table_main.csv   - per method x vol_scale x action-rule, averaged over training seeds
          table_per_seed.csv - per trained model: baseline vs high-vol and Delta J
          table_paired_paspo_vs_optlayer.csv - same seed, same paths: mean difference + path-bootstrap CI
Figures : fig_stress_returns.png, fig_stress_violations.png, fig_stress_delta.png, fig_stress_delta_cvar.png
Notes   : 'tail' metrics are computed per trained model over its paths, then averaged over seeds.
          Bootstrap CIs resample market paths only; they do NOT cover training-seed randomness.
"""
import argparse, glob, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ORDER = [("paspo", "PASPO", "#257de0"), ("optlayer", "OptLayer", "#f47230"),
         ("lagrange", "Lagrangian", "#00b894"), ("staticlp", "Static LP", "#f2a600")]
TEXT, MUTED, GRID = "#1f1f1f", "#5c5c5c", "#e6e6e6"


def cvar(x, q=0.05):
    x = np.sort(np.asarray(x)); k = max(1, int(np.ceil(q * len(x))))
    return x[:k].mean()


def per_model(df):
    g = df.groupby(["method", "train_seed", "run", "vol_scale", "explore"])
    out = g.apply(lambda d: pd.Series({
        "n_episodes": len(d), "n_paths": d.path_id.nunique(),
        "episode_reward": d.episode_reward.mean(), "cum_return": d.cum_return.mean(),
        "cum_return_p05": d.cum_return.quantile(0.05), "cum_return_cvar05": cvar(d.cum_return),
        "max_drawdown": d.max_drawdown.mean(), "avg_turnover": d.avg_turnover.mean(),
        "violating_step_rate": d.steps_violating.sum() / d.steps.sum(),
        "max_violation": d.max_violation.max(), "max_budget_dev": d.max_budget_dev.max(),
        "min_weight": d.min_weight.min()})).reset_index()
    return out


def style(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=10)
    ax.set_ylabel(ylabel, color=TEXT)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color("#9c9c9c")
    ax.tick_params(colors=MUTED)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="stress_results")
    ap.add_argument("--out", default=os.path.join("stress_results", "summary"))
    ap.add_argument("--rule", choices=["deterministic", "stochastic"], default="deterministic",
                    help="action rule shown in the figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(a.inp, "eval_*.csv"))], ignore_index=True)
    df = df[df.method != "dummy"]
    df["explore"] = df.explore.astype(str).str.lower() == "true"

    pm = per_model(df)
    pm.to_csv(os.path.join(a.out, "table_per_model.csv"), index=False)
    metrics = ["episode_reward", "cum_return", "cum_return_p05", "cum_return_cvar05", "max_drawdown",
               "avg_turnover", "violating_step_rate", "max_violation"]
    main_t = pm.groupby(["method", "vol_scale", "explore"]).agg(
        n_models=("run", "nunique"), n_paths=("n_paths", "max"),
        **{m: (m, "mean") for m in metrics},
        **{f"{m}_seed_min": (m, "min") for m in ["episode_reward", "cum_return_cvar05"]},
        **{f"{m}_seed_max": (m, "max") for m in ["episode_reward", "cum_return_cvar05"]}).reset_index()
    main_t["action_rule"] = np.where(main_t.explore, "stochastic", "deterministic")
    main_t.drop(columns="explore").to_csv(os.path.join(a.out, "table_main.csv"), index=False)

    base, high = sorted(df.vol_scale.unique())[0], sorted(df.vol_scale.unique())[-1]
    piv = pm.pivot_table(index=["method", "train_seed", "run", "explore"], columns="vol_scale",
                         values=["episode_reward", "cum_return_cvar05", "violating_step_rate"]).reset_index()
    piv.columns = ["_".join(str(c) for c in col if c != "") for col in piv.columns]
    for m in ["episode_reward", "cum_return_cvar05", "violating_step_rate"]:
        piv[f"delta_{m}"] = piv[f"{m}_{high}"] - piv[f"{m}_{base}"]
    piv.to_csv(os.path.join(a.out, "table_per_seed.csv"), index=False)

    rows, rng = [], np.random.default_rng(0)
    for seed in sorted(df.train_seed.unique()):
        for k in (base, high):
            for ex in (False, True):
                pa = df[(df.method == "paspo") & (df.train_seed == seed) & (df.vol_scale == k) & (df.explore == ex)]
                op = df[(df.method == "optlayer") & (df.train_seed == seed) & (df.vol_scale == k) & (df.explore == ex)]
                if pa.empty or op.empty:
                    continue
                d = (pa.groupby("path_id").episode_reward.mean() - op.groupby("path_id").episode_reward.mean()).dropna()
                boots = [rng.choice(d.values, len(d)).mean() for _ in range(2000)]
                rows.append({"train_seed": seed, "vol_scale": k, "action_rule": "stochastic" if ex else "deterministic",
                             "n_paths": len(d), "mean_diff_episode_reward": d.mean(),
                             "ci95_low": np.percentile(boots, 2.5), "ci95_high": np.percentile(boots, 97.5),
                             "share_paths_paspo_better": (d > 0).mean()})
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(a.out, "table_paired_paspo_vs_optlayer.csv"), index=False)

    ex = a.rule == "stochastic"
    sub = df[(df.explore == ex) | (df.method == "staticlp")]
    present = [o for o in ORDER if o[0] in sub.method.unique()]

    # Fig A: distribution of cumulative return over paths, per method, baseline vs high vol
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=160)
    pos, labels = [], []
    for i, (m, lab, col) in enumerate(present):
        for j, k in enumerate((base, high)):
            x = sub[(sub.method == m) & (sub.vol_scale == k)].groupby(["run", "path_id"]).cum_return.mean().values
            p = i * 3 + j
            bp = ax.boxplot(x, positions=[p], widths=0.7, patch_artist=True, showfliers=False,
                            medianprops=dict(color=TEXT, lw=1.5), whiskerprops=dict(color=MUTED),
                            capprops=dict(color=MUTED))
            bp["boxes"][0].set(facecolor=col if j == 0 else "white", edgecolor=col, lw=2,
                               hatch=None if j == 0 else "//")
            pos.append(p); labels.append(f"{lab}\n{k:g}x vol")
    ax.set_xticks(pos, labels, fontsize=8)
    style(ax, f"Cumulative 13-month return on unseen paths ({a.rule} actions)", "cumulative return")
    ax.axhline(0, color="#9c9c9c", lw=0.8)
    fig.text(0.01, 0.01, "Box: 25-75% over paths x trained models; whiskers 1.5 IQR; outliers hidden. Hatched = 1.5x volatility.",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(os.path.join(a.out, "fig_stress_returns.png")); plt.close(fig)

    # Fig B: violating-step rate, deterministic and stochastic rules side by side (shared y axis)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), dpi=160, sharey=True)
    rl_present = [o for o in present if o[0] != "staticlp"]
    vmax = 100 * pm[pm.method != "staticlp"].violating_step_rate.max()
    for ax, rule_ex, name in ((axes[0], False, "deterministic"), (axes[1], True, "stochastic (sampled)")):
        for i, (m, lab, col) in enumerate(rl_present):
            for j, k in enumerate((base, high)):
                v = 100 * pm[(pm.method == m) & (pm.vol_scale == k) & (pm.explore == rule_ex)].violating_step_rate.mean()
                ax.bar(i * 3 + j, v, width=0.8, color=col if j == 0 else "white", edgecolor=col, lw=2,
                       hatch=None if j == 0 else "//")
                ax.text(i * 3 + j, v + vmax * 0.02, f"{v:.2f}%", ha="center", va="bottom", fontsize=8, color=TEXT)
        ax.set_xticks([i * 3 + 0.5 for i in range(len(rl_present))], [o[1] for o in rl_present], fontsize=9)
        style(ax, f"{name} actions", "% of rebalancing steps" if not rule_ex else "")
        ax.set_ylim(0, vmax * 1.15)
    fig.suptitle("Steps violating a constraint (tolerance 1e-3). Solid = 1.0x vol, hatched = 1.5x vol",
                 x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_stress_violations.png")); plt.close(fig)

    # Fig C/D: change from baseline to high vol, one dot per trained model (one measure per chart)
    tp = piv[(piv.explore == ex) | (piv.method == "staticlp")]
    for col_name, fname, title in (
            ("delta_episode_reward", "fig_stress_delta.png", "Change in mean episode reward"),
            ("delta_cum_return_cvar05", "fig_stress_delta_cvar.png", "Change in CVaR 5% of cumulative return")):
        fig, ax = plt.subplots(figsize=(9, 3.8), dpi=160)
        for i, (m, lab, col) in enumerate(present):
            d = tp[tp.method == m].sort_values("train_seed")
            xs = i + np.linspace(-0.15, 0.15, len(d)) if len(d) > 1 else np.array([float(i)])
            ax.scatter(xs, d[col_name].values, s=60, color=col, edgecolor="white", lw=1.5, zorder=3)
            for x_, y_, sd in zip(xs, d[col_name].values, d.train_seed.values):
                if m != "staticlp":
                    ax.annotate(f"s{sd}", (x_, y_), xytext=(0, 8), textcoords="offset points",
                                ha="center", fontsize=8, color=MUTED)
        ax.axhline(0, color="#9c9c9c", lw=0.8)
        ax.set_xticks(range(len(present)), [o[1] for o in present], fontsize=9)
        style(ax, f"{title}: {high:g}x minus {base:g}x volatility", "change")
        fig.text(0.01, 0.01, f"One dot per trained model (s = training seed), {a.rule} actions, 200 paired paths.",
                 fontsize=8, color=MUTED)
        fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(os.path.join(a.out, fname)); plt.close(fig)

    show = main_t[["method", "vol_scale", "action_rule", "n_models", "n_paths", "episode_reward", "cum_return",
                   "cum_return_cvar05", "max_drawdown", "violating_step_rate"]]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(show.round(4).to_string(index=False))
    print("written to", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
