"""Summarise the PASPO / OptLayer / Lagrangian-PPO runs and draw comparison figures.

Usage (from the paspo_windows folder, mh6832-paspo env active):
    python tools\\analyze_results.py                 # reads .logging\\<method>_s<seed>_*\\*\\result.json
    python tools\\analyze_results.py --logdir PATH   # read another log folder
Outputs go to results\\ : summary_table.csv, fig1_learning_curve.png,
fig2_constraint_violations.png, fig3_runtime.png
"""
import argparse, csv, glob, json, os, statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)  # NaN prefix from the moving average

METHODS = [  # fixed order -> fixed colour (validated categorical slots 1-3)
    ("paspo", "PASPO", "#257de0"),
    ("optlayer", "OptLayer PPO", "#f47230"),
    ("lagrange", "Lagrangian PPO", "#00b894"),
]
TEXT, GRID = "#1f1f1f", "#e6e6e6"


def load(logdir):
    runs = {}
    for p in sorted(glob.glob(os.path.join(logdir, "*_s[0-9]_*", "*", "result.json"))):
        tag = os.path.basename(os.path.dirname(os.path.dirname(p)))
        method, seed = tag.split("_")[0], tag.split("_")[1]
        rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        if rows:
            runs.setdefault(method, {})[seed] = rows
    return runs


def smooth(y, k=10):
    y = np.asarray(y, float)
    if len(y) < k:
        return y
    c = np.convolve(y, np.ones(k) / k, mode="valid")
    return np.concatenate([np.full(k - 1, np.nan), c])


def curves(rows, key):
    x = np.array([r["timesteps_total"] for r in rows])
    if key == "reward":
        y = [r["episode_reward_mean"] for r in rows]
    else:
        y = [r["custom_metrics"]["bool_violation_mean"] for r in rows]
    return x, smooth(y)


def style(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=10)
    ax.set_xlabel("environment steps", color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#9c9c9c")
    ax.tick_params(colors="#5c5c5c")


def plot_metric(runs, key, ylabel, title, out):
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=160)
    zero_methods = []
    for m, label, col in METHODS:
        if m not in runs:
            continue
        xs, ys = zip(*(curves(r, key) for r in runs[m].values()))
        n = min(len(x) for x in xs)
        x, Y = xs[0][:n], np.vstack([y[:n] for y in ys])
        mean = np.nanmean(Y, axis=0)
        ax.fill_between(x, np.nanmin(Y, axis=0), np.nanmax(Y, axis=0), color=col, alpha=0.15, lw=0)
        ax.plot(x, mean, color=col, lw=2)
        last = np.where(~np.isnan(mean))[0][-1]
        if key != "reward" and np.nanmax(Y) == 0:
            zero_methods.append(label.split(" ")[0])
            continue
        ax.annotate(f"{label} (n={len(ys)})", (x[last], mean[last]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=TEXT)
    if zero_methods:
        ax.annotate(" & ".join(zero_methods) + ": always 0", (x[-1], 0),
                    xytext=(6, -10), textcoords="offset points", va="center", fontsize=9, color=TEXT)
    style(ax, title, ylabel)
    xmax = max(max(r[-1]["timesteps_total"] for r in rs.values()) for rs in runs.values())
    ticks = np.arange(0, xmax + 1, 25000)
    ax.set_xticks(ticks, [f"{int(t/1000)}k" for t in ticks])
    ax.set_xlim(0, xmax * 1.30)
    ax.spines["bottom"].set_bounds(0, xmax)
    fig.text(0.01, 0.01, "Line: mean over seeds (10-iteration moving average); band: min-max across seeds.",
             fontsize=8, color="#5c5c5c")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logdir", default=".logging")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = load(a.logdir)
    if not runs:
        raise SystemExit(f"no <method>_s<seed>_* runs found in {a.logdir}")

    table = []
    for m, label, _ in METHODS:
        for seed, rows in sorted(runs.get(m, {}).items()):
            ev = [r["evaluation"] for r in rows if "evaluation" in r]
            table.append({
                "method": m, "seed": seed, "steps": rows[-1]["timesteps_total"],
                "train_return_last20it": st.mean(r["episode_reward_mean"] for r in rows[-20:]),
                "eval_return_last5": st.mean(e["episode_reward_mean"] for e in ev[-5:]) if ev else "",
                "violations_per_ep_first10it": st.mean(r["custom_metrics"]["bool_violation_mean"] for r in rows[:10]),
                "violations_per_ep_last20it": st.mean(r["custom_metrics"]["bool_violation_mean"] for r in rows[-20:]),
                "sec_per_iter_512steps": st.mean(r["time_this_iter_s"] for r in rows[5:]),
                "train_hours": rows[-1]["time_total_s"] / 3600,
            })
    with open(os.path.join(a.out, "summary_table.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader(); w.writerows(table)

    print(f"{'method':10s} {'n':>2s} {'train return (last 20 it)':>26s} {'violations/ep (last 20 it)':>27s} {'s / 512 steps':>14s}")
    for m, label, _ in METHODS:
        T = [t for t in table if t["method"] == m]
        if not T:
            continue
        r = [t["train_return_last20it"] for t in T]
        v = [t["violations_per_ep_last20it"] for t in T]
        s = [t["sec_per_iter_512steps"] for t in T]
        sd = st.stdev(r) if len(r) > 1 else 0.0
        print(f"{m:10s} {len(T):2d} {st.mean(r):18.4f} ± {sd:.4f} {st.mean(v):27.3f} {st.mean(s):14.1f}")

    plot_metric(runs, "reward", "episode return (training)",
                "Training return on the financial environment", os.path.join(a.out, "fig1_learning_curve.png"))
    plot_metric(runs, "viol", "constraint violations per episode",
                "Constraint violations during training", os.path.join(a.out, "fig2_constraint_violations.png"))

    fig, ax = plt.subplots(figsize=(8, 2.8), dpi=160)
    names, secs, cols = [], [], []
    for m, label, col in METHODS:
        T = [t for t in table if t["method"] == m]
        if T:
            names.append(label); secs.append(st.mean(t["sec_per_iter_512steps"] for t in T)); cols.append(col)
    y = np.arange(len(names))[::-1]
    ax.barh(y, secs, color=cols, height=0.55)
    for yi, s in zip(y, secs):
        ax.text(s + max(secs) * 0.01, yi, f"{s:.1f} s", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y, names)
    style(ax, "Wall-clock time per training iteration (512 env steps, CPU)", "")
    ax.set_xlabel("seconds per iteration", color=TEXT)
    ax.set_xlim(0, max(secs) * 1.15)
    ax.grid(axis="x", color=GRID, lw=0.8); ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "fig3_runtime.png"))
    plt.close(fig)
    print("figures and summary_table.csv written to", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
