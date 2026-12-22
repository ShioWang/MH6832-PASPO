"""Check the three tables and secondary comparisons using saved metrics only."""
import csv
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean, stdev

DATA = Path(__file__).resolve().parents[1] / "data"


def read(name):
    with (DATA / (name + ".csv")).open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def check(value, target):
    if not isclose(float(value), float(target), abs_tol=1e-10, rel_tol=1e-10):
        raise ValueError(f"Calculated {value}, expected {target}")


def group(rows, *fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in fields)].append(row)
    return dict(groups)


def avg(rows, field):
    return mean(float(row[field]) for row in rows)


def tail(rows, field, seed="seed"):
    # Estimate the lower 5% separately for each trained model.
    values = []
    for part in group(rows, seed).values():
        if len(part) % 20:
            raise ValueError("Incomplete tail group")
        values.append(mean(sorted(float(r[field]) for r in part)[:len(part)//20]))
    return mean(values)


def training():
    curves = group(read("training_curves"), "method", "seed")
    summary = read("training_summary")
    check(len(curves), 8)
    check(len(summary), 8)
    for row in summary:
        run = curves[row["method"], row["seed"]]
        check(len(run), 293)
        for i, r in enumerate(run, 1):
            check(r["steps"], i * 512)
        check(avg(run[-20:], "reward"), row["train_return_last20it"])
        check(avg(run[:10], "violating_steps_per_episode"), row["violations_per_ep_first10it"])
        check(avg(run[-20:], "violating_steps_per_episode"), row["violations_per_ep_last20it"])
        check(avg(run[5:], "iteration_seconds"), row["sec_per_iter_512steps"])
    print("Table 1   method, seeds, mean ± SD, first/last breaches, seconds")
    for (method,), runs in group(summary, "method").items():
        rewards = [float(r["train_return_last20it"]) for r in runs]
        print(method, len(runs), f"{mean(rewards):.3f} ± {stdev(rewards):.3f}",
              round(avg(runs, "violations_per_ep_first10it"), 1),
              round(avg(runs, "violations_per_ep_last20it"), 2),
              round(avg(runs, "sec_per_iter_512steps"), 1))


def market():
    records = []
    for file in sorted((DATA / "episodes").glob("eval_*.csv")):
        records.extend(read("episodes/" + file.stem))
    check(len(records), 13200)
    runs = group(records, "method", "vol_scale", "explore")
    check(len(runs), 14)
    print("Table 2 and Section 4.2   method, rule, volatility, mean, tail, breaches, steps")
    for r in read("stress_verified"):
        rule = r["action_rule"]
        rows = runs[r["method"], r["vol"], str(rule == "stochastic")]
        check(len(rows), r["episodes"])
        check(sum(int(z["steps"]) for z in rows), r["total_steps"])
        check(sum(int(z["steps_violating"]) for z in rows), r["violating_steps"])
        check(avg(rows, "cum_return"), r["cum_return"])
        check(avg(rows, "avg_turnover"), r["avg_turnover"])
        check(tail(rows, "cum_return", "train_seed"), r["cum_return_cvar05"])
        print(r["method"], rule, r["vol"], f"{float(r['cum_return']):.2%}",
              f"{float(r['cum_return_cvar05']):.2%}", r["violating_steps"], r["total_steps"])


def extensions():
    replay = group(read("episodes/boundary"), "rule")
    print("Section 4.3   macOS violations per rule")
    for rule, expected in [("original_mode", 23), ("guard_mode", 0)]:
        rows = replay[rule,]
        check(len(rows), 1600)
        count = sum(int(r["violations"]) for r in rows)
        check(count, expected)
        print(rule, count, "in", 13 * len(rows), "decisions")

    groups = group(read("episodes/hybrid"), "vol", "fee_bp", "dynamic_pct")
    check(len(groups), 20)
    print("Table 3   fee (bp), dynamic share (%), mean, tail, one-way turnover")
    for r in read("hybrid_all_groups"):
        rows = groups[r["vol"], r["fee_bp"], r["dynamic_pct"]]
        check(len(rows), 800)
        check(avg(rows, "cum"), r["cum"])
        check(avg(rows, "turnover"), r["turnover"])
        check(tail(rows, "cum"), r["cvar05"])
        if r["vol"] == "1.5" and r["dynamic_pct"] in ("0", "50", "100"):
            print(r["fee_bp"], r["dynamic_pct"], *(f"{float(r[k]):.2%}" for k in ("cum", "cvar05", "turnover")))

    ft = group(read("episodes/finetune"), "vol", "rule", "arm")
    print("Section 5.2   stress tail change in percentage points")
    for r in read("finetune_contrasts"):
        if (r["vol"], r["comparison"], r["metric"]) == ("stress", "risk-plain", "tail"):
            rule = r["rule"]
            risk, plain = (ft["stress", rule, a] for a in ("risk", "plain"))
            check(len(risk), 800)
            check(len(plain), 800)
            change = tail(risk, "cum") - tail(plain, "cum")
            check(change, r["delta"])
            print(rule, f"{100 * change:+.2f}")


if __name__ == "__main__":
    training()
    market()
    extensions()
