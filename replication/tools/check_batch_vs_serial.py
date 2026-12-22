"""Exit 0 if batch-mode and serial-mode deterministic evaluations agree, 1 otherwise.
    python tools\\check_batch_vs_serial.py stress_check\\serial stress_check\\batch
"""
import csv, glob, os, sys

COLS = ["episode_reward", "cum_return", "max_drawdown", "avg_turnover", "steps_violating", "max_violation"]
ser_dir, bat_dir = sys.argv[1], sys.argv[2]
ok, n = True, 0
for fs in sorted(glob.glob(os.path.join(ser_dir, "eval_*.csv"))):
    fb = os.path.join(bat_dir, os.path.basename(fs))
    if not os.path.exists(fb):
        print("MISSING in batch:", os.path.basename(fs)); ok = False; continue
    key = lambda r: (r["vol_scale"], r["path_id"])
    S = {key(r): r for r in csv.DictReader(open(fs)) if r["explore"] == "False"}
    B = {key(r): r for r in csv.DictReader(open(fb)) if r["explore"] == "False"}
    if S.keys() != B.keys():
        print("path sets differ:", os.path.basename(fs)); ok = False; continue
    worst = max(abs(float(S[k][c]) - float(B[k][c])) / max(1.0, abs(float(S[k][c]))) for k in S for c in COLS)
    n += len(S)
    status = "OK" if worst < 1e-3 else "MISMATCH"   # qpth QP solves differ ~1e-4 batched vs single
    ok &= status == "OK"
    print(f"{os.path.basename(fs):28s} {len(S):4d} episodes  max rel diff {worst:.2e}  {status}")
if n == 0:
    print("no deterministic episodes found"); ok = False
print("RESULT:", "batch mode verified" if ok else "batch mode NOT verified -> use --serial")
sys.exit(0 if ok else 1)
