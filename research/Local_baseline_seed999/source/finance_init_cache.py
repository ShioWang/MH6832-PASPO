"""Cache the deterministic upstream debiasing calculation, without approximating it."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cached_uniform_params(A, b, n_dim, dist="beta", n_points=10000):
    import numpy as np
    import scipy
    from utils.uniform_init import uniform_params

    digest = hashlib.sha256()
    for array in (A, b):
        digest.update(str((array.dtype.str, array.shape)).encode())
        digest.update(array.tobytes())
    digest.update(json.dumps([n_dim, dist, n_points, np.__version__, scipy.__version__]).encode())
    for name in ("uniform_init.py", "lp_solver.py", "lp_sub_proc.py"):
        digest.update((ROOT / "src/utils" / name).read_bytes())
    directory = ROOT / ".cache" / "debiasing"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{digest.hexdigest()}.json"
    if target.exists():
        data = json.loads(target.read_text())
        params = data["params"]
        if len(params) != n_dim - 1 or not np.isfinite(params).all():
            raise ValueError(f"Invalid initialization cache: {target}")
        print(f"Debiasing cache hit: {target.name} ({n_points} samples)", flush=True)
        return [tuple(p) for p in params]
    print(f"Computing original debiasing: {n_points} samples (cache miss)", flush=True)
    params = uniform_params(A, b, n_dim, dist, n_points)
    data = {"params": [[float(x) for x in p] for p in params], "samples": n_points,
            "source": "original uniform_params; unchanged fixed RNG seed 1"}
    temporary = target.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, allow_nan=False))
    temporary.replace(target)
    return params
