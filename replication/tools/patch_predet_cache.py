"""Patch financial_markets_env.py so the 8 MB predetermined-trajectory CSV is parsed
once per process instead of once per environment instance (~21 s saved per env).
Run from anywhere inside the mh6832-paspo env:  python patch_predet_cache.py
Creates a .paspo-backup copy first; refuses to run twice."""
import shutil
from pathlib import Path
import financial_markets_gym.envs.financial_markets_env as m

p = Path(m.__file__)
s = p.read_text(encoding="utf-8")
assert "_PREDET_CACHE" not in s, "already patched"

old = (
    '            with importlib.resources.open_binary("financial_markets_gym.envs.models", file_name) as file:\n'
    '                # data_out = pd.read_csv(fo, compression="gzip")\n'
    "                np_array = np.genfromtxt(file, delimiter=',', skip_header=1)\n"
)
new = (
    "            if file_name not in _PREDET_CACHE:  # parse the CSV only once per process\n"
    '                with importlib.resources.open_binary("financial_markets_gym.envs.models", file_name) as file:\n'
    "                    _PREDET_CACHE[file_name] = np.genfromtxt(file, delimiter=',', skip_header=1)\n"
    "            np_array = _PREDET_CACHE[file_name].copy()\n"
)
anchor = "class FinancialMarketsEnv"
assert s.count(old) == 1, "expected CSV-loading block not found exactly once"
assert s.count(anchor) == 1, "class anchor not found exactly once"

bak = p.with_name(p.name + ".paspo-backup")
assert not bak.exists(), f"backup already exists: {bak}"
shutil.copy2(p, bak)
s = s.replace(old, new).replace(anchor, "_PREDET_CACHE = {}\n\n\n" + anchor, 1)
p.write_text(s, encoding="utf-8")
print("Patched:", p)
print("Backup: ", bak)
