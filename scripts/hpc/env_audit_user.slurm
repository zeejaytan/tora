#!/bin/bash
#SBATCH --job-name=env-audit-user
#SBATCH --partition=sapphire
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=/data/gpfs/projects/punim2657/TORA/logs/env_audit_user_%j.out
# Read-only. envs/tora has no numpy or yaml of its own, so it was borrowing them from
# somewhere else. Shows the import path, what each interpreter sees, and what is left of
# the personal package folder in the home directory.
set -uo pipefail
P=/data/gpfs/projects/punim2657
echo "now $(date)"; echo "PYTHONPATH=${PYTHONPATH:-} NOUSERSITE=${PYTHONNOUSERSITE:-} USERBASE=${PYTHONUSERBASE:-}"
for py in $P/TORA/envs/tora/bin/python $P/CRAG/.venv/bin/python; do
  echo "== $py"
  "$py" - <<'PY'
import importlib.util as u, os, site, sys
from importlib import metadata as m
print("user site", site.getusersitepackages(), "exists", os.path.isdir(site.getusersitepackages()), "enabled", site.ENABLE_USER_SITE)
print("path", sys.path)
have = {d.metadata["Name"].lower().replace("_", "-") for d in m.distributions() if d.metadata["Name"]}
need = {}
import re
for d in m.distributions():
    for r in d.requires or []:
        if "extra ==" in r: continue
        n = re.match(r"[A-Za-z0-9._-]+", r).group(0).lower().replace("_", "-").replace(".", "-")
        if n not in have: need.setdefault(n, []).append(r + " <- " + d.metadata["Name"])
print("unmet requirements:", len(need))
for n, v in sorted(need.items()): print("  ", n, v[:3])
for n in ("numpy", "yaml", "scipy", "torch", "h5py", "omegaconf"):
    s = u.find_spec(n); print(n, s.origin if s else None)
PY
done
echo "== home package folders"
ls -la --time-style=full-iso ~/.local ~/.local/lib 2>&1 | head -40
for d in ~/.local/lib/python3.*; do
  echo "-- $d"; stat -c '%y %n' "$d" "$d/site-packages" 2>&1
  ls "$d/site-packages" 2>/dev/null | wc -l
  ls -t --time-style=full-iso -l "$d/site-packages" 2>/dev/null | head -12
done
