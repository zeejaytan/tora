#!/bin/bash
#SBATCH --job-name=env-audit
#SBATCH --partition=sapphire,cascade
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=/data/gpfs/projects/punim2657/TORA/logs/env_audit_%j.out
# Read-only. For each shared Python environment: which installed packages have lost files,
# and when the package folder last changed. Changes nothing; runs on the system python3
# because the environments themselves may be broken.
set -euo pipefail
P=/data/gpfs/projects/punim2657
/usr/bin/python3 - $P/TORA/envs/tora $P/CRAG/.venv $P/MILo/envs/milo <<'PY'
import csv, glob, json, os, sys, time
when = lambda p: time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.stat(p).st_mtime))
print("now", time.strftime("%Y-%m-%d %H:%M:%S %Z"))
for env in sys.argv[1:]:
    print("\n==", env)
    for sp in sorted(glob.glob(env + "/lib/python3.*/site-packages")):
        print("site-packages last changed", when(sp))
        total = lost = 0
        for rec in sorted(glob.glob(sp + "/*.dist-info/RECORD")):
            name = os.path.basename(os.path.dirname(rec))
            with open(rec, newline="", errors="replace") as fh:
                files = [r[0] for r in csv.reader(fh) if r and "__pycache__" not in r[0]]
            gone = [f for f in files if not os.path.exists(os.path.join(sp, f))]
            total += 1
            if gone:
                lost += 1
                print(f"MISSING {name}: {len(gone)} of {len(files)} files, e.g. {gone[:2]}")
        print("packages", total, "with files missing", lost)
        noinfo = [d for d in glob.glob(sp + "/*.dist-info") if not os.path.exists(d + "/RECORD")]
        print("dist-info without RECORD", [os.path.basename(d) for d in noinfo][:40])
        recent = sorted(((os.stat(e.path).st_mtime, e.name) for e in os.scandir(sp)), reverse=True)[:40]
        print("most recently changed entries:")
        for t, n in recent:
            print("  ", time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t)), n)
    for meta in sorted(glob.glob(env + "/conda-meta/*.json")):
        with open(meta) as fh:
            files = json.load(fh).get("files", [])
        gone = [f for f in files if "__pycache__" not in f and not os.path.lexists(os.path.join(env, f))]
        if gone:
            print(f"CONDA MISSING {os.path.basename(meta)}: {len(gone)} of {len(files)}, e.g. {gone[:2]}")
PY
