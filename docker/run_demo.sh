#!/bin/bash
# Default demo: authors' Caspar tests, kernel example and one BAL problem (Trafalgar 257, 1.8 MB).
set -u
out=${OUT_DIR:-$(mktemp -d)}
fail=0
(cd /opt/symforce && python3 test/symforce_caspar_codegen_test.py) || fail=1
for t in /opt/caspar_tests/caspar_*_cuda_test; do
  echo "== $(basename "$t")"
  "$t" || fail=1
done
python3 /opt/docker/check_kernel.py || fail=1
if [ -n "${BAL_NPZ:-}" ]; then
  npz=$BAL_NPZ
else
  curl -sSf --retry 3 -o "$out/t.bz2" \
    https://grail.cs.washington.edu/projects/bal/data/trafalgar/problem-257-65132-pre.txt.bz2 || fail=1
  npz=$out/trafalgar_257-65132.npz
  python3 /opt/docker/bal_common.py convert "$out/t.bz2" "$npz" || fail=1
fi
python3 /opt/docker/run_bal.py caspar "$out" 1 "$npz" || fail=1
python3 - "$out" <<'PY' || fail=1
import json
import pathlib
import sys

runs = [json.loads(p.read_text()) for p in pathlib.Path(sys.argv[1]).glob("*.caspar.0.json")]
ok = bool(runs) and all(r["sq_final"] < 0.05 * r["sq_initial"] for r in runs)
sys.exit(0 if ok else 1)
PY
if [ "$fail" = 0 ]; then echo "[demo] RESULT: PASS"; else echo "[demo] RESULT: FAIL"; fi
exit "$fail"
