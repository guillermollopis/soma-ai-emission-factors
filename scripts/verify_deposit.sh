#!/usr/bin/env bash
# Re-runs the public checks on the SAEF deposit and prints a results table.
# Usage: bash scripts/verify_deposit.sh                  (downloads the Zenodo deposit)
#        bash scripts/verify_deposit.sh --deposit DIR    (uses a local copy of the deposit)
# Env:   SAEF_ZENODO_RECORD (default 24653736 = SAEF v3.6.0), PYTHON (default python3)
# Needs: python3 (3.9+) with pytest, sha256sum. Network only for the download.
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python3}"
RECORD="${SAEF_ZENODO_RECORD:-24653736}"
SRC=""
while [ $# -gt 0 ]; do
  case "$1" in
    --deposit) SRC="$(cd "$2" && pwd)"; shift 2;;
    --record) RECORD="$2"; shift 2;;
    *) echo "unknown argument: $1" >&2; exit 2;;
  esac
done

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
PRISTINE="$WORK/deposit"
SCRATCH="$WORK/scratch"
LOGS="$WORK/logs"
mkdir -p "$PRISTINE" "$LOGS"
export PYTHONDONTWRITEBYTECODE=1

FETCH_NOTE=""
if [ -z "$SRC" ]; then
  t0=$(date +%s)
  "$PY" -I - "$RECORD" "$PRISTINE" <<'PYEOF' > "$LOGS/fetch.log" 2>&1 || { cat "$LOGS/fetch.log"; echo "download failed" >&2; exit 2; }
import hashlib, json, sys, time, urllib.request, zipfile
from pathlib import Path
record, dest = sys.argv[1], Path(sys.argv[2])
api = f"https://zenodo.org/api/records/{record}"
for attempt in range(4):
    try:
        with urllib.request.urlopen(api, timeout=60) as r:
            meta = json.load(r)
        break
    except OSError:
        if attempt == 3: raise
        time.sleep(5 * (attempt + 1))
files = meta["files"]
total = bad = 0
for f in files:
    url = f["links"]["self"]
    algo, want = f["checksum"].split(":")
    h = hashlib.new(algo)
    out = dest / f["key"]
    for attempt in range(4):
        h = hashlib.new(algo)
        try:
            with urllib.request.urlopen(url, timeout=300) as r, open(out, "wb") as fh:
                while chunk := r.read(1 << 20):
                    h.update(chunk); fh.write(chunk)
            break
        except OSError:
            if attempt == 3: raise
            time.sleep(5 * (attempt + 1))
    total += out.stat().st_size
    ok = h.hexdigest() == want
    bad += not ok
    print(f"{'OK' if ok else 'FAILED'}: {f['key']} ({algo})")
with zipfile.ZipFile(dest / "v4_inputs.zip") as z:
    z.extractall(dest)
print(f"doi {meta['doi']}  files {len(files)}  bytes {total}  checksum failures {bad}")
sys.exit(1 if bad else 0)
PYEOF
  FETCH_NOTE="Zenodo record $RECORD, $(( $(date +%s) - t0 )) s download"
  cp "$LOGS/fetch.log" "$LOGS/A14.log"
  A14_MODE=zenodo
else
  cp -r "$SRC"/. "$PRISTINE"/
  rm -rf "$PRISTINE/__pycache__" "$PRISTINE/.git"
  FETCH_NOTE="local deposit $SRC"
  A14_MODE=local
fi
mkdir -p "$SCRATCH" && cp -r "$PRISTINE"/. "$SCRATCH"/

ROWS=()
FAILS=0
addrow() { ROWS+=("| $1 | $2 | $3 | $4 |"); [ "$3" = "FAIL" ] && FAILS=$((FAILS+1)); return 0; }

# A14 file integrity
if [ "$A14_MODE" = zenodo ]; then
  n=$(grep -c '^OK' "$LOGS/A14.log"); b=$(grep -c '^FAILED' "$LOGS/A14.log")
  [ "$b" = 0 ] && addrow A14 "Every downloaded file matches the checksum Zenodo records for it (the files are the ones published under the DOI)" PASS "$n files OK" || addrow A14 "Every downloaded file matches the checksum Zenodo records for it (the files are the ones published under the DOI)" FAIL "$b mismatches"
elif [ -f "$PRISTINE/SHA256SUMS" ]; then
  if ( cd "$PRISTINE" && sha256sum -c SHA256SUMS ) > "$LOGS/A14.log" 2>&1; then
    addrow A14 "Every file equals the hashed release manifest (SHA256SUMS)" PASS "$(grep -c ': OK$' "$LOGS/A14.log") files OK"
  else
    tail -10 "$LOGS/A14.log"; addrow A14 "Every file equals the hashed release manifest (SHA256SUMS)" FAIL "$(grep -vc ': OK$' "$LOGS/A14.log") not OK"
  fi
else
  addrow A14 "Every file equals the hashed release manifest (SHA256SUMS)" SKIP "no SHA256SUMS in this folder"
fi

runrow() {
  local id="$1" claim="$2" dir="$3" rx="$4"; shift 4
  local log="$LOGS/$id.log" res="PASS" count="-"
  ( cd "$dir" && "$@" ) > "$log" 2>&1 || res="FAIL"
  local m; m=$(sed -nE "s/$rx/\1/p" "$log" | tail -1)
  [ -n "$m" ] && count="$m"
  [ "$res" = "FAIL" ] && { echo "---- $id output (tail) ----"; tail -25 "$log"; }
  addrow "$id" "$claim" "$res" "$count"
}

runrow A1 "The generator's own sanity checks pass (known values, idle/utilisation identity, 408 back-compat cells, water inputs for 17 regions)" "$SCRATCH" '^checks passed: .*proxies ([0-9]+) cells.*$' "$PY" recompute_v3_lifecycle.py
runrow A2 "Every detailed and lookup table is consistent with the factor file" "$SCRATCH" '^.*checks passed: ([0-9]+).*$' "$PY" build_detailed.py
runrow A3 "The modality factors can be rebuilt from their declared sources" "$SCRATCH" '^modality_factors.csv: ([0-9]+) rows.*$' "$PY" build_modality_factors.py

# A4 rebuilt vs published
a4() {
  local bad=0 n=0 f
  for f in factors_v3_lifecycle.csv model_factors.csv grid_intensity_all.csv cloud_region_factors.csv token_basis_constants.csv modality_factors.csv region_grid_crosswalk.csv region_water_factors.csv reserved_capacity_factors.csv; do
    if cmp -s "$SCRATCH/$f" "$PRISTINE/$f"; then echo "same $f"; n=$((n+1)); else echo "DIFF $f"; bad=$((bad+1)); fi
  done
  "$PY" -I - "$SCRATCH/numbers_v3_lifecycle.json" "$PRISTINE/numbers_v3_lifecycle.json" <<'PYEOF'
import json, math, sys
a, b = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:3])
worst = 0.0; keys = 0; bad = []
def walk(x, y, path):
    global worst, keys
    if isinstance(x, dict) and isinstance(y, dict):
        if x.keys() != y.keys(): bad.append(path + " keys"); return
        for k in x: walk(x[k], y[k], path + "/" + k)
    elif isinstance(x, list) and isinstance(y, list):
        if len(x) != len(y): bad.append(path + " len"); return
        for i, (p, q) in enumerate(zip(x, y)): walk(p, q, f"{path}[{i}]")
    elif isinstance(x, float) and isinstance(y, float) and not isinstance(x, bool):
        keys += 1
        d = abs(x - y) / max(abs(x), abs(y), 1e-300)
        worst = max(worst, d)
        if d > 1e-12: bad.append(path)
    else:
        keys += 1
        if x != y: bad.append(path)
walk(a, b, "")
print(f"numbers_v3_lifecycle.json: {keys} values compared, max relative difference {worst:.1e}, {len(bad)} outside 1e-12")
sys.exit(1 if bad else 0)
PYEOF
  [ $? -eq 0 ] || bad=$((bad+1))
  echo "factor CSVs byte-identical: $n of 9"
  [ $bad -eq 0 ]
}
a4 > "$LOGS/A4.log" 2>&1 && r4=PASS || { r4=FAIL; cat "$LOGS/A4.log"; }
addrow A4 "Rebuilding the tables from the scripts gives the published files: 9 factor CSVs byte-identical, numbers JSON equal to 1e-12" "$r4" "$(sed -nE 's/^factor CSVs byte-identical: (.*)$/\1 CSVs identical/p' "$LOGS/A4.log")"

runrow A5 "The reference calculator's internal self-test passes (it reads only the published CSVs)" "$PRISTINE" '^selftest: ([0-9]+) checks passed, 0 failed.*$' "$PY" ai_inference_emissions.py --selftest
runrow A6 "Third-party-style scenarios, cloud identifiers and worked examples reproduce from the deposited files only" "$PRISTINE" '^RESULT: ([0-9]+) checks passed, 0 failed.*$' "$PY" tests_end_to_end.py
if grep -q 'SKIPPED' "$LOGS/A6.log"; then
  echo "NOTE A6 skipped part (expected, third-party raw file is not redistributed):"; grep 'SKIPPED' "$LOGS/A6.log"
  addrow "A6 (skipped part)" "OpenRouter top-150 coverage check: skipped, the raw OpenRouter file is not redistributed (open item, see VERIFICATION.md)" SKIPPED "1 block"
fi

a10() {
  local f bad=0 n=0
  for f in "$REPO"/*.csv; do
    b=$(basename "$f")
    [ -f "$PRISTINE/$b" ] || continue
    if diff -q <(tr -d '\r' < "$f") <(tr -d '\r' < "$PRISTINE/$b") > /dev/null; then echo "same $b"; n=$((n+1)); else echo "DIFF $b"; bad=$((bad+1)); fi
  done
  echo "csv files equal: $n"
  [ $bad -eq 0 ] && [ $n -gt 0 ]
}
a10 > "$LOGS/A10.log" 2>&1 && r10=PASS || { r10=FAIL; cat "$LOGS/A10.log"; }
addrow A10 "The CSVs in this repository (and the saef package) equal the deposit's CSVs" "$r10" "$(sed -nE 's/^csv files equal: (.*)$/\1 files/p' "$LOGS/A10.log")"

runrow A8 "The saef package's test suite passes, including parity with the deposit calculator" "$REPO" '^([0-9]+) passed.*$' env PYTHONPATH="$REPO/src" SAEF_OFFICIAL_DIR="$SCRATCH" "$PY" -m pytest -q -rA -p no:cacheprovider
if grep -q '^PASSED tests/test_saef.py::test_parity_with_official_calculator' "$LOGS/A8.log"; then :; else
  echo "parity test did not pass or was skipped"
  addrow "A8 (parity)" "Parity test against the deposit calculator ran and passed" FAIL "not run"
fi

echo
{
  echo "## SAEF deposit verification"
  echo
  echo "Source: $FETCH_NOTE. Repo commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)."
  echo
  echo "| Check | What it proves | Result | Count |"
  echo "|---|---|---|---|"
  printf '%s\n' "${ROWS[@]}"
  echo
  echo "Overall: $([ $FAILS -eq 0 ] && echo PASS || echo "FAIL ($FAILS failing)"). All SAEF figures are estimates; see VERIFICATION.md for what this does and does not prove."
} | tee "$WORK/summary.md"
[ -n "${GITHUB_STEP_SUMMARY:-}" ] && cat "$WORK/summary.md" >> "$GITHUB_STEP_SUMMARY"
[ $FAILS -eq 0 ]
