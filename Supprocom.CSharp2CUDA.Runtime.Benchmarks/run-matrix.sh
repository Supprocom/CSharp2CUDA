#!/usr/bin/env bash
# Usage: run-matrix.sh [sourcesDir] [headersDir|-] [kernelName|-]   (headers default: Headers/, PatternResearcher's stddef.h)
# Runs each variant cold once, then warm 5 times (alternating the variant order between rounds), each run in a fresh
# process, and prints a summary table. Variants: pr-ptx (PatternResearcher's path), c2c-ptx, c2c-cubin.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DLL="${C2C_BENCH_DLL:-$HERE/bin/Release/net10.0/Supprocom.CSharp2CUDA.Runtime.Benchmarks.dll}"
SOURCES="${1:-$HERE/SampleUnits}"
HEADERS="${2:-$HERE/Headers}"
KERNEL="${3:--}"
CACHE_ROOT="${C2C_BENCH_CACHE_ROOT:-/home/claude/data/csharp2cuda/bench-cache}"
RESULTS="$(mktemp "${TMPDIR:-/tmp}/c2c-bench-XXXXXX.ndjson")"
VARIANTS=(pr-ptx c2c-ptx c2c-cubin)
WARM_ROUNDS=5

run_one() {
  local variant="$1" mode="$2"
  local side="${variant%%-*}" kind="${variant#*-}"
  local args=(--side "$side" --variant "$kind" --mode "$mode" --cache-dir "$CACHE_ROOT/$variant" --sources "$SOURCES")
  [[ "$HEADERS" != "-" ]] && args+=(--headers "$HEADERS")
  [[ "$KERNEL" != "-" ]] && args+=(--kernel "$KERNEL")
  dotnet exec "$DLL" "${args[@]}" | tee -a "$RESULTS"
}

for variant in "${VARIANTS[@]}"; do
  rm -rf "${CACHE_ROOT:?}/$variant"
  mkdir -p "$CACHE_ROOT/$variant"
  run_one "$variant" cold
done

for ((round = 1; round <= WARM_ROUNDS; round++)); do
  if ((round % 2 == 1)); then order=("${VARIANTS[@]}"); else order=(c2c-cubin c2c-ptx pr-ptx); fi
  for variant in "${order[@]}"; do run_one "$variant" warm; done
done

python3 - "$RESULTS" <<'PY'
import json, statistics, sys
rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
groups = {}
for r in rows:
    groups.setdefault((r["side"] + "-" + r["variant"], r["mode"]), []).append(r)
print()
print("%-12s %-5s %2s | %-17s | %-17s | %-17s | %-17s" % ("variant", "mode", "n", "total med/min ms", "compile med/min", "link med/min", "load med/min"))
for (variant, mode), rs in sorted(groups.items(), key=lambda kv: (kv[0][1] != "cold", kv[0][0])):
    cells = []
    for key in ("totalMs", "compileMs", "linkMs", "loadMs"):
        values = [r[key] for r in rs]
        cells.append("%8.1f / %-6.1f" % (statistics.median(values), min(values)))
    print("%-12s %-5s %2d | %s | %s | %s | %s" % (variant, mode, len(rs), *cells))
print()
shas = {}
for r in rows:
    shas.setdefault(r["side"] + "-" + r["variant"], set()).add(r["cubinSha256"])
for variant, values in sorted(shas.items()):
    print("cubin sha256 %-10s %s" % (variant, ",".join(sorted(v[:16] for v in values))))
pr = shas.get("pr-ptx", set()); cp = shas.get("c2c-ptx", set()); cc = shas.get("c2c-cubin", set())
print("pr-ptx vs c2c-ptx linked cubins identical:   %s" % (pr == cp and len(pr) == 1))
print("pr-ptx vs c2c-cubin linked cubins identical: %s" % (pr == cc and len(pr) == 1))
print("all kernels usable: %s" % all(r["kernelUsable"] for r in rows))
print("part sizes (bytes): " + "; ".join("%s=%s" % (v, rs[0]["partSizes"]) for (v, m), rs in sorted(groups.items()) if m == "cold"))
PY
rm -f "$RESULTS"
