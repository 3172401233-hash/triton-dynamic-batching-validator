#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

python3 -m compileall -q triton_dynamic_batching_validator tests
python3 -m unittest discover -s tests -v

mkdir -p artifacts
python3 -m triton_dynamic_batching_validator --jobs 120 > artifacts/validation-report.json
python3 - <<'PY'
import json
from pathlib import Path

report_path = Path("artifacts/validation-report.json")
report = json.loads(report_path.read_text(encoding="utf-8"))
if not report.get("ok"):
    raise SystemExit(f"validation report failed: {report_path}")

benchmark = report["metrics"]["benchmark"]
slo = benchmark["slo"]
print(
    "VALIDATION_OK "
    f"checks={len(report['checks'])} "
    f"throughput_ratio={benchmark['throughput_ratio']:.4f} "
    f"queue_p95_ms={slo['resilient_queue_p95_ms']:.3f} "
    f"switch_max_ms={slo['resilient_switch_max_ms']:.3f} "
    f"memory_ok={slo['memory_limits_ok']} "
    f"invariants_ok={slo['invariants_ok']}"
)
PY
