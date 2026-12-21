"""Validate the structure of the precision-case manifest.

This intentionally does not claim that cases have passed. It only prevents a
test suite from silently losing the reference policy or a validation tier.
"""
from __future__ import annotations

import json
import re
from pathlib import Path


REQUIRED_TIERS = {"kernel", "short_sequence", "end_to_end"}


def main() -> None:
    path = Path(__file__).with_name("precision_cases.json")
    data = json.loads(path.read_text())
    if data.get("reference") != "unmodified-fdtdx":
        raise SystemExit("precision reference must be unmodified-fdtdx")
    policy = path.with_name("check_reference_policy.py")
    if not policy.exists():
        raise SystemExit("missing executable reference-policy guard")
    tiers = data.get("tiers", {})
    if set(tiers) != REQUIRED_TIERS:
        raise SystemExit(f"tiers must be {sorted(REQUIRED_TIERS)}")
    for name in REQUIRED_TIERS:
        if not tiers[name]:
            raise SystemExit(f"tier {name} must contain at least one case")
        if len(tiers[name]) != len(set(tiers[name])):
            raise SystemExit(f"tier {name} contains duplicate case names")
    all_cases = [case for tier in tiers.values() for case in tier]
    if len(all_cases) != len(set(all_cases)):
        raise SystemExit("precision cases must belong to exactly one tier")
    # Kernel and short-sequence entries must correspond to an actual run_case
    # invocation. This prevents conceptual labels from inflating coverage.
    suite = path.with_name("run_precision_suite.sh").read_text()
    executable = set(re.findall(r"^run_case\s+([A-Za-z0-9_]+)\s", suite, re.MULTILINE))
    # C++-generated cases use a dedicated block because their initial state is
    # created outside the Python case generator.  The block names itself with
    # the same manifest identifier before running the CUDA binary.
    executable.update(re.findall(r"^cpp_case_name=([A-Za-z0-9_]+)\s*$", suite, re.MULTILINE))
    required_executable = set(tiers["kernel"]) | set(tiers["short_sequence"])
    missing = sorted(required_executable - executable)
    if missing:
        raise SystemExit(f"executable cases missing from run_precision_suite.sh: {missing}")
    print("precision_manifest_valid=True")
    for name in ("kernel", "short_sequence", "end_to_end"):
        print(f"{name}_cases={len(tiers[name])}")


if __name__ == "__main__":
    main()
