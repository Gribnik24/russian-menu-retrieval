"""UTF-8 artifacts and explicit, non-overwriting output directories"""

import json
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path):
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def queries_from_scenarios(scenarios):
    """Keep the scenario and formulation order used in the query vector matrices"""
    return [
        {**query, "scenario_id": scenario["scenario_id"]}
        for scenario in scenarios
        for query in scenario["queries"]
    ]


def write_new_json(path, value):
    """Identical reruns are accepted; different files are never overwritten"""
    path = Path(path)
    raw = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Output exists with different content: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(raw)
