"""Synthesize into a new directory using explicitly supplied source files"""

import argparse
import csv
import shutil
from dataclasses import dataclass
from pathlib import Path

from .. import ROOT
from .pipeline import main as generate


@dataclass(frozen=True)
class SynthesisPaths:
    sources: Path
    original: Path
    output: Path


def synthesize(inputs, output, *, assets=None):
    inputs, output = Path(inputs).resolve(), Path(output).resolve()
    assets = Path(assets).resolve() if assets else ROOT / "data/synthesis"
    sources = inputs / "datasets_for_synthesis"
    originals = [
        p
        for p in inputs.iterdir()
        if p.is_dir() and (p.name == "original" or p.name.startswith("orig_data"))
    ]
    if not sources.is_dir() or len(originals) != 1:
        raise ValueError(
            "Inputs must contain datasets_for_synthesis and exactly one original/orig_data directory"
        )
    for protected in (sources, originals[0], assets, ROOT / "data"):
        if (
            output == protected
            or output.is_relative_to(protected)
            or protected.is_relative_to(output)
        ):
            raise ValueError("Output overlaps preserved inputs")
    if output.exists():
        raise ValueError(
            "Choose a new output directory; synthesis never replaces existing artifacts"
        )
    required = ("authored_descriptions.json", "corpus_corrections.json", "world_templates.json")
    if any(not (assets / name).is_file() for name in required):
        raise ValueError("Missing frozen synthesis assets")
    output.mkdir(parents=True)
    for name in required:
        shutil.copyfile(assets / name, output / name)
    csv.field_size_limit(10_000_000)
    generate(paths=SynthesisPaths(sources, originals[0], output))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    synthesize(args.inputs, args.output)


if __name__ == "__main__":
    main()
