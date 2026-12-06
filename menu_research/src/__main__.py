"""Run with `python -m menu_research.src verify` from the publication directory"""

import argparse
import json

from . import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "evaluate"))
    args = parser.parse_args()
    if args.command == "verify":
        from .verify import verify

        result = verify(ROOT)
    else:
        from .evaluation import evaluate, load_experiment

        result = evaluate(load_experiment(ROOT))[0]
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
