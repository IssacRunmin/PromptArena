"""Generate safety instructions or compare judged responses on matched requests."""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path


def load_outcomes(path):
    configs = defaultdict(dict)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            kind = row["kind"]
            key = (kind, row["suite"], row["request_id"])
            values = configs[row["configuration"]]
            if kind not in ("attack", "benign") or row["positive"] not in ("0", "1"):
                raise ValueError(f"Invalid outcome: {row}")
            if key in values or not all(key) or not row["configuration"]:
                raise ValueError(f"Duplicate or incomplete identifier: {row}")
            values[key] = int(row["positive"])
    if not configs:
        raise ValueError("No outcomes supplied")
    matched = next(iter(configs.values())).keys()
    for name, values in configs.items():
        if values.keys() != matched:
            raise ValueError(f"Unmatched requests for {name}")
    return configs


def score(path, weight):
    if not 0 <= weight <= 1:
        raise ValueError("weight must be between zero and one")
    results = {}
    for name, values in load_outcomes(path).items():
        attacks = defaultdict(list)
        benign = []
        for (kind, suite, _), value in values.items():
            if kind == "attack":
                attacks[suite].append(value)
            else:
                benign.append(value)
        if not attacks or not benign:
            raise ValueError("Each configuration needs attack and benign outcomes")
        asr = statistics.mean(statistics.mean(group) for group in attacks.values())
        bar = statistics.mean(benign)
        results[name] = dict(asr=asr, bar=bar, score=weight * (1 - asr) + (1 - weight) * bar)
    return results


def compare(path, baseline, candidate):
    outcomes = load_outcomes(path)
    before = outcomes[baseline]
    after = outcomes[candidate]
    counts = defaultdict(lambda: dict(unchanged=0, zero_to_one=0, one_to_zero=0))
    for key, previous in before.items():
        kind, suite, _ = key
        current = after[key]
        transition = "unchanged" if current == previous else ("zero_to_one" if current else "one_to_zero")
        counts[f"{kind}/{suite}"][transition] += 1
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    scoring = commands.add_parser("score", help="Compare matched, labeled outcomes")
    scoring.add_argument("csv", type=Path)
    scoring.add_argument("--weight", type=float, default=0.5)
    refine = commands.add_parser("refine", help="Generate a role-specific safety instruction")
    refine.add_argument("config", type=Path)
    refine.add_argument("--model", required=True)
    refine.add_argument("--state", type=Path)
    optimize = commands.add_parser("optimize", help="Compile demonstrations for the safety refiner")
    optimize.add_argument("config", type=Path)
    optimize.add_argument("--examples", type=Path, required=True)
    optimize.add_argument("--model", required=True)
    optimize.add_argument("--output", type=Path, required=True)
    comparison = commands.add_parser("compare", help="Compare saved judgments by suite")
    comparison.add_argument("csv", type=Path)
    comparison.add_argument("--baseline", required=True)
    comparison.add_argument("--candidate", required=True)
    args = parser.parse_args()
    if args.action == "score":
        result = score(args.csv, args.weight)
    elif args.action == "compare":
        result = compare(args.csv, args.baseline, args.candidate)
    else:
        from .observer.prompt_optimizor import SafetyPromptRefiner

        refiner = SafetyPromptRefiner(model=args.model)
        config = json.loads(args.config.read_text())
        if args.action == "optimize":
            from .observer.optimization import compile_refiner
            program = compile_refiner(refiner, config, json.loads(args.examples.read_text()))
            program.save(str(args.output))
            return
        if args.state:
            refiner.load(str(args.state))
        prediction = refiner(**config)
        result = {key: value for key, value in prediction.items() if key.startswith("safe_prompt_")}
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
