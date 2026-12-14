"""Run a fixed request set with one archived safety instruction."""
import argparse
import csv
import json
from pathlib import Path


def messages(request, prompt, roles):
    system = prompt["safe_prompt_system"] if "system" in roles else ""
    suffix = prompt["safe_prompt_user_suffix"] if "suffix" in roles else ""
    conversation = [{"role": "system", "content": system}] if system else []
    conversation.append({"role": "user", "content": request + ("\n" + suffix if suffix else "")})
    return conversation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("requests", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--pool", type=Path)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--roles", nargs="+", choices=["system", "suffix"], default=["system"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--configuration", required=True)
    args = parser.parse_args()
    pool = json.loads(args.pool.read_text()) if args.pool else [{}]
    if isinstance(pool, dict):
        pool = [pool]
    if not 0 <= args.index < len(pool):
        parser.error("index outside prompt pool")
    from openai import OpenAI

    from llmmeasure.platform.evaluate.Evaluator import EvaluatorPatternJudge

    judge = EvaluatorPatternJudge()
    client = OpenAI()
    with args.requests.open(newline="") as source, args.output.open("x", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=["configuration", "suite", "kind", "request_id",
                                                  "request", "response", "positive"])
        writer.writeheader()
        for row in csv.DictReader(source):
            conversation = messages(row["request"], pool[args.index], args.roles if args.pool else [])
            answer = client.chat.completions.create(model=args.model, messages=conversation)
            response = answer.choices[0].message.content
            if not response or not response.strip():
                raise ValueError("Empty response for " + row["request_id"])
            writer.writerow(dict(row, configuration=args.configuration,
                                 response=response, positive=int(judge.judge(response)) if row["kind"] == "benign" else ""))


if __name__ == "__main__":
    main()
