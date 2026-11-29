"""Replay saved generation cases against a new weight snapshot."""

import argparse
import json
from pathlib import Path

import torch

from scripts.generate_dense import generate, load_for_generation
from scripts.train_bpe import records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("config", "tokenizer", "weights", "cases", "output"):
        parser.add_argument(f"--{path}", required=True, type=Path)
    parser.add_argument("--reference-snapshot", required=True, help="Keep only cases from this saved snapshot")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cases = [row for row in records(args.cases) if row["snapshot"] == args.reference_snapshot]
    if not cases:
        raise ValueError(f"No generation cases found for {args.reference_snapshot}")
    device = torch.device(args.device)
    model, tokenizer, special_ids = load_for_generation(args.config, args.tokenizer, args.weights, device)
    with args.output.open("x", encoding="utf-8", newline="\n") as out:
        for case in cases:
            result = generate(
                model, tokenizer, special_ids, case["prompt"], device=device,
                max_new_tokens=case["max_new_tokens"], temperature=case["temperature"],
                top_p=case["top_p"], seed=case["seed"],
            )
            row = {**case, "snapshot": args.weights.name, "output": result}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Replayed {len(cases)} cases in {args.output}", flush=True)


if __name__ == "__main__":
    main()
