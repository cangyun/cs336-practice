"""Compare cafe SFT arms on the frozen prompts and held-out cafe conversations."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

import torch

from scripts.chat_cafe import reply
from scripts.generate_dense import load_for_generation
from scripts.prepare_cafe_sft import SYSTEM
from scripts.train_bpe import records


ORIGINAL_CHECKS = {
    "order_change": (("热", "拿铁", "燕麦奶", "无糖"), ("冰拿铁", "冰燕麦拿铁", "少糖")),
    "cancel_total": (("热可可", "18元"), ("一杯桂花拿铁", "40元", "22元")),
    "menu_limit": (("桂花茶",), ("推荐冰美式", "推荐热可可")),
    "seat_memory": (("卡座",), ("去窗边", "坐窗边")),
}


def convert_prompt(prompt):
    setup, turns = [], []
    for line in prompt.splitlines():
        match = re.fullmatch(r"([甲乙])[:：]\s*(.*)", line.strip())
        if match is None:
            if line.strip():
                setup.append(line.strip())
        elif match[2]:
            turns.append({"role": "user" if match[1] == "甲" else "assistant", "text": match[2]})
    system = "\n".join([SYSTEM, *setup])
    return [{"role": "system", "text": system}, *turns]


def original_cases(path):
    for row in records(path):
        if (row["snapshot"] != "weights-327680000.pt" or row["id"] not in ORIGINAL_CHECKS or
                row["temperature"] != .7):
            continue
        required, forbidden = ORIGINAL_CHECKS[row["id"]]
        yield {
            "id": row["id"], "task": row["id"], "suite": "original", "messages": convert_prompt(row["prompt"]),
            "temperature": row["temperature"], "seed": row["seed"], "max_new_tokens": row["max_new_tokens"],
            "required": required, "forbidden": forbidden,
        }


def heldout_cases(path):
    for row in records(path):
        yield {
            **row, "suite": "heldout", "messages": row["messages"][:-1], "reference": row["messages"][-1]["text"],
            "temperature": 0.0, "seed": 42, "max_new_tokens": 64,
        }


def correct(response, required, forbidden):
    if not required:
        return None
    collapsed = re.sub(r"\s+", "", response)
    collapsed = collapsed.replace("十八元", "18元")
    return all(term in collapsed for term in required) and all(term not in collapsed for term in forbidden)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "tokenizer", "first", "continued", "original", "heldout", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    cases = [*original_cases(args.original), *heldout_cases(args.heldout)]
    if sum(row["suite"] == "original" for row in cases) != 16:
        raise ValueError("Expected the four frozen prompts with four sampling seeds each")
    summary = {}
    with args.output.open("x", encoding="utf-8", newline="\n") as out:
        for name, weight in (("first", args.first), ("continued", args.continued)):
            model, tokenizer, special = load_for_generation(args.config, args.tokenizer, weight, device)
            counts = defaultdict(lambda: [0, 0])
            for case in cases:
                response = reply(model, tokenizer, special, case["messages"], device=device,
                                 temperature=case["temperature"], seed=case["seed"],
                                 max_new_tokens=case["max_new_tokens"])
                passed = correct(response, case["required"], case["forbidden"])
                if passed is not None:
                    for field in (case["suite"], f"{case['suite']}/{case['task']}"):
                        counts[field][0] += int(passed)
                        counts[field][1] += 1
                out.write(json.dumps({**case, "arm": name, "response": response, "passed": passed},
                                     ensure_ascii=False) + "\n")
            out.flush()
            summary[name] = dict(counts)
            del model
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
