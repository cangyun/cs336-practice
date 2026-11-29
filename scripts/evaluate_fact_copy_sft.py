"""Compare exact extraction on pairs of facts with withheld answer values."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

import torch

from dense_llm.data import BilingualCorpus
from scripts.chat_cafe import greedy_replies
from scripts.evaluate_general_sft import evaluate_tasks, rank_facts
from scripts.generate_dense import load_for_generation
from scripts.prepare_general_sft import canon
from scripts.train_bpe import artifact_hash, records
from scripts.train_dense import evaluate, read_config


def exact_value(text):
    return canon(text).strip(" 。.!?！？，,；;：:‘’“”\"'「」『』`")


def reverse_evidence_messages(row):
    messages = [m.copy() for m in row["messages"]]
    lines = messages[-1]["text"].splitlines()
    if row["style"] == "records":
        if len(lines) < 3:
            raise ValueError("Expected two evidence lines before the question")
        lines[0], lines[1] = lines[1], lines[0]
    else:
        separator, stop = ("。", "。") if row["language"] == "zh" else (". ", ".")
        first, second = lines[1].removesuffix(stop).split(separator)
        lines[1] = second + separator + first + stop
    messages[-1]["text"] = "\n".join(lines)
    return messages


def new_statistics(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["pair"]].append(row)
    scores = defaultdict(Counter)
    for pair in groups.values():
        if len(pair) != 2 or pair[0]["answer"] != pair[1]["other"] or pair[1]["answer"] != pair[0]["other"]:
            raise ValueError("The counterfactual pair is incomplete")
        lang, kind = pair[0]["language"], pair[0]["kind"]
        for scope in ("all", lang, f"{lang}/{kind}", f"kind/{kind}"):
            scores[scope].update(
                pairs=1, exact_pairs=int(all(row["exact"] for row in pair)),
                ranked_pairs=int(all(row["rank"] for row in pair)),
                answers=2, exact_answers=sum(row["exact"] for row in pair), ranked_answers=sum(row["rank"] for row in pair),
            )
    return {key: dict(counts) for key, counts in scores.items()}


def run_novel(model, tok, special, data, device, *, batch_size=16, length_bucket=1, use_kv_cache=False):
    margins = rank_facts(model, tok, special, data, device, batch_size=batch_size)
    replies = greedy_replies(model, tok, special, [row["messages"] for row in data],
                             device=device, max_new_tokens=24, batch_size=batch_size,
                             length_bucket=length_bucket, use_kv_cache=use_kv_cache)
    rows = [{**row, "reply": reply, "margin": margin, "rank": margin > 0,
             "exact": exact_value(reply) == exact_value(row["answer"])}
            for row, margin, reply in zip(data, margins, replies, strict=True)]
    return new_statistics(rows), rows


def run_fit(model, tok, special, fit, device):
    count = {}
    for lang, rows in fit.items():
        replies = greedy_replies(model, tok, special, [row["messages"][:-1] for row in rows],
                                 device=device, max_new_tokens=24, batch_size=16)
        count[lang] = [sum(exact_value(reply) == exact_value(row["messages"][-1]["text"])
                           for row, reply in zip(rows, replies, strict=True)), len(rows)]
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("config", "tokenizer", "data", "old-corpus", "output"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    parser.add_argument("--weights", action="append", nargs=2, metavar=("LABEL", "PATH"), required=True)
    parser.add_argument("--reference", type=Path, help="Previous fact25 evaluation with the same frozen regression set")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    data = args.data
    manifest = json.loads((data / "benchmark.json").read_text(encoding="utf-8"))
    for key, filename in (("novel_sha256", "novel-facts.jsonl"), ("test_sha256", "test.jsonl")):
        if manifest[key] != artifact_hash(data / filename):
            raise ValueError(f"Frozen set changed: {filename}")
    reference = None
    if args.reference:
        reference = json.loads(args.reference.read_text(encoding="utf-8"))
        if reference["test_sha256"] != manifest["test_sha256"]:
            raise ValueError("The existing baseline does not use the frozen regression set")
    novel = list(records(data / "novel-facts.jsonl"))
    regression = list(records(data / "test.jsonl"))
    train = [row for row in records(data / "train.jsonl") if row["task"] == "fact"]
    rng = random.Random(24839)
    fit = {lang: rng.sample([r for r in train if r["language"] == lang], n) for lang, n in (("zh", 40), ("en", 20))}
    config = read_config(args.config)
    old = BilingualCorpus(args.old_corpus, config, args.tokenizer)
    val_sequences = config["data"]["validation_tokens_per_language"] // old.length
    device = torch.device(args.device)
    report = {"benchmark": manifest, "fit_seed": 24839, "arms": {}}
    for label, raw_weight in args.weights:
        weight = Path(raw_weight)
        model, tokenizer, special = load_for_generation(args.config, args.tokenizer, weight, device)
        novel_stats, novel_predictions = run_novel(model, tokenizer, special, novel, device)
        fit_score = run_fit(model, tokenizer, special, fit, device)
        if label == "old_fact25" and reference is not None:
            rec = reference["arms"]["fact25"]
            if not Path(rec["weights"]).samefile(weight):
                raise ValueError("The old regression scores belong to different weights")
            old_stats, old_rows, old_loss = rec["statistics"], rec["responses"], rec["old_validation_ce"]
        else:
            old_stats, old_rows = evaluate_tasks(model, tokenizer, special, regression, device, 16)
            old_loss = evaluate(model, old, val_sequences, config["pretrain"]["micro_batch_size"],
                                device, device.type == "cuda")
        totals = {"novel": novel_stats, "fit_on_replacement_train": fit_score,
                  "regression": old_stats, "old_validation_ce": old_loss}
        report["arms"][label] = {**totals, "weights": str(weight), "weights_sha256": artifact_hash(weight),
                                 "novel_predictions": novel_predictions, "regression_predictions": old_rows}
        print(json.dumps({"label": label, "novel": novel_stats["all"], "fit": fit_score,
                          "regression": old_stats, "old_validation_ce": old_loss}, ensure_ascii=False), flush=True)
        del model
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
