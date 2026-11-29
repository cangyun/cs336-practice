"""Measure whether the model keeps the order straight across its own replies."""

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path

os.environ.setdefault("TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT", "128")

import torch

from dense_llm.data import BilingualCorpus
from scripts.chat_cafe import greedy_replies
from scripts.evaluate_fact_copy_sft import run_novel
from scripts.generate_dense import load_for_generation
from scripts.prepare_grounded_dialogue_sft import check_confirmation, validate_case
from scripts.train_bpe import artifact_hash, records
from scripts.train_dense import evaluate, read_config


DECODING = {"max_new_tokens": 84, "batch_size": 4, "length_bucket": 64, "use_kv_cache": True}


def score_modes(model, tok, special, cases, device, modes, *, decoding=DECODING, reply_text=None):
    result = {}
    for mode in modes:
        if mode not in ("rollout", "teacher"):
            raise ValueError("Use model history or reference history")
        histories = [[{"role": "system", "text": case["system"]}] for case in cases]
        stats = defaultdict(Counter)
        rows = [[] for _ in cases]
        for number in range(len(cases[0]["turns"])):
            indices, prompts = [], []
            for i, (history, case) in enumerate(zip(histories, cases, strict=True)):
                turn = case["turns"][number]
                history.append({"role": "user", "text": turn["user"]})
                if mode == "teacher" and (not number or turn["order"] is None):
                    history.append({"role": "assistant", "text": turn["assistant"]})
                    continue
                indices.append(i)
                prompts.append(history)
            replies = greedy_replies(model, tok, special, prompts, device=device, **decoding)
            for i, reply in zip(indices, replies, strict=True):
                case = cases[i]
                turn = case["turns"][number]
                histories[i].append({"role": "assistant", "text": turn["assistant"] if mode == "teacher" else reply or "…"})
                if turn["order"] is None:
                    rows[i].append({"turn": number + 1, "task": turn["task"], "user": turn["user"], "reply": reply})
                    continue
                natural = reply if reply_text is None else reply_text(reply)
                passed, fields = check_confirmation(natural, turn["order"], case["menu"])
                row = {"turn": number + 1, "task": turn["task"], "user": turn["user"], "reply": reply,
                       "reference": turn["assistant"], "order": turn["order"], "fields": fields, "passed": passed}
                rows[i].append(row)
                changed = turn["changed"]
                for name in dict.fromkeys(("all", turn["task"], f"turn-{number + 1}", f"scenario/{case['scenario']}")):
                    group = stats[name]
                    group.update(scored=1, passed=int(passed))
                    for item in fields.values():
                        group.update(field_correct=sum(item.values()), field_total=len(item))
                    if turn["task"] == "edit":
                        preserved = [checks for item_name, checks in fields.items() if item_name != changed]
                        group.update(preserve_total=1, preserved=int(all(all(x.values()) for x in preserved)))
        complete = sum(all(row["passed"] for row in conv if "passed" in row) for conv in rows)
        result[mode] = {"conversations": len(cases), "complete": complete, "statistics": dict(stats),
                        "examples": [{"id": case["id"], "scenario": case["scenario"], "menu": case["menu"], "turns": conv}
                                     for case, conv in zip(cases, rows, strict=True)]}
    return result


def evaluation_device(*, limit_memory=True):
    device = torch.device("cuda", torch.cuda.current_device())
    free, total = torch.cuda.mem_get_info(device)
    if free < 4 * (1 << 30):
        raise RuntimeError(f"Evaluation requires 4 GiB free before starting, found {free / (1 << 30):.2f} GiB")
    if limit_memory:
        torch.cuda.set_per_process_memory_fraction(min(0.25, (free - 2 * (1 << 30)) / total), device)
    torch.cuda.reset_peak_memory_stats(device)
    return device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("config", "tokenizer", "data", "old-corpus", "copy-data", "copy-reference", "output",
                 "base-weights", "new-weights"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    data = args.data
    train = json.loads((data / "training.json").read_text(encoding="utf-8"))
    for key, filename in (("test_sha256", "test.jsonl"), ("training_probe_sha256", "training-probe.jsonl")):
        if train[key] != artifact_hash(data / filename):
            raise ValueError(f"Grounded dialogue inputs changed: {filename}")
    cases, fit = (list(records(data / f"{name}.jsonl")) for name in ("test", "training-probe"))
    for case in (*cases, *fit):
        validate_case(case)
    reference = json.loads(args.copy_reference.read_text(encoding="utf-8"))
    baseline = reference["arms"]["copy1250"]
    copy_path = args.copy_data / "novel-facts.jsonl"
    if reference["benchmark"]["novel_sha256"] != artifact_hash(copy_path):
        raise ValueError("Copy retention data does not match the preceding test")
    if baseline["weights_sha256"] != artifact_hash(args.base_weights):
        raise ValueError("The baseline has different copy SFT weights")
    experiment = json.loads((args.new_weights.parent / "manifest.json").read_text(encoding="utf-8"))
    if experiment["init_weights_sha256"] != baseline["weights_sha256"] or experiment["train_sha256"] != train["train_sha256"]:
        raise ValueError("This checkpoint has a different starting model or training data")
    completed = list(records(args.new_weights.parent / "metrics.jsonl"))[-1]
    if completed["event"] != "complete" or completed["step"] != experiment["planned_steps"]:
        raise ValueError("The grounded SFT run did not complete")
    config = read_config(args.config)
    old = BilingualCorpus(args.old_corpus, config, args.tokenizer)
    count = config["data"]["validation_tokens_per_language"] // old.length
    device = evaluation_device()
    report = {"dataset": train, "training": completed, "decoding": DECODING, "arms": {}}
    for label, weights in (("before", args.base_weights), ("after", args.new_weights)):
        print(f"Evaluating {label}: model history", flush=True)
        model, tok, special = load_for_generation(args.config, args.tokenizer, weights, device)
        modes = score_modes(model, tok, special, cases, device, ("rollout",))
        print(f"Evaluating {label}: reference history", flush=True)
        modes.update(score_modes(model, tok, special, cases, device, ("teacher",)))
        if label == "after":
            print("Evaluating after: training examples, fact retention, and language loss", flush=True)
            practice = score_modes(model, tok, special, fit, device, ("teacher",))["teacher"]
            copy, _ = run_novel(model, tok, special, list(records(copy_path)), device, batch_size=4,
                                length_bucket=64, use_kv_cache=True)
            language_ce = evaluate(model, old, count, 2, device, True)
        else:
            practice = None
            copy, language_ce = baseline["novel"], baseline["old_validation_ce"]
        report["arms"][label] = {"weights": str(weights), "modes": modes, "training_probe": practice,
                                 "copy": copy, "old_validation_ce": language_ce}
        print(json.dumps({
            "label": label, "dialogue": {m: {k: val[k] for k in ("complete", "conversations", "statistics")}
                                        for m, val in modes.items()},
            "training_probe": None if practice is None else {"complete": practice["complete"],
                                                              "conversations": practice["conversations"],
                                                              "recap": practice["statistics"]["recap"]},
            "copy": {lang: copy[lang]["exact_pairs"] for lang in ("all", "zh", "en")}, "old_validation_ce": language_ce,
        }, ensure_ascii=False), flush=True)
        del model
    report["peak_cuda_allocated_gib"] = torch.cuda.max_memory_allocated(device) / (1 << 30)
    report["peak_cuda_reserved_gib"] = torch.cuda.max_memory_reserved(device) / (1 << 30)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
