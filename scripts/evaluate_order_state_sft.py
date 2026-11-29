"""Compare natural-only and explicit-state SFT on paired edits and four-turn rollouts."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from scripts.evaluate_grounded_dialogue_sft import DECODING, evaluation_device, score_modes

import torch

from dense_llm.data import BilingualCorpus
from scripts.chat_cafe import greedy_replies
from scripts.evaluate_fact_copy_sft import run_novel
from scripts.generate_dense import load_for_generation
from scripts.prepare_grounded_dialogue_sft import check_confirmation
from scripts.prepare_order_state_sft import reply_text, state_correct, with_state
from scripts.train_bpe import artifact_hash, records
from scripts.train_dense import evaluate, read_config


DECODE = {**DECODING, "max_new_tokens": 128}


def pair_score(model, tok, special, pairs, device, *, structured):
    prompts, cases = [], []
    for pair in pairs:
        for original in pair["cases"]:
            case = with_state(original) if structured else original
            first, second = case["turns"][:2]
            prompts.append([
                {"role": "system", "text": case["system"]}, {"role": "user", "text": first["user"]},
                {"role": "assistant", "text": first["assistant"]}, {"role": "user", "text": second["user"]},
            ])
            cases.append(case)
    replies = greedy_replies(model, tok, special, prompts, device=device, **DECODE)
    responses = []
    for case, reply in zip(cases, replies, strict=True):
        first, second = case["turns"][:2]
        correct, fields = check_confirmation(reply_text(reply), second["order"], case["menu"])
        original = {item["name"]: item for item in first["order"]}
        updates = [(item["name"], key) for item in second["order"] for key, value in item.items()
                   if value != original[item["name"]][key]]
        target = second["changed"]
        if case["scenario"] == "cancel":
            changed = correct
        elif updates:
            changed = all(fields[name][key] for name, key in updates)
        else:
            changed = fields[target]["temperature"]
        responses.append({"id": case["id"], "user": second["user"], "order": second["order"], "reply": reply,
                          "fields": fields, "changed_field": changed, "natural_correct": correct,
                          "state_correct": state_correct(reply, second["order"]) if structured else None})
    totals, details = defaultdict(Counter), []
    for i, pair in enumerate(pairs):
        a, b = responses[2 * i:2 * i + 2]
        detail = {"id": pair["id"], "scenario": pair["scenario"], "replies": [a, b],
                  "both_natural": a["natural_correct"] and b["natural_correct"],
                  "both_changed_field": a["changed_field"] and b["changed_field"]}
        if structured:
            detail["both_state"] = a["state_correct"] and b["state_correct"]
            detail["both_state_and_natural"] = detail["both_state"] and detail["both_natural"]
        for label in ("all", pair["scenario"]):
            group = totals[label]
            group.update(pairs=1, branches=2, natural=sum(x["natural_correct"] for x in (a, b)),
                         changed_field=sum(x["changed_field"] for x in (a, b)))
            group.update({key: int(value) for key, value in detail.items() if key.startswith("both_")})
        details.append(detail)
    return {"statistics": dict(totals), "examples": details}


def state_recap(modes):
    return {mode: sum(state_correct(row["turns"][-1]["reply"], row["turns"][-1]["order"])
                      for row in val["examples"]) for mode, val in modes.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/dense_149m.toml"))
    args = parser.parse_args()
    root = args.root
    data, old_data = (root / name for name in ("order-state-sft-data-v1", "grounded-dialogue-sft-data-v1"))
    run, old_run = (root / "runs" / name for name in ("order-state-sft-v1", "grounded-dialogue-sft-v1"))
    output = root / "evaluations/order-state-sft-v1.json"
    if output.exists():
        raise FileExistsError(output)
    manifests = [json.loads((path / "manifest.json").read_text(encoding="utf-8")) for path in (old_run, run)]
    fixed = ("init_weights_sha256", "tokenizer_sha256", "seed", "epochs", "batch_size", "peak_learning_rate",
             "warmup_steps", "training_dialogues", "planned_steps", "replay_fraction", "replay_manifest_sha256",
             "fact_loss_share", "validation_sha256")
    if any(manifests[0][k] != manifests[1][k] for k in fixed):
        raise ValueError("SFT arms have different starting weights or training settings")
    completed = list(records(run / "metrics.jsonl"))[-1]
    if completed["event"] != "complete" or completed["step"] != manifests[1]["planned_steps"]:
        raise ValueError("The order-state run has not completed")
    info = json.loads((data / "training.json").read_text(encoding="utf-8"))
    pairs_path, legacy_path = data / "paired-test.jsonl", old_data / "test.jsonl"
    if (artifact_hash(pairs_path) != info["paired_test_sha256"] or artifact_hash(legacy_path) != info["old_test_sha256"]
            or artifact_hash(data / "train.jsonl") != manifests[1]["train_sha256"]):
        raise ValueError("Benchmark or training inputs changed")
    pairs, legacy = list(records(pairs_path)), list(records(legacy_path))
    old_report = json.loads((root / "evaluations/grounded-dialogue-sft-v1.json").read_text(encoding="utf-8"))
    if old_report["dataset"]["test_sha256"] != info["old_test_sha256"]:
        raise ValueError("Historical rollout report uses a different test set")
    old_eval = old_report["arms"]["after"]
    copy_data = root / "general-sft-copy-data-v2"
    copy_path = copy_data / "novel-facts.jsonl"
    copy_benchmark = json.loads((copy_data / "benchmark.json").read_text(encoding="utf-8"))
    if artifact_hash(copy_path) != copy_benchmark["novel_sha256"]:
        raise ValueError("Fact retention benchmark changed")
    tokenizer = root / "tokenizer-149m-zh75/tokenizer.json"
    config = read_config(args.config)
    corpus = BilingualCorpus(root / "corpus-story-dialogue-149m-zh75", config, tokenizer)
    count = config["data"]["validation_tokens_per_language"] // corpus.length
    device = evaluation_device()
    report = {"data": info, "training": completed, "decode": DECODE, "arms": {}}
    for label, run_dir in (("natural", old_run), ("state", run)):
        structured = label == "state"
        weights = run_dir / "best.pt"
        print(f"Evaluating {label}: 50 paired edits", flush=True)
        model, tok, special = load_for_generation(args.config, tokenizer, weights, device)
        paired = pair_score(model, tok, special, pairs, device, structured=structured)
        if structured:
            print("Evaluating state: four-turn rollout and reference history", flush=True)
            modes = score_modes(model, tok, special, [with_state(case) for case in legacy], device,
                                ("rollout", "teacher"), decoding=DECODE, reply_text=reply_text)
            print("Evaluating state: language loss and fact retention", flush=True)
            ce = evaluate(model, corpus, count, 2, device, True)
            facts, _ = run_novel(model, tok, special, list(records(copy_path)),
                                 device, batch_size=4, length_bucket=64, use_kv_cache=True)
            state_prompt_control = None
        else:
            print("Evaluating natural: shared explicit-state prompt", flush=True)
            state_prompt_control = pair_score(model, tok, special, pairs, device, structured=True)
            modes, ce, facts = old_eval["modes"], old_eval["old_validation_ce"], old_eval["copy"]
        recap = state_recap(modes) if structured else None
        report["arms"][label] = {"weights": str(weights), "paired": paired, "modes": modes, "state_recap": recap,
                                 "old_validation_ce": ce, "copy": facts, "state_prompt_control": state_prompt_control}
        print(json.dumps({"label": label, "paired": paired["statistics"],
                          "state_prompt_control": None if state_prompt_control is None else state_prompt_control["statistics"]["all"],
                          "final_confirmation": {m: v["statistics"]["recap"]["passed"] for m, v in modes.items()},
                          "all_order_turns": {m: v["complete"] for m, v in modes.items()}, "state_recap": recap,
                          "old_validation_ce": ce, "copy_exact_pairs": facts["all"]["exact_pairs"]}, ensure_ascii=False), flush=True)
        del model
    report["peak_cuda_allocated_gib"] = torch.cuda.max_memory_allocated(device) / (1 << 30)
    report["peak_cuda_reserved_gib"] = torch.cuda.max_memory_reserved(device) / (1 << 30)
    temp = output.with_suffix(".json.part")
    with temp.open("x", encoding="utf-8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2)
        out.write("\n")
    temp.replace(output)


if __name__ == "__main__":
    main()
