"""Compare 1B and 1.12B checkpoints before and after identical two-stage SFT."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.evaluate_grounded_dialogue_sft import evaluation_device, score_modes

import torch

from dense_llm.data import BilingualCorpus, TokenStream
from scripts.evaluate_fact_copy_sft import run_novel
from scripts.evaluate_order_state_sft import DECODE, pair_score, state_recap
from scripts.generate_dense import load_for_generation
from scripts.prepare_order_state_sft import reply_text, with_state
from scripts.probe_149m_settings import MIXTURES, OLD_CHECKPOINT, OLD_RUN, probe_paths
from scripts.train_bpe import artifact_hash, records
from scripts.train_dense import evaluate, read_config


def verify_sft(previous, current, initial, dataset, tokenizer, replay):
    manifests = [json.loads((p / "manifest.json").read_text(encoding="utf-8")) for p in (previous, current)]
    for settings in manifests:
        settings.setdefault("micro_batch_size", settings["batch_size"])
    keys = set(manifests[0]) | set(manifests[1])
    keys -= {"init_weights", "init_weights_sha256"}
    if any(manifests[0].get(key) != manifests[1].get(key) for key in keys):
        raise ValueError(f"SFT arms have different settings in {current}")
    used = manifests[1]
    expected = {"init_weights_sha256": initial, "train_sha256": dataset / "train.jsonl",
                "validation_sha256": dataset / "validation.jsonl", "tokenizer_sha256": tokenizer,
                "replay_manifest_sha256": replay / "manifest.json"}
    if any(used[k] != artifact_hash(p) for k, p in expected.items()):
        raise ValueError(f"SFT inputs changed in {current}")
    for folder in (previous, current):
        last = list(records(folder / "metrics.jsonl"))[-1]
        if last["event"] != "complete" or last["step"] != used["planned_steps"]:
            raise ValueError(f"Missing complete SFT metrics in {folder}")


def pair_changes(before, after):
    paired = list(zip(before, after, strict=True))
    if any(key_a != key_b for (key_a, _), (key_b, _) in paired):
        raise ValueError("The arms were scored on different cases")
    return {"gains": sum(b and not a for (_, a), (_, b) in paired),
            "losses": sum(a and not b for (_, a), (_, b) in paired)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--mixture", choices=MIXTURES, default="web")
    args = parser.parse_args()
    root = args.root.resolve()
    config_path = Path("configs/dense_149m.toml")
    config = read_config(config_path)
    _, run = probe_paths(root, args.mixture)
    output = run / "evaluation.json"
    if output.exists():
        raise FileExistsError(output)
    old = root / "runs"
    base = old / OLD_RUN / OLD_CHECKPOINT
    last = list(records(run / "pretrain/metrics.jsonl"))[-1]
    if last["event"] != "complete":
        raise ValueError("Probe pretraining must finish before this comparison")
    amount = last["tokens"]
    continued = run / "pretrain" / f"weights-{amount}.pt"
    facts_data, state_data = (root / folder for folder in ("general-sft-copy-data-v2", "order-state-sft-data-v1"))
    tokenizer = root / "tokenizer-149m-zh75/tokenizer.json"
    replay = root / "corpus-story-dialogue-149m-zh75"
    verify_sft(old / "general-sft-copy-v2-1250", run / "facts", continued, facts_data, tokenizer, replay)
    verify_sft(old / "order-state-sft-v1", run / "state", run / "facts/epoch-2.pt", state_data, tokenizer, replay)
    if json.loads((run / "pretrain/run.json").read_text(encoding="utf-8"))["init_weights_sha256"] != artifact_hash(base):
        raise ValueError("Probe pretraining used a different starting checkpoint")
    paired_path = state_data / "paired-test.jsonl"
    old_path = root / "grounded-dialogue-sft-data-v1/test.jsonl"
    state_info = json.loads((state_data / "training.json").read_text(encoding="utf-8"))
    if artifact_hash(paired_path) != state_info["paired_test_sha256"] or artifact_hash(old_path) != state_info["old_test_sha256"]:
        raise ValueError("The order benchmarks changed")
    copy_path = facts_data / "novel-facts.jsonl"
    if artifact_hash(copy_path) != json.loads((facts_data / "benchmark.json").read_text(encoding="utf-8"))["novel_sha256"]:
        raise ValueError("The fact benchmark changed")
    pairs, dialogues, copy_set = list(records(paired_path)), [with_state(c) for c in records(old_path)], list(records(copy_path))
    old_corpus = BilingualCorpus(replay, config, tokenizer)
    validation_root = root / "corpus-149m-replay-1b"
    val_manifest = json.loads((validation_root / "manifest.json").read_text(encoding="utf-8"))
    streams = {}
    for i, (lang, record) in enumerate(val_manifest["fresh_validation"].items()):
        if artifact_hash(validation_root / record["file"]) != record["sha256"]:
            raise ValueError(f"Checksum invalid for {lang} validation")
        streams[lang] = TokenStream(validation_root, record, old_corpus.length, np.random.SeedSequence([42, 3, i]))
    fresh = SimpleNamespace(length=old_corpus.length, streams={"validation": streams})
    count = config["data"]["validation_tokens_per_language"] // old_corpus.length
    device = evaluation_device(limit_memory=False)
    report = {"added_pretraining_tokens": amount, "pretraining_metrics": last, "decoding": DECODE,
              "mixture": args.mixture, "paired_test_sha256": state_info["paired_test_sha256"],
              "dialogue_test_sha256": state_info["old_test_sha256"],
              "arms": {}}
    for label, base_weights, chat_weights in (("control", base, old / "order-state-sft-v1/best.pt"),
                                                ("continued", continued, run / "state/best.pt")):
        print(f"{label}: bilingual base validation", flush=True)
        model, _, _ = load_for_generation(config_path, tokenizer, base_weights, device)
        base_ce = {name: evaluate(model, corpus, count, 2, device, True)
                   for name, corpus in (("original", old_corpus), ("independent", fresh))}
        del model
        model, tok, special = load_for_generation(config_path, tokenizer, chat_weights, device)
        print(f"{label}: paired edits and rollouts", flush=True)
        paired = pair_score(model, tok, special, pairs, device, structured=True)
        modes = score_modes(model, tok, special, dialogues, device, ("rollout", "teacher"),
                            decoding=DECODE, reply_text=reply_text)
        copy, _ = run_novel(model, tok, special, copy_set, device, batch_size=4, length_bucket=64, use_kv_cache=True)
        chat_ce = evaluate(model, old_corpus, count, 2, device, True)
        report["arms"][label] = {"base_weights_sha256": artifact_hash(base_weights),
                                 "chat_weights_sha256": artifact_hash(chat_weights), "base_ce": base_ce,
                                 "chat_ce": chat_ce, "paired": paired, "modes": modes, "copy": copy,
                                 "state_recap": state_recap(modes)}
        print(json.dumps({"arm": label, "base_ce": base_ce, "chat_ce": chat_ce,
                          "paired": paired["statistics"]["all"], "copy_exact_pairs": copy["all"]["exact_pairs"],
                          "rollout_recap": modes["rollout"]["statistics"]["recap"]["passed"]}), flush=True)
        del model
    before, after = (report["arms"][arm] for arm in ("control", "continued"))
    before_pairs = [(x["id"], x["both_natural"]) for x in before["paired"]["examples"]]
    after_pairs = [(x["id"], x["both_natural"]) for x in after["paired"]["examples"]]
    before_recap = [(x["id"], x["turns"][-1]["passed"]) for x in before["modes"]["rollout"]["examples"]]
    after_recap = [(x["id"], x["turns"][-1]["passed"]) for x in after["modes"]["rollout"]["examples"]]
    report["paired_changes"] = pair_changes(before_pairs, after_pairs)
    report["rollout_recap_changes"] = pair_changes(before_recap, after_recap)
    if args.mixture == "story-dialogue":
        _, web_run = probe_paths(root, "web")
        reference_path = web_run / "evaluation.json"
        reference = json.loads(reference_path.read_text(encoding="utf-8"))
        fixed = ("added_pretraining_tokens", "decoding", "paired_test_sha256", "dialogue_test_sha256")
        if (any(reference[k] != report[k] for k in fixed)
                or reference["arms"]["control"]["chat_weights_sha256"] != before["chat_weights_sha256"]
                or reference["arms"]["control"]["base_weights_sha256"] != before["base_weights_sha256"]):
            raise ValueError("The webpage comparison has different controls or tests")
        web_arm = reference["arms"]["continued"]
        web_pairs = [(x["id"], x["both_natural"]) for x in web_arm["paired"]["examples"]]
        web_recap = [(x["id"], x["turns"][-1]["passed"]) for x in web_arm["modes"]["rollout"]["examples"]]
        report["web_reference"] = {"report": str(reference_path), "base_ce": web_arm["base_ce"],
                                   "chat_ce": web_arm["chat_ce"], "paired": web_arm["paired"]["statistics"]["all"],
                                   "rollout_recap_correct": sum(passed for _, passed in web_recap),
                                   "paired_changes": pair_changes(web_pairs, after_pairs),
                                   "rollout_recap_changes": pair_changes(web_recap, after_recap)}
    report["cuda_peak_reserved_gib"] = torch.cuda.max_memory_reserved(device) / (1 << 30)
    temp = output.with_suffix(".json.part")
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(output)


if __name__ == "__main__":
    main()
