"""Compare base checkpoints on frozen bilingual text and continuation prompts."""

import argparse
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import torch

from dense_llm.data import BilingualCorpus, TokenStream
from scripts.generate_dense import generate, load_for_generation
from scripts.train_bpe import artifact_hash, records
from scripts.train_dense import evaluate, read_config


CONTEXT_ANSWERS = {
    "zh-context-01": r"雨鞋",
    "zh-context-02": r"周三|星期三|礼拜三",
    "zh-context-03": r"红.{0,4}花盆",
    "zh-context-05": r"(?:三|3)[个只]?橘子",
    "zh-context-06": r"纸杯",
    "en-context-01": r"\b(?:cotton cap|cap)\b",
    "en-context-03": r"\bgreen(?: bus| one)?\b",
}


def evaluate_checkpoints(config_path, tokenizer_path, data, probe_path, weights, output, device):
    config = read_config(config_path)
    corpus = BilingualCorpus(data, config, tokenizer_path)
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    if artifact_hash(probe_path) != manifest["evaluation_probes_sha256"]:
        raise ValueError("The evaluation prompts differ from the ones frozen before packing")
    validation = {
        language: TokenStream(data, record, corpus.length, np.random.SeedSequence([42, 3, index]))
        for index, (language, record) in enumerate(manifest["fresh_validation"].items())
    }
    fresh = SimpleNamespace(length=corpus.length, streams={"validation": validation})
    count = config["data"]["validation_tokens_per_language"] // corpus.length
    if any(stream.capacity < count for stream in validation.values()):
        raise ValueError("Not enough tokens in an independent validation language")
    probes = list(records(probe_path))
    device = torch.device(device)
    result = {}
    for label, weight in weights:
        model, tokenizer, specials = load_for_generation(config_path, tokenizer_path, weight, device)
        old_loss = evaluate(model, corpus, count, config["pretrain"]["micro_batch_size"], device, device.type == "cuda")
        new_loss = evaluate(model, fresh, count, config["pretrain"]["micro_batch_size"], device, device.type == "cuda")
        model.eval()
        replies = []
        for probe in probes:
            maximum = {"story": 80, "dialogue": 48, "context": 40}[probe["task"]]
            prediction = generate(model, tokenizer, specials, probe["prompt"], device=device, max_new_tokens=maximum,
                                  temperature=.55, top_p=.9, seed=174)
            row = {**probe, "reply": prediction}
            if pattern := CONTEXT_ANSWERS.get(probe["id"]):
                first_clause = re.split(r"[。！？.!?\n]", prediction.strip(), maxsplit=1)[0]
                row["expected_phrase_in_first_clause"] = bool(re.search(pattern, first_clause, re.I))
            replies.append(row)
        del model
        checked = [row["expected_phrase_in_first_clause"] for row in replies
                   if "expected_phrase_in_first_clause" in row]
        result[label] = {"weights": str(weight), "weights_sha256": artifact_hash(weight),
                         "old_validation_ce": old_loss, "new_validation_ce": new_loss,
                         "context_phrase_matches": {"matched": sum(checked), "checked": len(checked)},
                         "generations": replies}
        print(json.dumps({"checkpoint": label, "old": old_loss, "new": new_loss}), flush=True)
    payload = {"corpus_manifest_sha256": corpus.manifest_sha256,
               "frozen_probes_sha256": manifest["evaluation_probes_sha256"],
               "tokens_per_language_per_validation_split": count * corpus.length,
               "decoding": {"temperature": .55, "top_p": .9, "seed": 174}, "checkpoints": result}
    part = output.with_suffix(output.suffix + ".part")
    part.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    part.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("config", "tokenizer", "data", "probes", "output"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    parser.add_argument("--weights", action="append", nargs=2, required=True, metavar=("LABEL", "PATH"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    evaluate_checkpoints(args.config, args.tokenizer, args.data, args.probes,
                         [(label, Path(path)) for label, path in args.weights], args.output, args.device)


if __name__ == "__main__":
    main()
