"""Check final stream hashes, quotas, document boundaries, and holdout separation."""

import argparse
import hashlib
import json
from pathlib import Path
import tomllib

import numpy as np

from dense_llm.data import BilingualCorpus
from scripts.prepare_pretraining_corpus import EvaluationOverlap, atomic_json, canonical, digest
from scripts.train_bpe import artifact_hash, load_tokenizer, records


def check_stream(path, record, vocabulary_size, eos_id):
    checksum = hashlib.sha256()
    eos_count = 0
    with path.open("rb") as file:
        while chunk := file.read(16 * 2**20):
            checksum.update(chunk)
            ids = np.frombuffer(chunk, dtype="<u4")
            if ids.max() >= vocabulary_size or ((ids < 8) & (ids != eos_id)).any():
                raise ValueError(f"Out-of-range or unexpected control IDs in {path}")
            eos_count += int(np.count_nonzero(ids == eos_id))
    if checksum.hexdigest() != record["sha256"] or path.stat().st_size != record["tokens"] * 4:
        raise ValueError(f"Stream byte count or SHA-256 failed: {path}")
    if eos_count != record["documents"]:
        raise ValueError(f"EOS count does not match the document count in {path}")


def check_documents(binary, record, seen, overlap, engine, eos_id):
    path = binary.with_suffix(".docs")
    if artifact_hash(path) != record["document_index_sha256"]:
        raise ValueError(f"Document index SHA-256 failed: {path}")
    index = np.fromfile(path, dtype=[("count", "<u4"), ("hash", "V32")])
    if len(index) != record["documents"] or (index["count"] == 0).any():
        raise ValueError(f"Invalid document index entries: {path}")
    for entry in index["hash"]:
        key = entry.tobytes()
        if key in seen:
            raise ValueError(f"Exact train duplicate or validation overlap in {path}")
        seen.add(key)
    ends = index["count"].cumsum(dtype=np.int64)
    ids = np.memmap(binary, dtype="<u4", mode="r")
    if int(ends[-1]) != len(ids) or (ids[ends - 1] != eos_id).any():
        raise ValueError(f"Document boundaries do not match EOS positions in {binary}")
    chosen = np.random.default_rng(42).choice(len(index), min(len(index), 128), replace=False)
    for row in chosen:
        start = int(ends[row] - index["count"][row])
        text = canonical(engine.decode(ids[start:ends[row] - 1].tolist(), skip_special_tokens=False))
        key = digest(text)
        if key != index["hash"][row].tobytes() or overlap.matches(text, key):
            raise ValueError(f"Round-trip or near-holdout check failed in {binary}")
    return len(chosen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/dense_782m.toml"))
    parser.add_argument("--tokenizer", type=Path, default=Path("tokenizer/tokenizer.json"))
    parser.add_argument("--pilot", type=Path, default=Path("data/tokenizer/corpus"))
    args = parser.parse_args()
    manifest_path = args.data / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    corpus = BilingualCorpus(args.data, config, args.tokenizer)
    required = manifest["required_targets_by_language"]
    corpus.require_training_sequences(sum(required.values()) // corpus.length)
    heldout_targets = manifest["required_validation_targets_per_language"]
    if any(stream.capacity * corpus.length < heldout_targets
           for stream in corpus.streams["validation"].values()):
        raise ValueError("Validation target quota was not met")

    stage = args.data.parent / f"{args.data.name}-staging"
    validation = manifest["validation_provenance"]
    heldout_text = []
    for lang, item in validation["streams"].items():
        path = stage / item["file"]
        if artifact_hash(path) != item["text_sha256"]:
            raise ValueError(f"Holdout text hash changed for {lang}")
        heldout_text.extend(records(path))
    seen = {digest(canonical(text)) for text in heldout_text}
    if len(seen) != len(heldout_text):
        raise ValueError("The holdout contains an exact duplicate")
    overlap = EvaluationOverlap(heldout_text)
    prior_checked = 0
    for split in ("train", "validation"):
        for lang in ("zh", "en"):
            for text in records(args.pilot / f"{split}.{lang}.jsonl"):
                normalized = canonical(text)
                if overlap.matches(normalized, digest(normalized)):
                    raise ValueError("Holdout overlaps with the preceding tokenizer or pilot sample")
                prior_checked += 1
    heldout_paths = {(item["language"], item["path"]) for item in validation["sources"]}
    for source in manifest["training_provenance"].values():
        for part in source["parts"]:
            job = part["job"]
            if (job["language"], job.get("path")) in heldout_paths:
                raise ValueError("A reserved validation shard entered the training pipeline")

    engine = load_tokenizer(args.tokenizer)
    sampled = 0
    for split, streams in manifest["streams"].items():
        for lang, record in streams.items():
            binary = args.data / record["file"]
            check_stream(binary, record, manifest["vocab_size"], manifest["eos_id"])
            if split == "train":
                sampled += check_documents(binary, record, seen, overlap, engine, manifest["eos_id"])
            print(f"Verified {split}/{lang}: {record['tokens']:,} IDs", flush=True)
    receipt = {
        "manifest_sha256": artifact_hash(manifest_path),
        "training_targets_ready": required,
        "validation_targets_per_language": heldout_targets,
        "checked_validation_documents": len(heldout_text),
        "checked_prior_documents": prior_checked,
        "checked_training_documents_by_exact_hash": len(seen) - len(heldout_text),
        "training_documents_sampled_for_roundtrip_and_anchor_check": sampled,
        "files_with_verified_stream_hashes": 4,
        "passed": True,
    }
    atomic_json(args.data / "verification.json", receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
