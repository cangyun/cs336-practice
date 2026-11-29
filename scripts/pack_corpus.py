"""Encode a bilingual JSONL corpus into little-endian token streams."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tomllib

import numpy as np

from scripts.train_bpe import artifact_hash, batches, load_tokenizer, records


def pack_stream(engine, jsonl, destination, eos_id, reserved_ids, dtype):
    tokens = documents = 0
    checksum = hashlib.sha256()
    temporary = destination.with_suffix(".u32.part")
    with temporary.open("wb") as output:
        for batch in batches(records(jsonl), 128):
            ids = []
            for encoding in engine.encode_batch(batch, add_special_tokens=False):
                if reserved_ids.intersection(encoding.ids):
                    raise ValueError(f"Plain document in {jsonl} contains a reserved token ID")
                ids.extend(encoding.ids)
                ids.append(eos_id)
            blob = np.asarray(ids, dtype=dtype).tobytes()
            output.write(blob)
            checksum.update(blob)
            tokens += len(ids)
            documents += len(batch)
    temporary.replace(destination)
    return {
        "file": destination.name,
        "documents": documents,
        "tokens": tokens,
        "bytes": tokens * dtype.itemsize,
        "sha256": checksum.hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/tokenizer/corpus"))
    parser.add_argument("--output", type=Path, default=Path("data/packed/pilot"))
    parser.add_argument("--config", type=Path, default=Path("configs/dense_782m.toml"))
    parser.add_argument("--tokenizer", type=Path, default=Path("tokenizer/tokenizer.json"))
    args = parser.parse_args()
    os.environ.setdefault("RAYON_NUM_THREADS", "8")
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    source_path = args.corpus / "sample_manifest.json"
    source = json.loads(source_path.read_text(encoding="utf-8"))
    if {item["language"] for item in source["languages"]} != {"zh", "en"}:
        raise ValueError("A bilingual sample manifest must contain zh and en streams")
    engine = load_tokenizer(args.tokenizer)
    if engine.get_vocab_size() != config["model"]["vocab_size"]:
        raise ValueError("Tokenizer vocabulary does not match the model")
    special_ids = config["tokenizer"]["special_ids"]
    for name, idx in special_ids.items():
        if engine.token_to_id(f"<|{name}|>") != idx:
            raise ValueError(f"Unexpected special token ID for {name}")
    if config["data"]["storage_dtype"] != "uint32_le":
        raise ValueError("Expected the 80,000-token project's uint32 stream format")
    dtype = np.dtype("<u4")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "manifest.json").exists():
        raise FileExistsError(f"Packed corpus already exists at {args.output}")
    streams = {"train": {}, "validation": {}}
    for item in source["languages"]:
        language = item["language"]
        for split, split_streams in streams.items():
            input_path = args.corpus / f"{split}.{language}.jsonl"
            if artifact_hash(input_path) != item[split]["file_sha256"]:
                raise ValueError(f"Input corpus hash changed: {input_path}")
            stream = pack_stream(engine, input_path, args.output / f"{split}.{language}.u32",
                                 special_ids["eos"], set(special_ids.values()), dtype)
            if stream["documents"] != item[split]["documents"]:
                raise ValueError(f"Unexpected document count in {input_path}")
            split_streams[language] = stream
            print(f"{split}/{language}: {stream['documents']:,} docs, {stream['tokens']:,} IDs",
                  flush=True)
    manifest = {
        "tokenizer_sha256": artifact_hash(args.tokenizer),
        "corpus_manifest_sha256": artifact_hash(source_path),
        "vocab_size": engine.get_vocab_size(),
        "dtype": "uint32_le",
        "eos_id": special_ids["eos"],
        "streams": streams,
    }
    temporary = args.output / "manifest.json.part"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output / "manifest.json")


if __name__ == "__main__":
    main()
