"""Recover a deterministic BPE sample from the verified story and dialogue corpus."""

import argparse
import json
import os
from pathlib import Path
import re
import tempfile
import tomllib

import numpy as np

from scripts.train_bpe import artifact_hash, batches, load_tokenizer


DOCUMENT_DTYPE = [("count", "<u4"), ("hash", "V32")]
CAFE_TERMS = re.compile(
    r"咖啡|拿铁|菜单|酒馆|点单|咖啡馆|结账|\b(?:cafe|café|coffee|latte|menu|tavern)\b", re.IGNORECASE
)


def sample_stream(corpus, manifest, engine, split, lang, destination, quota, rng):
    stream = manifest["streams"][split][lang]
    binary = corpus / stream["file"]
    index = binary.with_suffix(".docs")
    if artifact_hash(index) != stream["document_index_sha256"]:
        raise ValueError(f"Document index checksum differs for {index}")
    documents = np.fromfile(index, dtype=DOCUMENT_DTYPE)
    ends = documents["count"].cumsum(dtype=np.int64)
    ids = np.memmap(binary, dtype="<u4", mode="r")
    if len(ends) != stream["documents"] or ends[-1] != len(ids) or (ids[ends - 1] != manifest["eos_id"]).any():
        raise ValueError(f"Invalid document boundaries in {binary}")
    counts = {}
    with destination.open("w", encoding="utf-8", newline="\n") as out:
        for genre in ("story", "dialogue"):
            ranges = []
            for source in manifest["sources"]:
                if (source["language"], source["genre"]) != (lang, genre):
                    continue
                segment = manifest["source_segments"][split][source["id"]]
                a = segment["offset_tokens"]
                b = a + segment["tokens"]
                first = int(np.searchsorted(ends, a, side="right"))
                stop = int(np.searchsorted(ends, b, side="left") + 1)
                if stop - first != segment["documents"]:
                    raise ValueError(f"Incorrect offsets for {source['id']}")
                ranges.append(np.arange(first, stop))
            indices = np.concatenate(ranges)
            rng.shuffle(indices)
            written = utf8_bytes = cafe_docs = 0
            for subset in batches(iter(indices), 256):
                rows = [ids[int(ends[i] - documents["count"][i]):ends[i] - 1].tolist() for i in subset]
                for text in engine.decode_batch(rows, skip_special_tokens=False):
                    out.write(json.dumps(text, ensure_ascii=False) + "\n")
                    written += 1
                    utf8_bytes += len(text.encode("utf-8"))
                    cafe_docs += bool(CAFE_TERMS.search(text))
                    if (split == "train" and utf8_bytes >= quota) or (split == "validation" and written >= quota):
                        break
                if (split == "train" and utf8_bytes >= quota) or (split == "validation" and written >= quota):
                    break
            if (utf8_bytes if split == "train" else written) < quota:
                raise ValueError(f"Insufficient {split}/{lang}/{genre} documents for quota {quota:,}")
            counts[genre] = {"documents": written, "utf8_bytes": utf8_bytes, "cafe_keyword_documents": cafe_docs}
            print(f"{split}/{lang}/{genre}: {written:,} docs and {utf8_bytes:,} UTF-8 bytes", flush=True)
    return {
        key: sum(item[key] for item in counts.values()) for key in ("documents", "utf8_bytes", "cafe_keyword_documents")
    } | {"file_sha256": artifact_hash(destination), "by_genre": counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--source-tokenizer", type=Path, default=Path("tokenizer/tokenizer.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    os.environ.setdefault("RAYON_NUM_THREADS", "8")
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    manifest_path = args.corpus / "manifest.json"
    manifest_hash = artifact_hash(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    receipt = json.loads((args.corpus / "verification.json").read_text(encoding="utf-8"))
    if not receipt["passed"] or receipt["manifest_sha256"] != manifest_hash:
        raise ValueError("The reference corpus has no valid verification receipt")
    if artifact_hash(args.source_tokenizer) != manifest["tokenizer_sha256"]:
        raise ValueError("The reference tokenizer does not match the source corpus")
    engine = load_tokenizer(args.source_tokenizer)
    settings = config["tokenizer"]
    total = settings["training_sample_bytes"]
    zh = round(total * settings["chinese_byte_fraction"])
    seed = config["pretrain"]["seed"]
    rng = np.random.default_rng(seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f"{args.output.name}-building-", dir=args.output.parent))
    languages = []
    for lang, size in (("zh", zh), ("en", total - zh)):
        item = {"language": lang}
        for split, quota in (("train", size // 2), ("validation", 256)):
            item[split] = sample_stream(
                args.corpus, manifest, engine, split, lang, stage / f"{split}.{lang}.jsonl", quota, rng
            )
        languages.append(item)
    result = {
        "seed": seed, "source_manifest_sha256": manifest_hash, "source_packed_corpus": str(args.corpus),
        "source_split_policy": "Train and validation come from the respective verified corpus splits",
        "target_training_utf8_bytes": total, "languages": languages,
    }
    (stage / "sample_manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    stage.rename(args.output)


if __name__ == "__main__":
    main()
