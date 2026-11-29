"""Prepare the 1B-token milestone with a new, independently held-out corpus."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import closing
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import struct
import tomllib
import unicodedata
from urllib.parse import quote

import ahocorasick
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from scripts.pack_corpus import pack_stream
from scripts.sample_bpe_corpus import HUB, SOURCES, rows_from_shard, text_and_bytes
from scripts.train_bpe import artifact_hash, batches, load_tokenizer, records


DOC = struct.Struct("<I32s")
WHITESPACE = re.compile(r"\s+")
CHUNK_TOKENS = 48_000_000


def canonical(text):
    return WHITESPACE.sub(" ", unicodedata.normalize("NFKC", text).casefold()).strip()


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).digest()


class EvaluationOverlap:
    """Find exact matches and copies sharing two distinct long snippets."""

    def __init__(self, texts):
        self.exact = defaultdict(set)
        anchors = defaultdict(list)
        for index, raw in enumerate(texts):
            text = canonical(raw)
            self.exact[digest(text)].add(index)
            width = min(80, len(text) // 3)
            if width < 32:
                continue
            count = min(6, len(text) // width)
            starts = [n * (len(text) - width) // (count - 1) for n in range(count)]
            for anchor in {text[i:i + width] for i in starts}:
                anchors[anchor].append(index)
        self.index = ahocorasick.Automaton()
        for anchor, indices in anchors.items():
            self.index.add_word(anchor, (anchor, indices))
        self.index.make_automaton()

    def matches(self, text, key):
        matched = set(self.exact.get(key, ()))
        first = {}
        if self.index.kind == ahocorasick.AHOCORASICK:
            for _, (anchor, indices) in self.index.iter(text):
                for index in indices:
                    if index in first and first[index] != anchor:
                        matched.add(index)
                    else:
                        first.setdefault(index, anchor)
        return matched


def session():
    client = requests.Session()
    client.mount("https://", HTTPAdapter(max_retries=Retry(
        total=2, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504)
    )))
    return client


def shard_list(language, subset):
    dataset, revision, _ = SOURCES[language]
    with session() as client:
        response = client.get(f"{HUB}/api/datasets/{dataset}/tree/{revision}/{subset}",
                              params={"limit": 100}, timeout=(10, 25))
        response.raise_for_status()
    return [
        {"language": language, "dataset": dataset, "revision": revision,
         "path": item["path"], "size": item["size"]}
        for item in sorted(response.json(), key=lambda value: value["path"])
        if item["path"].endswith(".parquet")
    ]


def shard_rows(client, shard, seed, groups):
    path = quote(shard["path"])
    url = f"{HUB}/datasets/{shard['dataset']}/resolve/{shard['revision']}/{path}"
    return rows_from_shard(client, url, shard, random.Random(seed), groups)


def clean_rows(rows, language, min_bytes):
    for row in rows:
        value = text_and_bytes(row, language, min_bytes)
        if value is not None:
            yield value[0]


def collect_eval_candidates(shard, tokenizer_path, minimum, seed):
    engine = load_tokenizer(tokenizer_path)
    groups, collected = [], []
    total, seen = 0, set()
    with session() as client, closing(shard_rows(client, shard, seed, groups)) as raw:
        for documents in batches(clean_rows(raw, shard["language"], minimum), 128):
            for text, encoded in zip(documents, engine.encode_batch(documents, add_special_tokens=False)):
                key = digest(canonical(text))
                if key in seen:
                    continue
                seen.add(key)
                size = len(encoded.ids) + 1
                collected.append((text, size))
                total += size
            if total >= 1_000_000:
                break
    return collected, {**shard, "row_groups": groups, "candidate_ids": total}


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def build_validation(stage_dir, available, pilot, tokenizer_path, config, required):
    cached = stage_dir / "validation.json"
    if cached.exists():
        return json.loads(cached.read_text(encoding="utf-8"))

    prior = json.loads((pilot / "sample_manifest.json").read_text(encoding="utf-8"))
    prior_paths = {
        item["language"]: {shard["path"] for shard in item["shards"]}
        for item in prior["languages"]
    }
    chosen = []
    for language in ("zh", "en"):
        pool = [shard for shard in available[language] if shard["path"] not in prior_paths[language]]
        chosen.extend(pool[:2])
    if len(chosen) != 4:
        raise ValueError("Expected two previously unused validation shards per language")

    candidates = []
    sources = []
    minimum = config["data"]["min_document_bytes"]
    seed = config["pretrain"]["seed"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(collect_eval_candidates, shard, tokenizer_path, minimum,
                            f"{seed}/validation/{shard['path']}") for shard in chosen]
        for shard, job in zip(chosen, jobs):
            rows, source = job.result()
            candidates.extend((shard["language"], shard["path"], text, size) for text, size in rows)
            sources.append(source)

    random.Random(f"{seed}/validation/documents").shuffle(candidates)
    overlap = EvaluationOverlap(text for _, _, text, _ in candidates)
    rejected = set()
    for split in ("train", "validation"):
        for language in ("zh", "en"):
            for text in records(pilot / f"{split}.{language}.jsonl"):
                normalized = canonical(text)
                rejected.update(overlap.matches(normalized, digest(normalized)))

    selected = {}
    eval_hashes = set()
    for language in ("zh", "en"):
        path = stage_dir / f"validation.{language}.jsonl"
        total = docs = 0
        from_shard = defaultdict(int)
        with path.open("w", encoding="utf-8", newline="\n") as file:
            for index, (lang, shard, text, size) in enumerate(candidates):
                if lang != language or index in rejected:
                    continue
                key = digest(canonical(text))
                if key in eval_hashes:
                    continue
                eval_hashes.add(key)
                file.write(json.dumps(text, ensure_ascii=False) + "\n")
                docs += 1
                from_shard[shard] += 1
                total += size
                if total >= required:
                    break
        if total < required:
            raise ValueError(f"Independent {language} validation candidates supplied only {total:,} IDs")
        selected[language] = {"file": path.name, "ids": total, "documents": docs,
                              "text_sha256": artifact_hash(path), "documents_by_shard": dict(from_shard)}
        print(f"Validation locked: {language} {total:,} IDs from {docs:,} documents", flush=True)
    summary = {"streams": selected, "sources": sources, "excluded_for_pilot_overlap": len(rejected)}
    atomic_json(cached, summary)
    return summary


def initialize_worker(tokenizer_path, validation_files, excluded_sources, special_ids, minimum):
    global worker_tokenizer, worker_overlap, worker_eos, worker_reserved, worker_minimum
    os.environ["RAYON_NUM_THREADS"] = "2"
    worker_tokenizer = load_tokenizer(tokenizer_path)
    worker_overlap = EvaluationOverlap(text for file in validation_files for text in records(file))
    worker_eos = special_ids["eos"]
    worker_reserved = set(special_ids.values())
    worker_minimum = minimum
    global withheld_sources
    withheld_sources = frozenset(excluded_sources)


def encode_part(rows, job, stage_dir, groups):
    key = job["key"]
    data_path = stage_dir / f"{key}.u32"
    docs_path = stage_dir / f"{key}.docs"
    cached = stage_dir / f"{key}.json"
    if cached.exists():
        cached_part = json.loads(cached.read_text(encoding="utf-8"))
        if cached_part["job"] == job and data_path.stat().st_size == 4 * cached_part["ids"]:
            return cached_part
        raise ValueError(f"Staged job parameters changed for {key}")

    seen, tokens, documents, overlaps = set(), 0, 0, 0
    with data_path.open("wb") as data, docs_path.open("wb") as index:
        for documents_batch in batches(clean_rows(rows, job["language"], worker_minimum), 128):
            kept = []
            for text in documents_batch:
                normalized = canonical(text)
                fingerprint = digest(normalized)
                if fingerprint in seen:
                    continue
                seen.add(fingerprint)
                if worker_overlap.matches(normalized, fingerprint):
                    overlaps += 1
                    continue
                kept.append((text, fingerprint))
            texts = [text for text, _ in kept]
            flat = []
            for (_, fingerprint), encoded in zip(kept, worker_tokenizer.encode_batch(texts, add_special_tokens=False)):
                if worker_reserved.intersection(encoded.ids):
                    raise ValueError("Plain text produced a reserved token")
                length = len(encoded.ids) + 1
                index.write(DOC.pack(length, fingerprint))
                flat.extend(encoded.ids)
                flat.append(worker_eos)
                tokens += length
                documents += 1
                if tokens >= job["limit"]:
                    break
            data.write(np.asarray(flat, dtype="<u4").tobytes())
            if tokens >= job["limit"]:
                break
    result = {"job": job, "ids": tokens, "documents": documents, "heldout_matches_removed": overlaps,
              "row_groups": groups, "data": data_path.name, "index": docs_path.name}
    atomic_json(cached, result)
    return result


def run_job(job, stage_dir, seed):
    groups = []
    if "local" in job:
        with closing(records(Path(job["local"]))) as rows:
            return encode_part(rows, job, stage_dir, groups)
    if (job["language"], job["path"]) in withheld_sources:
        raise ValueError("The training job points to an evaluation shard")
    with session() as client, closing(shard_rows(client, job, f"{seed}/{job['path']}", groups)) as rows:
        return encode_part(rows, job, stage_dir, groups)


def merge_part(stage_dir, part, output, doc_index, seen, limit, checksum):
    tokens = docs = duplicates = 0
    with (stage_dir / part["data"]).open("rb") as data, (stage_dir / part["index"]).open("rb") as index:
        for length, fingerprint in DOC.iter_unpack(index.read()):
            if fingerprint in seen:
                duplicates += 1
                data.seek(length * 4, os.SEEK_CUR)
                continue
            seen.add(fingerprint)
            payload = data.read(length * 4)
            if len(payload) != length * 4:
                raise ValueError("Truncated staged stream")
            output.write(payload)
            checksum.update(payload)
            doc_index.write(DOC.pack(length, fingerprint))
            tokens += length
            docs += 1
            if tokens >= limit:
                break
    return tokens, docs, duplicates


def prepare_train_group(pool, stage_dir, group, available, quota, pilot, output, doc_index, seen, checksum, seed):
    language = "en" if group == "en" else "zh"
    candidates = iter(available)
    total = docs = duplicates = position = 0
    history = []
    planned = []
    if group != "zh_cci2":
        planned.append({"local": str((pilot / f"train.{language}.jsonl").resolve()),
                        "language": language})
    while total < quota:
        count = max(1, math.ceil((quota - total) * 1.04 / CHUNK_TOKENS))
        for _ in range(count):
            shard = next(candidates, None)
            if shard is not None:
                planned.append(shard)
        if not planned:
            raise ValueError(f"{group} exhausted the selected shard list at {total:,}/{quota:,} IDs")
        jobs = []
        for item in planned:
            jobs.append({**item, "key": f"{group}-{position:03d}", "limit": CHUNK_TOKENS})
            position += 1
        pending = {pool.submit(run_job, item, stage_dir, seed): item for item in jobs}
        results = {}
        for future in as_completed(pending):
            item = pending[future]
            try:
                result = future.result()
            except (OSError, requests.RequestException) as error:
                print(f"{item['key']} range unavailable: {type(error).__name__}", flush=True)
                history.append({"job": item, "error": type(error).__name__})
                continue
            results[item["key"]] = result
            print(f"{item['key']}: staged {result['ids']:,} IDs", flush=True)
        for item in jobs:
            result = results.get(item["key"])
            if result is None:
                continue
            added = 0
            if total < quota:
                added, count_docs, repeated = merge_part(
                    stage_dir, result, output, doc_index, seen, quota - total, checksum
                )
                total += added
                docs += count_docs
                duplicates += repeated
            history.append({**result, "selected_ids": added})
        print(f"{group}: selected {total:,}/{quota:,} IDs", flush=True)
        planned.clear()
    return {"tokens": total, "documents": docs, "exact_duplicates_skipped": duplicates, "parts": history}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/dense_782m.toml"))
    parser.add_argument("--tokenizer", type=Path, default=Path("tokenizer/tokenizer.json"))
    parser.add_argument("--pilot", type=Path, default=Path("data/tokenizer/corpus"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    os.environ.setdefault("RAYON_NUM_THREADS", "6")
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    settings, training = config["model"], config["pretrain"]
    length = settings["max_sequence_length"]
    per_update = training["micro_batch_size"] * training["gradient_accumulation_steps"]
    sequences = math.ceil(training["milestone_tokens"] / (per_update * length)) * per_update
    fraction = round(config["data"]["language_fractions"]["zh"] * 100)
    zh = (sequences * fraction // 100) * length + 1
    en = sequences * length - zh + 2
    validation_ids = config["data"]["validation_tokens_per_language"] + 1
    stage_dir = args.output.parent / f"{args.output.name}-staging"
    stage_dir.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "manifest.json").exists():
        raise FileExistsError(f"A complete corpus already exists at {args.output}")
    special_ids = config["tokenizer"]["special_ids"]
    engine = load_tokenizer(args.tokenizer)
    if engine.get_vocab_size() != settings["vocab_size"] or config["data"]["storage_dtype"] != "uint32_le":
        raise ValueError("This corpus requires the pinned 80K tokenizer and uint32 configuration")
    for name, idx in special_ids.items():
        if engine.token_to_id(f"<|{name}|>") != idx:
            raise ValueError("Tokenizer and model config disagree on a control ID")
    identity = {
        "tokenizer": artifact_hash(args.tokenizer), "config": artifact_hash(args.config),
        "pilot": artifact_hash(args.pilot / "sample_manifest.json"),
    }
    identity_path = stage_dir / "identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text(encoding="utf-8")) != identity:
        raise ValueError("Use a fresh staging directory after changing corpus inputs")
    atomic_json(identity_path, identity)

    seed = training["seed"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(shard_list, lang, subset) for lang, subset in (
            ("zh", "Skypile"), ("zh", "IndustryCorpus"), ("zh", "cci2"), ("en", "sample/10BT")
        )]
        sky, industry, cci, english = [future.result() for future in jobs]
    for label, items in (("sky", sky), ("industry", industry), ("cci", cci), ("english", english)):
        random.Random(f"{seed}/{label}").shuffle(items)
    chinese = [shard for i in range(max(len(sky), len(industry)))
               for collection in (sky, industry) for shard in collection[i:i + 1]]
    validation = build_validation(stage_dir, {"zh": chinese, "en": english}, args.pilot,
                                  args.tokenizer, config, validation_ids)
    withheld = {(entry["language"], entry["path"]) for entry in validation["sources"]}
    validation_files = [stage_dir / item["file"] for item in validation["streams"].values()]
    for language, item in validation["streams"].items():
        if artifact_hash(stage_dir / item["file"]) != item["text_sha256"]:
            raise ValueError(f"Held-out text changed for {language}")
    seen = {digest(canonical(text)) for file in validation_files for text in records(file)}
    streams = {"train": {}, "validation": {}}
    for language, item in validation["streams"].items():
        streams["validation"][language] = pack_stream(
            engine, stage_dir / item["file"], args.output / f"validation.{language}.u32",
            special_ids["eos"], set(special_ids.values()), np.dtype("<u4")
        )
    quotas = {"zh_main": (chinese, zh * 4 // 5), "zh_cci2": (cci, zh - zh * 4 // 5),
              "en": (english, en)}
    provenance = {}
    # Start workers before writing final streams. Workers never receive a final output path.
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_worker,
                             initargs=(args.tokenizer, validation_files, sorted(withheld), special_ids,
                                       config["data"]["min_document_bytes"])) as pool:
        for language, groups in (("zh", ("zh_main", "zh_cci2")), ("en", ("en",))):
            destination = args.output / f"train.{language}.u32"
            index_path = destination.with_suffix(".docs")
            checksum = hashlib.sha256()
            with destination.with_suffix(".u32.part").open("wb") as output, index_path.open("wb") as index:
                for group in groups:
                    shards, quota = quotas[group]
                    available = [shard for shard in shards if (language, shard["path"]) not in withheld]
                    provenance[group] = prepare_train_group(
                        pool, stage_dir, group, available, quota, args.pilot, output, index, seen, checksum, seed
                    )
            tokens = sum(provenance[group]["tokens"] for group in groups)
            destination.with_suffix(".u32.part").replace(destination)
            streams["train"][language] = {
                "file": destination.name, "tokens": tokens, "bytes": tokens * 4,
                "documents": sum(provenance[group]["documents"] for group in groups),
                "sha256": checksum.hexdigest(), "document_index_sha256": artifact_hash(index_path),
            }
    manifest = {
        "tokenizer_sha256": identity["tokenizer"], "corpus_manifest_sha256": identity["pilot"],
        "vocab_size": engine.get_vocab_size(), "dtype": "uint32_le", "eos_id": special_ids["eos"],
        "streams": streams, "required_targets_by_language": {"zh": zh - 1, "en": en - 1},
        "required_validation_targets_per_language": validation_ids - 1,
        "validation_provenance": validation, "training_provenance": provenance,
        "source_substitution": "Public Chinese FineWeb Edu cci2 for the gated BAAI/CCI3-HQ allocation",
        "deduplication": "Global SHA-256 of NFKC, case-folded, whitespace-normalized document text",
        "validation_overlap_guard": "Exact canonical digest or two distinct shared 32–80-character anchors",
    }
    atomic_json(args.output / "manifest.json", manifest)
    print(f"Completed corpus: {args.output}", flush=True)


if __name__ == "__main__":
    main()
