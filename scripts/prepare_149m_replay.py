"""Build a measured mixture of fresh text and replay for the 149M base model."""

import argparse
from collections import Counter
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np
import pyarrow.parquet as pq

from dense_llm.data import BilingualCorpus
from scripts.prepare_continued_corpus import (
    DOCUMENT_DTYPE, LANGUAGES, NARRATIVE_ACTION, NARRATIVE_TIME, book_chunks, read_docs,
)
from scripts.prepare_pretraining_corpus import EvaluationOverlap, atomic_json, canonical, digest
from scripts.prepare_story_dialogue_corpus import CONTACT, CONTROL_MARKER, write_document
from scripts.sample_bpe_corpus import text_and_bytes
from scripts.train_bpe import artifact_hash, batches, load_tokenizer, records
from scripts.train_dense import read_config
from scripts.verify_pretraining_corpus import check_documents, check_stream


OLD_TOKENS = 327_680_000
REPLAY_FRACTION = .15
BOILERPLATE = re.compile(r"ICP备|扫码下载|版权所有|责任编辑|all rights reserved|copyright notice", re.I)
CONTACT_URL = re.compile(r"https?://\S+|www\.\S+", re.I)
EXAM = re.compile(r"^\s*(?:[A-D][.、．]|答案[：:]|解析[：:])", re.M)
ZH_ASCII_STOP = re.compile(r"(?<=[\u3400-\u9fff])\.(?!\.)")
EN_SCENE = re.compile(r"\b(?:said|asked|replied|remembered|yesterday|that morning|turned|answered)\b", re.I)
BRANCH_SOURCES = {
    "ccstories_zh": 6_000_000, "filtered_web_narrative_zh": 7_000_000,
    "filtered_personal_narrative_zh": 20_000_000, "lccc_large_zh": 10_000_000,
    "crosswoz_zh": 1_700_000, "risawoz_zh": 1_900_000, "smoltalk_narrative_zh": 1_500_000,
    "pg19_en": 28_000_000, "multiwoz_en": 2_500_000,
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class PackedDocuments:
    def __init__(self, binary, index):
        self.ids = np.memmap(binary, dtype="<u4", mode="r")
        self.index = index
        self.ends = index["count"].cumsum(dtype=np.int64)
        if not len(self.ends) or self.ends[-1] != len(self.ids):
            raise ValueError(f"Document index does not match {binary}")

    def tokens(self, row):
        end = int(self.ends[row])
        return self.ids[end - int(self.index["count"][row]):end]

    def texts(self, tokenizer, indices):
        for chunk in batches(iter(indices), 256):
            values = [self.tokens(int(row))[:-1].tolist() for row in chunk]
            yield from tokenizer.decode_batch(values, skip_special_tokens=False)

    def rows_in(self, offset, length):
        left = int(self.ends.searchsorted(offset, side="right"))
        right = int(self.ends.searchsorted(offset + length, side="right"))
        return range(left, right)


class StreamWriter:
    def __init__(self, path, eos, controls):
        self.path = path
        self.eos = eos
        self.controls = controls
        self.tokens = self.documents = 0
        self.binary = path.open("xb")
        self.index = path.with_suffix(".docs").open("xb")

    def add(self, ids, key):
        count = write_document(self.binary, self.index, ids, key, self.eos, self.controls)
        self.tokens += count
        self.documents += 1

    def copy(self, ids, key):
        if ids[-1] != self.eos:
            raise ValueError("A replay document must end in EOS")
        self.binary.write(ids.tobytes())
        self.index.write(len(ids).to_bytes(4, "little") + key)
        self.tokens += len(ids)
        self.documents += 1

    def close(self):
        self.binary.close()
        self.index.close()

    def record(self):
        return {"file": self.path.name, "tokens": self.tokens, "documents": self.documents,
                "bytes": self.path.stat().st_size, "sha256": artifact_hash(self.path),
                "document_index_sha256": artifact_hash(self.path.with_suffix(".docs"))}


@contextmanager
def build_stream(path, specials):
    stream = StreamWriter(path, specials["eos"], set(specials.values()))
    try:
        yield stream
    finally:
        stream.close()


def staged_documents(root, part):
    binary = root / part["data"]
    index = np.fromfile(root / part["index"], dtype=DOCUMENT_DTYPE)
    if binary.stat().st_size != 4 * part["ids"] or len(index) != part["documents"]:
        raise ValueError(f"Incomplete archived corpus part {binary}")
    return PackedDocuments(binary, index)


def verified_documents(root, manifest, split, language):
    binary, index = read_docs(root, manifest, split, language)
    return PackedDocuments(binary, index)


def web_text(text, language):
    value = text_and_bytes(text, language, 420 if language == "zh" else 500)
    if value is None:
        return None
    text = value[0]
    punctuation = text.count(".")
    if language == "zh":
        punctuation = text.count("。") + text.count("？") + text.count("！") + len(ZH_ASCII_STOP.findall(text))
    if (punctuation < 4 or len(EXAM.findall(text)) > 4 or len(CONTACT_URL.findall(text)) > 2
            or CONTROL_MARKER.search(text) or CONTACT.search(text) or BOILERPLATE.search(text[:400])):
        return None
    return text


def narrative_like(text, language):
    if language == "zh":
        return len(NARRATIVE_ACTION.findall(text)) >= 2 and (
            bool(NARRATIVE_TIME.search(text)) or text.count("“") + text.count("「") >= 2
        )
    return len(EN_SCENE.findall(text)) >= 3 and (text.count('"') >= 4 or text.count("“") >= 2)


def write_new_text(source, writer, tokenizer, language, limit, seen, overlap):
    stats = Counter()
    start = writer.tokens
    for chunk in batches(iter(source), 256):
        good = []
        for raw in chunk:
            stats["read"] += 1
            text = web_text(raw, language)
            if text is None:
                stats["filtered"] += 1
                continue
            normalized = canonical(text)
            key = digest(normalized)
            if key in seen:
                stats["duplicates"] += 1
            elif overlap.matches(normalized, key):
                stats["heldout_matches"] += 1
            else:
                seen.add(key)
                good.append((text, key))
        encodings = tokenizer.encode_batch_fast([text for text, _ in good], add_special_tokens=False)
        for (text, key), encoded in zip(good, encodings, strict=True):
            writer.add(encoded.ids, key)
            if narrative_like(text, language):
                stats["narrative_like_tokens"] += len(encoded.ids) + 1
        if writer.tokens - start >= limit:
            break
    stats["tokens"] = writer.tokens - start
    return dict(stats)


def fresh_holdout(writer, part, archived_tokenizer, tokenizer, language, seen, overlap):
    random = np.random.default_rng(149)
    rows = random.permutation(len(part.index))
    texts = []
    for chunk in batches(part.texts(archived_tokenizer, rows), 128):
        good = []
        for raw in chunk:
            text = web_text(raw, language)
            if text is None:
                continue
            normalized = canonical(text)
            key = digest(normalized)
            if key in seen or overlap.matches(normalized, key):
                continue
            seen.add(key)
            good.append((text, key))
        ids = tokenizer.encode_batch_fast([text for text, _ in good], add_special_tokens=False)
        for (text, key), encoded in zip(good, ids, strict=True):
            writer.add(encoded.ids, key)
            texts.append(text)
        if writer.tokens >= 520_000:
            break
    if writer.tokens <= 393_216:
        raise ValueError(f"Independent {language} validation stream is too small: {writer.tokens:,}")
    return texts


def write_replay(writer, old, docs, trained_sequences, tokenizer, quota, overlap, sequence_length, rng):
    seen_positions = np.zeros(old.capacity, dtype=np.bool_)
    seen_positions[old.order[:trained_sequences]] = True
    prefix = np.r_[0, (~seen_positions).cumsum(dtype=np.int64)]
    end = docs.ends
    first = (end - docs.index["count"] - 1).clip(min=0) // sequence_length
    last = (end - 2).clip(min=0) // sequence_length
    candidates = np.flatnonzero(last < old.capacity)
    candidates = candidates[prefix[last[candidates] + 1] == prefix[first[candidates]]]
    rng.shuffle(candidates)
    for chunk in batches(iter(candidates), 256):
        for row, text in zip(chunk, docs.texts(tokenizer, chunk), strict=True):
            key = docs.index["hash"][row].tobytes()
            if overlap.matches(canonical(text), key):
                continue
            writer.copy(docs.tokens(row), key)
            if writer.tokens >= quota:
                return writer.tokens
    raise ValueError(f"Insufficient replay corpus for {quota:,} tokens")


def reuse_branch(writer, root, manifest, language, tokenizer, seen, overlap, rng):
    docs = verified_documents(root, manifest, "train", language)
    sources = {item["id"]: item["language"] for item in manifest["sources"]}
    provenance = {}
    for source_id, cap in BRANCH_SOURCES.items():
        if sources.get(source_id) != language:
            continue
        segment = manifest["training_provenance"][source_id]
        rows = np.array(docs.rows_in(segment["offset_tokens"], segment["tokens"]), dtype=np.int64)
        rng.shuffle(rows)
        start = writer.tokens
        for pair in batches(iter(rows), 256):
            for row, text in zip(pair, docs.texts(tokenizer, pair), strict=True):
                key = docs.index["hash"][row].tobytes()
                if key in seen or overlap.matches(canonical(text), key):
                    continue
                seen.add(key)
                writer.copy(docs.tokens(row), key)
            if writer.tokens - start >= cap:
                break
        provenance[source_id] = writer.tokens - start
    return provenance


def book_source(path):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=4, columns=["text"], use_threads=False):
        for text in batch.column(0).to_pylist():
            yield from book_chunks(text)


def record_fraction(corpus, count, language, boundary):
    stream = corpus.streams["train"][language]
    offsets = stream.order[:count].astype(np.int64) * corpus.length + 1
    replayed = np.clip(boundary - offsets, 0, corpus.length)
    return int(replayed.sum())


def publish(stage, output, manifest, config, tokenizer_path, tokenizer, overlap, verified):
    atomic_json(stage / "manifest.json", manifest)
    train = manifest["streams"]["train"]
    new_valid = manifest["fresh_validation"]
    for language in LANGUAGES:
        for record in (train[language], new_valid[language]):
            check_stream(stage / record["file"], record, manifest["vocab_size"], manifest["eos_id"])
        check_documents(stage / train[language]["file"], train[language], verified, overlap,
                        tokenizer, manifest["eos_id"])
        print(f"Verified {language} training and fresh validation streams", flush=True)
    corpus = BilingualCorpus(stage, config, tokenizer_path)
    config_tokens = config["pretrain"]["max_tokens"]
    total_sequences = math.ceil(config_tokens / corpus.length)
    zh_sequences = corpus._zh_count(total_sequences)
    sequences = {"zh": zh_sequences, "en": total_sequences - zh_sequences}
    corpus.require_training_sequences(total_sequences)
    replay_counts = {
        language: record_fraction(corpus, sequences[language], language,
                                  manifest["training_provenance"][language]["replay_prefix_tokens"])
        for language in LANGUAGES
    }
    atomic_json(stage / "verification.json", {
        "passed": True, "manifest_sha256": artifact_hash(stage / "manifest.json"),
        "training_targets": config_tokens, "cumulative_targets": OLD_TOKENS + config_tokens,
        "replay_targets_before_last_partial_batch": replay_counts,
        "replay_fraction": sum(replay_counts.values()) / (total_sequences * corpus.length),
        "training_document_hashes_checked": sum(record["documents"] for record in train.values()),
        "fresh_validation_ids": {language: record["tokens"] for language, record in new_valid.items()},
    })
    del corpus
    stage.rename(output)
    print(f"Verified and published {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("config", "tokenizer", "archived-tokenizer", "archived-parts", "first", "branch", "probes", "output"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    parser.add_argument("--pg19", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    os.environ.setdefault("RAYON_NUM_THREADS", "10")
    config = read_config(args.config)
    specials = config["tokenizer"]["special_ids"]
    tokenizer = load_tokenizer(args.tokenizer)
    archived = load_tokenizer(args.archived_tokenizer)
    if artifact_hash(args.archived_tokenizer) != read_json(args.archived_parts / "identity.json")["tokenizer"]:
        raise ValueError("Archived parts require their original tokenizer for decoding")
    old_manifest = read_json(args.first / "manifest.json")
    branch_manifest = read_json(args.branch / "manifest.json")
    if old_manifest["tokenizer_sha256"] != artifact_hash(args.tokenizer) or (
        branch_manifest["tokenizer_sha256"] != old_manifest["tokenizer_sha256"]
    ):
        raise ValueError("Old corpora and continuation must share the model tokenizer")
    old_corpus = BilingualCorpus(args.first, config, args.tokenizer)
    stage = Path(tempfile.mkdtemp(prefix=f"{args.output.name}-building-", dir=args.output.parent))
    print(f"Staging in {stage}", flush=True)
    rng = np.random.default_rng(582)
    seen, heldout, old_train = set(), [], {}
    for language in LANGUAGES:
        old = verified_documents(args.first, old_manifest, "train", language)
        old_train[language] = old
        seen.update(key.tobytes() for key in old.index["hash"])
        valid = verified_documents(args.first, old_manifest, "validation", language)
        seen.update(key.tobytes() for key in valid.index["hash"])
        heldout.extend(valid.texts(tokenizer, range(len(valid.index))))
        record = old_manifest["streams"]["validation"][language]
        binary = args.first / record["file"]
        if artifact_hash(binary) != record["sha256"]:
            raise ValueError("Original validation stream integrity check failed")
        for path in (binary, binary.with_suffix(".docs")):
            shutil.copyfile(path, stage / path.name)
    old_holdout_hashes = {digest(canonical(text)) for text in heldout}
    heldout.extend(row["prompt"] for row in records(args.probes))
    overlap = EvaluationOverlap(heldout)
    parts = {language: [] for language in LANGUAGES}
    for file in sorted(args.archived_parts.glob("*.json")):
        part = read_json(file)
        if isinstance(part.get("job"), dict):
            parts[part["job"]["language"]].append(part)
    new_valid, excluded = {}, {}
    for language in LANGUAGES:
        part = parts[language].pop()
        excluded[language] = part["job"]
        with build_stream(stage / f"validation-new.{language}.u32", specials) as writer:
            new_texts = fresh_holdout(writer, staged_documents(args.archived_parts, part),
                                      archived, tokenizer, language, seen, overlap)
        heldout.extend(new_texts)
        new_valid[language] = writer.record()
        print(f"Fresh validation {language}: {writer.tokens:,} tokens from {part['job']['key']}", flush=True)
        overlap = EvaluationOverlap(heldout)
    verified = old_holdout_hashes | {digest(canonical(text)) for text in heldout}
    config_tokens = config["pretrain"]["max_tokens"]
    total_sequences = math.ceil(config_tokens / old_corpus.length)
    zh_sequences = old_corpus._zh_count(total_sequences)
    sequences = {"zh": zh_sequences, "en": total_sequences - zh_sequences}
    old_sequences = OLD_TOKENS // old_corpus.length
    old_zh = old_corpus._zh_count(old_sequences)
    replay_sequences = {"zh": old_zh, "en": old_sequences - old_zh}
    train, provenance = {}, {}
    for language in LANGUAGES:
        needed = 1 + sequences[language] * old_corpus.length
        with build_stream(stage / f"train.{language}.u32", specials) as writer:
            actual_replay = write_replay(writer, old_corpus.streams["train"][language], old_train[language],
                                         replay_sequences[language], tokenizer, round(needed * REPLAY_FRACTION),
                                         overlap, old_corpus.length, rng)
            print(f"Replay {language}: {actual_replay:,} measured tokens", flush=True)
            earlier_branch = reuse_branch(writer, args.branch, branch_manifest, language,
                                          tokenizer, seen, overlap, rng)
            print(f"Supplement {language}: {sum(earlier_branch.values()):,} tokens from the separate continuation", flush=True)
            books = None
            if language == "en" and args.pg19 and args.pg19.is_file():
                books = write_new_text(book_source(args.pg19), writer, tokenizer, language,
                                       27_000_000, seen, overlap)
                books.update(path=str(args.pg19), sha256=artifact_hash(args.pg19))
                print(f"Additional PG-19: {books['tokens']:,} tokens", flush=True)
            sources = []
            # Mix the independent publishers before consuming the available archive.
            rng.shuffle(parts[language])
            for part in parts[language]:
                if writer.tokens >= needed:
                    break
                docs = staged_documents(args.archived_parts, part)
                rows = rng.permutation(len(docs.index))
                result = write_new_text(docs.texts(archived, rows), writer, tokenizer, language,
                                        needed - writer.tokens, seen, overlap)
                result["source"] = part["job"]
                sources.append(result)
                print(f"{language}/{part['job']['key']}: +{result['tokens']:,}; {writer.tokens:,}/{needed:,} IDs", flush=True)
            if writer.tokens < needed:
                raise ValueError(f"Qualified {language} material exhausted: {writer.tokens:,}/{needed:,} IDs")
        train[language] = writer.record()
        provenance[language] = {"replay_prefix_tokens": actual_replay, "earlier_branch": earlier_branch,
                                "additional_books": books, "reencoded_archive": sources}

    manifest = {
        "purpose": "149M 1B cumulative language pretraining with measured old-data replay",
        "vocab_size": tokenizer.get_vocab_size(), "eos_id": specials["eos"], "dtype": "uint32_le",
        "tokenizer_sha256": artifact_hash(args.tokenizer),
        "init_pretraining_tokens": OLD_TOKENS, "stage_training_targets": config_tokens,
        "first_manifest_sha256": artifact_hash(args.first / "manifest.json"),
        "branch_manifest_sha256": artifact_hash(args.branch / "manifest.json"),
        "archived_tokenizer_sha256": artifact_hash(args.archived_tokenizer),
        "evaluation_probes_sha256": artifact_hash(args.probes),
        "streams": {"train": train, "validation": old_manifest["streams"]["validation"]},
        "fresh_validation": new_valid, "reserved_archive_parts": excluded, "training_provenance": provenance,
    }
    publish(stage, args.output, manifest, config, args.tokenizer, tokenizer, overlap, verified)


if __name__ == "__main__":
    main()
