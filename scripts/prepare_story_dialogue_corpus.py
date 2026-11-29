"""Build a dedicated bilingual continuation corpus from pinned local source files."""

import argparse
from collections import Counter
import csv
from fractions import Fraction
import gzip
import hashlib
import io
from itertools import cycle, groupby
import json
import os
from pathlib import Path
import re
import tarfile
import tempfile
import tomllib
import unicodedata
import zipfile

import numpy as np
import pyarrow.parquet as parquet

from dense_llm.data import BilingualCorpus
from scripts.prepare_pretraining_corpus import DOC, EvaluationOverlap, atomic_json, canonical, digest
from scripts.sample_bpe_corpus import text_and_bytes
from scripts.train_bpe import artifact_hash, batches, load_tokenizer, records
from scripts.verify_pretraining_corpus import check_documents, check_stream


LANGUAGES = ("zh", "en")
INDEX_DTYPE = [("count", "<u4"), ("hash", "V32")]
CONTACT = re.compile(
    r"https?://|www\.|[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}|"
    r"(?<!\d)1[3-9]\d{9}(?!\d)|"
    r"(?:微信号|手机号|QQ号|加微信|加我QQ)\s*[:：]?\s*[a-zA-Z0-9_-]{5,}|"
    r"(?<!\w)@[\w\u3400-\u9fff-]{2,}",
    re.IGNORECASE,
)
CHINESE_SPACES = re.compile(
    r"(?<=[\u3400-\u9fff，。！？、；：“”‘’（）《》…]) +|"
    r" +(?=[\u3400-\u9fff，。！？、；：“”‘’（）《》…])|(?<=\d) +(?=\d)"
)
ENGLISH_PUNCTUATION_SPACES = re.compile(r" +([,.!?;:%])(?= |$)")
CONTROL_MARKER = re.compile(r"<\|[^\r\n]{1,30}?\|>|\ufffd|[\u200b-\u200f\ufeff]")
ARCHIVE_HASHES = {
    "bst.tgz": "5fbed0068ee89e2d43b93c3ecb341e784617033efa5e8e911a219d4eda6134a6",
    "empathy.tgz": "56f234d77b7dd1f005fd365bb17769cfe346c3c84295b69bc069c8ccb83be03d",
}


def stable_bucket(value, buckets):
    return int.from_bytes(digest(str(value))[:8], "big") % buckets


def conversation(turns, language, speakers=None):
    lines = []
    identities = {}
    labels = ("甲：", "乙：", "丙：", "丁：") if language == "zh" else ("A: ", "B: ", "C: ", "D: ")
    speakers = cycle((0, 1)) if speakers is None else speakers
    for turn, speaker in zip(turns, speakers):
        line = " ".join(turn.split())
        if language == "zh":
            line = CHINESE_SPACES.sub("", line)
        else:
            line = ENGLISH_PUNCTUATION_SPACES.sub(r"\1", line)
        if line:
            if speaker not in identities:
                if len(identities) == len(labels):
                    return ""
                identities[speaker] = labels[len(identities)]
            lines.append((identities[speaker], line))
    if len(identities) < 2 or len({line for _, line in lines}) < 3:
        return ""
    return "\n".join(label + line for label, line in lines)


def source_rows(source, root, split):
    kind = source["id"]
    lang = source["language"]
    for filename in source["files"][split]:
        path = root / filename
        if kind in ("tiny_zh", "simple_en", "soda_en"):
            dataset = parquet.ParquetFile(path)
            field = {"tiny_zh": "text", "simple_en": "story", "soda_en": "dialogue"}[kind]
            columns = [field]
            if kind == "simple_en":
                columns.append("generation_id")
            if kind == "soda_en":
                columns.append("speakers")
            for batch in dataset.iter_batches(batch_size=1024, columns=columns, use_threads=False):
                for row in batch.to_pylist():
                    value = row[field]
                    if kind == "tiny_zh":
                        heldout = stable_bucket(canonical(value), 100) == 0
                        if heldout == (split == "validation"):
                            yield value, None
                    elif kind == "soda_en":
                        yield conversation(value, lang, row["speakers"]), None
                    else:
                        yield value, row["generation_id"]
        elif kind == "lccc_zh":
            with gzip.open(path, "rt", encoding="utf-8") as in_file:
                for line in in_file:
                    yield conversation(json.loads(line), lang), None
        elif kind in ("natural_zh", "topical_en"):
            with path.open(encoding="utf-8") as in_file:
                data = json.load(in_file)
            if kind == "natural_zh":
                for row in data:
                    heldout = stable_bucket(row["document_id"], 10) == 0
                    if heldout == (split == "validation"):
                        yield conversation(row["content"], lang), None
            else:
                for row in data.values():
                    turns = row["content"]
                    yield conversation([turn["message"] for turn in turns], lang,
                                       [turn["agent"] for turn in turns]), row.get("article_url")
        elif kind == "daily_en":
            suffix = "train" if split == "train" else "validation"
            with zipfile.ZipFile(path) as source_zip:
                with source_zip.open(f"{suffix}/dialogues_{suffix}.txt") as in_file:
                    for line in io.TextIOWrapper(in_file, encoding="utf-8"):
                        yield conversation(line.split("__eou__"), lang), None
        elif kind in ("bst_en", "empathy_en"):
            suffix = "train" if split == "train" else "valid"
            with tarfile.open(path, "r:gz") as archive:
                if kind == "bst_en":
                    for row in json.load(archive.extractfile(f"{suffix}.json")):
                        yield conversation([turn[1] for turn in row["dialog"]], lang,
                                           [turn[0] for turn in row["dialog"]]), None
                else:
                    with io.TextIOWrapper(archive.extractfile(f"empatheticdialogues/{suffix}.csv"),
                                          encoding="utf-8", newline="") as in_file:
                        for _, turns in groupby(csv.DictReader(in_file), lambda row: row["conv_id"]):
                            rows = list(turns)
                            yield conversation([r["utterance"].replace("_comma_", ",") for r in rows],
                                               lang, [r["speaker_idx"] for r in rows]), None
        else:
            raise ValueError(f"Unrecognized source {kind}")


def eligible_rows(source, root, split, rejected_groups, stats):
    for raw, group in source_rows(source, root, split):
        stats["rows_read"] += 1
        if group is not None and group in rejected_groups:
            stats["heldout_group"] += 1
            continue
        text = unicodedata.normalize("NFC", raw).strip()
        language = source["language"]
        is_story = source["genre"] == "story"
        minimum = 160 if is_story else 48
        cleaned = text_and_bytes(text, language, minimum)
        if not cleaned or CONTACT.search(text) or CONTROL_MARKER.search(text):
            stats["text_filter"] += 1
            continue
        normalized = canonical(text)
        yield text, normalized, digest(normalized), group


def write_document(output, index, ids, key, eos, controls):
    if set(ids).intersection(controls):
        raise ValueError("A reserved token in a source document survived filtering")
    ids.append(eos)
    output.write(np.asarray(ids, dtype="<u4").tobytes())
    index.write(DOC.pack(len(ids), key))
    return len(ids)


def write_split(args, stage, sources, engine, split, seen, overlap, eval_rows,
                rejected_groups, eos, controls):
    streams, by_source = {}, {}
    for lang in LANGUAGES:
        path = stage / f"{split}.{lang}.u32"
        index_path = path.with_suffix(".docs")
        tokens = documents = 0
        with path.open("wb") as output, index_path.open("wb") as index:
            for source in (item for item in sources if item["language"] == lang):
                name = source["id"]
                start = tokens
                count = 0
                stats = Counter()
                if split == "validation":
                    for _, _, key, ids in eval_rows[name]:
                        tokens += write_document(output, index, ids, key, eos, controls)
                        count += 1
                else:
                    rows = eligible_rows(source, args.sources, split, rejected_groups[name], stats)
                    for batch in batches(rows, 512):
                        filtered = []
                        batch_seen = set()
                        for text, normalized, key, _ in batch:
                            if key in seen or key in batch_seen:
                                stats["exact_duplicate"] += 1
                            elif overlap.matches(normalized, key):
                                stats["heldout_near_match"] += 1
                            else:
                                batch_seen.add(key)
                                filtered.append((text, key))
                        encodings = engine.encode_batch_fast([row[0] for row in filtered], add_special_tokens=False)
                        for (_, key), encoded in zip(filtered, encodings):
                            tokens += write_document(output, index, encoded.ids, key, eos, controls)
                            seen.add(key)
                            count += 1
                            if tokens - start >= source["train_tokens_limit"]:
                                break
                        if tokens - start >= source["train_tokens_limit"]:
                            break
                if count == 0:
                    raise ValueError(f"No usable documents for {split}/{name}")
                by_source[name] = {"offset_tokens": start, "tokens": tokens - start,
                                   "documents": count, "rejections": dict(stats)}
                documents += count
                print(f"{split}/{name}: {tokens - start:,} IDs across {count:,} docs", flush=True)
        streams[lang] = {"file": path.name, "tokens": tokens, "documents": documents,
                         "bytes": path.stat().st_size, "sha256": artifact_hash(path),
                         "document_index_sha256": artifact_hash(index_path)}
    return streams, by_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", required=True, type=Path)
    parser.add_argument("--source-list", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/dense_782m.toml"))
    parser.add_argument("--tokenizer", type=Path, default=Path("tokenizer/tokenizer.json"))
    parser.add_argument("--pilot", type=Path, action="append",
                        help="Sample directory to check against validation; can be repeated")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    os.environ.setdefault("RAYON_NUM_THREADS", "4")
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    baseline_manifest = args.baseline / "manifest.json"
    baseline = json.loads(baseline_manifest.read_text(encoding="utf-8"))
    tokenizer_sha = artifact_hash(args.tokenizer)
    special_ids = config["tokenizer"]["special_ids"]
    controls = set(special_ids.values())
    eos = special_ids["eos"]
    engine = load_tokenizer(args.tokenizer)
    if engine.get_vocab_size() != config["model"]["vocab_size"] or any(
        engine.token_to_id(f"<|{name}|>") != token_id for name, token_id in special_ids.items()
    ):
        raise ValueError("Tokenizer vocabulary or special IDs do not match the model configuration")
    sources = json.loads(args.source_list.read_text(encoding="utf-8"))
    filenames = set()
    for item in sources:
        for files in item["files"].values():
            filenames.update(files)
    raw = {}
    for name in sorted(filenames):
        path = args.sources / name
        checksum = artifact_hash(path)
        if name in ARCHIVE_HASHES and checksum != ARCHIVE_HASHES[name]:
            raise ValueError(f"Original publisher's archive hash failed for {name}")
        raw[name] = {"bytes": path.stat().st_size, "sha256": checksum}

    stage = Path(tempfile.mkdtemp(prefix=f"{args.output.name}-building-", dir=args.output.parent))
    old_stage = args.baseline.with_name(f"{args.baseline.name}-staging")
    old_eval = [text for lang in LANGUAGES for text in records(old_stage / f"validation.{lang}.jsonl")]
    prior_overlap = EvaluationOverlap(old_eval)
    # These are hashes of canonical text, independent of the BPE used to pack it.
    previous_hashes = set()
    for lang in LANGUAGES:
        old_index = args.baseline / f"train.{lang}.docs"
        if artifact_hash(old_index) != baseline["streams"]["train"][lang]["document_index_sha256"]:
            raise ValueError(f"Baseline index hash failed for {lang}")
        previous_hashes.update(x.tobytes() for x in np.fromfile(old_index, dtype=INDEX_DTYPE)["hash"])

    rejected_groups = {item["id"]: set() for item in sources}
    evaluation = {}
    eval_seen = set()
    for item in sources:
        name = item["id"]
        selected = []
        count = 0
        rows = eligible_rows(item, args.sources, "validation", set(), Counter())
        for text, normalized, key, group in rows:
            if group is not None:
                rejected_groups[name].add(group)
            if count >= item["validation_tokens_limit"]:
                if name in ("simple_en", "topical_en"):
                    # Reserve all article or generation groups, even after filling the quota.
                    continue
                break
            if key in previous_hashes or key in eval_seen or prior_overlap.matches(normalized, key):
                continue
            ids = engine.encode(text, add_special_tokens=False).ids
            selected.append((text, normalized, key, ids))
            eval_seen.add(key)
            count += len(ids) + 1
        evaluation[name] = selected
    ordered_eval = [row for rows in evaluation.values() for row in rows]
    candidate_overlap = EvaluationOverlap(row[0] for row in ordered_eval)
    invalid = set()
    pilot_directories = args.pilot or [Path("data/tokenizer/corpus")]
    pilot_paths = [path / f"{split}.{lang}.jsonl" for path in pilot_directories
                   for split in ("train", "validation") for lang in LANGUAGES]
    prior_count = 0
    for path in pilot_paths:
        for text in records(path):
            normalized = canonical(text)
            invalid.update(candidate_overlap.matches(normalized, digest(normalized)))
            prior_count += 1
    invalid_keys = {ordered_eval[i][2] for i in invalid}
    for name, rows in evaluation.items():
        evaluation[name] = [row for row in rows if row[2] not in invalid_keys]

    heldout_text = [row[0] for rows in evaluation.values() for row in rows]
    heldout_hashes = {row[2] for rows in evaluation.values() for row in rows}
    overlap = EvaluationOverlap([*old_eval, *heldout_text])
    streams, segments = {}, {}
    streams["validation"], segments["validation"] = write_split(
        args, stage, sources, engine, "validation", set(), prior_overlap,
        evaluation, rejected_groups, eos, controls,
    )
    streams["train"], segments["train"] = write_split(
        args, stage, sources, engine, "train", previous_hashes | heldout_hashes, overlap,
        evaluation, rejected_groups, eos, controls,
    )
    sequence_length = config["model"]["max_sequence_length"]
    update_sequences = config["pretrain"]["micro_batch_size"] * config["pretrain"]["gradient_accumulation_steps"]
    capacities = {lang: (streams["train"][lang]["tokens"] - 1) // sequence_length for lang in LANGUAGES}
    fractions = {lang: Fraction(str(config["data"]["language_fractions"][lang])) for lang in LANGUAGES}
    updates = min(int(capacities[lang] / fractions[lang]) for lang in LANGUAGES) // update_sequences
    manifest = {
        "purpose": "Bilingual story and natural-dialogue continuation pretraining",
        "tokenizer_sha256": tokenizer_sha, "vocab_size": engine.get_vocab_size(), "eos_id": eos,
        "dtype": "uint32_le", "baseline_manifest_sha256": artifact_hash(baseline_manifest),
        "source_list_sha256": artifact_hash(args.source_list), "sources": sources,
        "source_files": raw, "streams": streams, "source_segments": segments,
        "language_fractions_for_capacity": {lang: float(fractions[lang]) for lang in LANGUAGES},
        "packed_targets_at_existing_mix": updates * update_sequences * sequence_length,
    }
    atomic_json(stage / "manifest.json", manifest)
    loader = BilingualCorpus(stage, config, args.tokenizer)
    loader.require_training_sequences(updates * update_sequences)
    loader.training_batch(0, update_sequences)
    # Windows requires the loader's memory maps to be closed before publishing the directory.
    del loader
    sampled = 0
    training_seen = previous_hashes | heldout_hashes
    evaluation_seen = set(previous_hashes)
    for split, records_by_language in streams.items():
        for lang, record in records_by_language.items():
            binary = stage / record["file"]
            check_stream(binary, record, manifest["vocab_size"], eos)
            sampled += check_documents(
                binary, record, training_seen if split == "train" else evaluation_seen,
                overlap if split == "train" else prior_overlap, engine, eos,
            )
    atomic_json(stage / "verification.json", {
        "passed": True, "manifest_sha256": artifact_hash(stage / "manifest.json"),
        "packed_targets_at_existing_mix": manifest["packed_targets_at_existing_mix"],
        "checked_training_documents_by_exact_hash": sum(rec["documents"] for rec in streams["train"].values()),
        "checked_validation_documents_by_exact_hash": len(heldout_hashes),
        "checked_baseline_training_document_hashes": len(previous_hashes),
        "checked_tokenizer_and_pilot_documents_for_validation_overlap": prior_count,
        "removed_validation_candidates_overlapping_pilot": len(invalid_keys),
        "verified_stream_hashes": 4,
        "sampled_documents_for_roundtrip_and_anchors": sampled,
    })
    stage.rename(args.output)
    print(f"Verified corpus published at {args.output}", flush=True)


if __name__ == "__main__":
    main()
