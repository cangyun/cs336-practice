"""Build matched bilingual short-pretraining branches."""

import argparse
import math
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from dense_llm.data import BilingualCorpus
from scripts.prepare_149m_replay import (
    LANGUAGES, build_stream, read_json, record_fraction, staged_documents, verified_documents, write_new_text, write_replay,
)
from scripts.prepare_pretraining_corpus import EvaluationOverlap, atomic_json, canonical, digest
from scripts.probe_149m_settings import CONFIG, INITIAL_TOKENS, MIXTURES, probe_paths
from scripts.story_probe_sources import NARRATIVE_WEB_LIMIT, curated_sources, write_curated
from scripts.train_bpe import artifact_hash, load_tokenizer, records
from scripts.train_dense import read_config
from scripts.verify_pretraining_corpus import check_documents, check_stream


REPLAY_FRACTION = 0.15


def heldout_texts(root, old_root, old_manifest, tokenizer):
    texts = [row["prompt"] for row in records(Path("configs/fluency_149m_prompts.jsonl"))]
    for language in LANGUAGES:
        old = verified_documents(old_root, old_manifest, "validation", language)
        texts.extend(old.texts(tokenizer, range(len(old.index))))
        fresh = verified_documents(old_root, {"streams": {"validation": old_manifest["fresh_validation"]}},
                                   "validation", language)
        texts.extend(fresh.texts(tokenizer, range(len(fresh.index))))
    legacy = root / "grounded-dialogue-sft-data-v1/test.jsonl"
    pairs = root / "order-state-sft-data-v1/paired-test.jsonl"
    for case in [*records(legacy), *(c for pair in records(pairs) for c in pair["cases"])]:
        texts.extend(row[key] for row in case["turns"] for key in ("user", "assistant"))
    facts = root / "general-sft-copy-data-v2/novel-facts.jsonl"
    texts.extend("\n".join(m["text"] for m in row["messages"]) for row in records(facts))
    return texts


def unused_parts(staging, previous):
    excluded = {item["key"] for item in previous["reserved_archive_parts"].values()}
    for language in LANGUAGES:
        excluded.update(x["source"]["key"] for x in previous["training_provenance"][language]["reencoded_archive"])
    parts = {language: [] for language in LANGUAGES}
    for path in sorted(staging.glob("*.json")):
        part = read_json(path)
        job = part.get("job")
        if job and job["key"] not in excluded:
            parts[job["language"]].append(part)
    return parts


def copy_replay_prefix(writer, reference, source, language):
    packed = verified_documents(reference, source, "train", language)
    limit = source["training_provenance"][language]["replay_prefix_tokens"]
    rows = int(packed.ends.searchsorted(limit, side="right"))
    if rows < 1 or packed.ends[rows - 1] != limit:
        raise ValueError(f"Invalid matched replay boundary for {language}")
    for row in range(rows):
        writer.copy(packed.tokens(row), packed.index["hash"][row].tobytes())
    return limit


def pack_curated(root, language, first, parts, archived, rng, writer, tokenizer, needed, upper, seen, overlap):
    sources = []
    narrative = 0
    for source in curated_sources(root, language, first, parts, archived, rng):
        goal = min(needed, writer.tokens + source.max_ids)
        if source.genre == "filtered_narrative":
            goal = min(goal, writer.tokens + NARRATIVE_WEB_LIMIT - narrative)
        if goal <= writer.tokens:
            continue
        start = writer.tokens
        item = write_curated(source, writer, tokenizer, language, goal, upper, seen, overlap)
        sources.append({**item, "offset_tokens": start})
        if source.genre == "filtered_narrative":
            narrative += item["tokens"]
        print(f"{source.name}: +{item['tokens']:,}; {writer.tokens:,}/{needed:,} IDs", flush=True)
        if writer.tokens >= needed:
            break
    return sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--mixture", choices=MIXTURES, default="web")
    args = parser.parse_args()
    root = args.root.resolve()
    output, _ = probe_paths(root, args.mixture)
    story = args.mixture == "story-dialogue"
    if output.exists():
        raise FileExistsError(output)
    os.environ.setdefault("RAYON_NUM_THREADS", "10")
    config = read_config(CONFIG)
    target = config["pretrain"]["max_tokens"]
    specials = config["tokenizer"]["special_ids"]
    old_root = root / "corpus-149m-replay-1b"
    old_manifest = read_json(old_root / "manifest.json")
    verification = read_json(old_root / "verification.json")
    if (not verification["passed"] or verification["cumulative_targets"] != INITIAL_TOKENS
            or verification["manifest_sha256"] != artifact_hash(old_root / "manifest.json")):
        raise ValueError("The preceding billion-token corpus is unverified")
    tokenizer_path = root / "tokenizer-149m-zh75/tokenizer.json"
    tokenizer = load_tokenizer(tokenizer_path)
    old_corpus = BilingualCorpus(old_root, config, tokenizer_path)
    archived_path = Path("tokenizer/tokenizer.json")
    staging = root / "corpus-1b-staging"
    if artifact_hash(archived_path) != read_json(staging / "identity.json")["tokenizer"]:
        raise ValueError("The archived text requires its original tokenizer")
    archived = load_tokenizer(archived_path)
    parts = unused_parts(staging, old_manifest)
    texts = heldout_texts(root, old_root, old_manifest, tokenizer)
    overlap = EvaluationOverlap(texts)
    heldout = {digest(canonical(text)) for text in texts}
    seen = set(heldout)
    first_root = root / "corpus-story-dialogue-149m-zh75"
    first = read_json(first_root / "manifest.json")
    history = [first_root, root / "corpus-149m-continued-zh75", old_root]
    web_root, _ = probe_paths(root, "web")
    if story:
        web = read_json(web_root / "manifest.json")
        web_check = read_json(web_root / "verification.json")
        if (not web_check["passed"] or web_check["training_targets"] != target
                or web_check["manifest_sha256"] != artifact_hash(web_root / "manifest.json")):
            raise ValueError("The matched webpage corpus has not been verified")
        history.append(web_root)
    for past in history:
        manifest = read_json(past / "manifest.json")
        for language in LANGUAGES:
            packed = verified_documents(past, manifest, "train", language)
            seen.update(key.tobytes() for key in packed.index["hash"])
    stage = Path(tempfile.mkdtemp(prefix=f"{output.name}-building-", dir=root))
    print(f"Packing in {stage}", flush=True)
    total = math.ceil(target / old_corpus.length)
    old_total = old_manifest["stage_training_targets"] // old_corpus.length
    zh, old_zh = old_corpus._zh_count(total), old_corpus._zh_count(old_total)
    seqs, old_seqs = {"zh": zh, "en": total - zh}, {"zh": old_zh, "en": old_total - old_zh}
    rng = np.random.default_rng(1120)
    train, provenance = {}, {}
    for language in LANGUAGES:
        needed = seqs[language] * old_corpus.length + 1
        if story:
            web_record = web["streams"]["train"][language]
            if artifact_hash(web_root / web_record["file"]) != web_record["sha256"]:
                raise ValueError(f"Invalid matched webpage stream for {language}")
            capacity = (web_record["tokens"] - 1) // old_corpus.length
            needed = capacity * old_corpus.length + 1
            upper = (capacity + 1) * old_corpus.length
        for record in (old_manifest["streams"]["validation"][language], old_manifest["fresh_validation"][language]):
            base = old_root / record["file"]
            if artifact_hash(base) != record["sha256"]:
                raise ValueError(f"Validation checksum failed: {base}")
            for p in (base, base.with_suffix(".docs")):
                shutil.copyfile(p, stage / p.name)
        with build_stream(stage / f"train.{language}.u32", specials) as writer:
            if story:
                replay = copy_replay_prefix(writer, web_root, web, language)
            else:
                replay = write_replay(writer, old_corpus.streams["train"][language],
                                      verified_documents(old_root, old_manifest, "train", language),
                                      old_seqs[language], tokenizer, round(needed * REPLAY_FRACTION),
                                      overlap, old_corpus.length, rng)
            print(f"{language}: {replay:,} replay IDs", flush=True)
            if story:
                sources = pack_curated(root, language, first, parts[language], archived, rng, writer, tokenizer,
                                       needed, upper, seen, overlap)
            else:
                sources = []
                source_limit = 30_000_000 if language == "zh" else 15_000_000
                for part in parts[language]:
                    docs = staged_documents(staging, part)
                    rows = rng.permutation(len(docs.index))
                    item = write_new_text(docs.texts(archived, rows), writer, tokenizer, language,
                                          min(source_limit, needed - writer.tokens), seen, overlap)
                    sources.append({**item, "source": part["job"]})
                    print(f"{part['job']['key']}: +{item['tokens']:,}; {writer.tokens:,}/{needed:,} IDs", flush=True)
                    if writer.tokens >= needed:
                        break
            if writer.tokens < needed:
                raise ValueError(f"Insufficient unseen {language} IDs: {writer.tokens:,}/{needed:,}")
        train[language] = writer.record()
        source_key = "curated_sources" if story else "unused_archive_sources"
        provenance[language] = {"replay_prefix_tokens": replay, source_key: sources}
    manifest = {"purpose": "149M continued pretraining from 1B for a fixed-SFT comparison",
                "vocab_size": tokenizer.get_vocab_size(), "eos_id": specials["eos"], "dtype": "uint32_le",
                "tokenizer_sha256": artifact_hash(tokenizer_path), "init_pretraining_tokens": INITIAL_TOKENS,
                "stage_training_targets": target, "previous_manifest_sha256": verification["manifest_sha256"],
                "streams": {"train": train, "validation": old_manifest["streams"]["validation"]},
                "fresh_validation": old_manifest["fresh_validation"], "training_provenance": provenance}
    if story:
        manifest.update(mixture=args.mixture, matched_web_manifest_sha256=web_check["manifest_sha256"])
    atomic_json(stage / "manifest.json", manifest)
    for language, record in train.items():
        binary = stage / record["file"]
        check_stream(binary, record, manifest["vocab_size"], manifest["eos_id"])
        check_documents(binary, record, heldout, overlap, tokenizer, manifest["eos_id"])
    corpus = BilingualCorpus(stage, config, tokenizer_path)
    corpus.require_training_sequences(total)
    replayed = {lang: record_fraction(corpus, seqs[lang], lang, provenance[lang]["replay_prefix_tokens"])
                for lang in LANGUAGES}
    if story and replayed != web_check["replay_targets_before_last_partial_batch"]:
        raise ValueError("The story and webpage branches did not sample the same replay prefix")
    del corpus
    atomic_json(stage / "verification.json", {
        "passed": True, "manifest_sha256": artifact_hash(stage / "manifest.json"),
        "training_targets": target, "cumulative_targets": INITIAL_TOKENS + target,
        "replay_targets_before_last_partial_batch": replayed,
        "train_sequences_by_language": seqs,
    })
    stage.rename(output)
    print(f"Verified and published {output}", flush=True)


if __name__ == "__main__":
    main()
