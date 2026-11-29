"""Narrative and dialogue sources for the matched 149M continuation."""

from collections import Counter
from dataclasses import dataclass
import gzip
from itertools import islice
import json
from pathlib import Path
from typing import Iterable
import unicodedata

from pyarrow import parquet

from scripts.prepare_149m_replay import book_source, staged_documents, web_text
from scripts.prepare_continued_corpus import DIRECT_SPEECH, NARRATIVE_ACTION, NARRATIVE_TIME, WEB_ARTICLE, WEB_BOILERPLATE
from scripts.prepare_pretraining_corpus import canonical, digest
from scripts.prepare_story_dialogue_corpus import CONTACT, CONTROL_MARKER, conversation, source_rows, stable_bucket
from scripts.sample_bpe_corpus import text_and_bytes
from scripts.train_bpe import artifact_hash, batches


TINY_ZH_SHA256 = "1ce9e3a9c385d81339b45d30d709d3b8c1c2d71a3a8bac57bb7dca564d731b1e"
TINY_ZH_URL = ("https://huggingface.co/datasets/RobinChen2001/TinyStories-Zh-2M/resolve/"
               "7601b862e5b2fbf60e83d7b27b8bd8017f105e70/data/train-00002-of-00003.parquet")
NARRATIVE_WEB_LIMIT = 16_000_000
LCCC_FULL_SHA256 = "0eaf3b39e1f54c414c3c75a8319f89c8a98b4bc6f91913b051a0b849e7d3326f"
LCCC_URL = ("https://huggingface.co/datasets/silver/lccc/resolve/"
            "5bd582fa28cd7143f2f9c852e08e23089d677c44/lccc_large.jsonl.gz")
LCCC_NEW_START = 6_341_423


@dataclass
class Source:
    name: str
    genre: str
    synthetic: bool
    max_ids: int
    minimum_bytes: int
    texts: Iterable[str]
    provenance: dict


def path_record(path):
    return {"file": str(path), "sha256": artifact_hash(path)}


def local_dialogues(spec, cache):
    rejected = {group for _, group in source_rows(spec, cache, "validation") if group is not None}
    for text, group in source_rows(spec, cache, "train"):
        if group not in rejected:
            yield text


def lccc(path, start=0, minimum_turns=4):
    with gzip.open(path, "rt", encoding="utf-8") as file:
        for row in islice(file, start, None):
            turns = json.loads(row)
            if len(turns) >= minimum_turns:
                yield conversation(turns, "zh")


def narrative_pages(texts):
    for raw in texts:
        text = web_text(raw, "zh")
        if not text or WEB_ARTICLE.search(text[:450]) or WEB_BOILERPLATE.search(text):
            continue
        if len(NARRATIVE_ACTION.findall(text)) >= 2:
            quotes = text.count("“") + text.count("「") + text.count("『")
            times = len(NARRATIVE_TIME.findall(text))
            if times >= 2 or (quotes and (times or DIRECT_SPEECH.search(text))):
                yield text


def tiny_stories(path):
    for batch in parquet.ParquetFile(path).iter_batches(batch_size=1024, columns=["text"], use_threads=False):
        for text in batch.column(0).to_pylist():
            if stable_bucket(canonical(text), 100) != 0:
                yield text


def curated_sources(root, language, first, parts, archived, rng):
    cache = root / "corpus-story-dialogue-v1-sources"
    by_id = {source["id"]: source for source in first["sources"]}
    continued = root / "continued-149m-work/sources"
    if language == "zh":
        natural = by_id["natural_zh"]
        yield Source("naturalconv_remaining", "human_dialogue", False, 1_200_000, 90, local_dialogues(natural, cache),
                     {**path_record(cache / "natural.json"), "source": natural["urls"]["natural.json"]})
        base = cache / "lccc-train.jsonl.gz"
        start = first["source_segments"]["train"]["lccc_zh"]["rejections"]["rows_read"]
        yield Source("lccc_base_remaining", "human_dialogue", False, 36_000_000, 90, lccc(base, start),
                     {**path_record(base), "start_row": start, "source": by_id["lccc_zh"]["urls"][base.name]})
        later = continued / "lccc-large-next.jsonl.gz"
        yield Source("lccc_large_later", "collected_dialogue", False, 7_000_000, 90, lccc(later), path_record(later))
        full = root / "continuation-story-dialogue-sources/lccc-large-full.jsonl.gz"
        details = path_record(full)
        if details["sha256"] != LCCC_FULL_SHA256:
            raise ValueError("The complete LCCC file does not match the publisher checksum")
        yield Source("lccc_large_unprocessed_tail", "collected_dialogue", False, 30_000_000, 90,
                     lccc(full, LCCC_NEW_START, minimum_turns=3), {**details, "source": LCCC_URL, "start_row": LCCC_NEW_START})
        for part in parts:
            packed = staged_documents(root / "corpus-1b-staging", part)
            selected = (packed.index["count"] >= 350) & (packed.index["count"] <= 3200)
            rows = selected.nonzero()[0]
            rng.shuffle(rows)
            yield Source(part["job"]["key"], "filtered_narrative", False, 4_500_000, 420,
                         narrative_pages(packed.texts(archived, rows)), part["job"])
        tiny = root / "continuation-story-dialogue-sources/tinyzh-train-00002.parquet"
        details = path_record(tiny)
        if details["sha256"] != TINY_ZH_SHA256:
            raise ValueError("Translated story shard does not match the publisher checksum")
        yield Source("tinystories_zh_new_shard", "synthetic_story", True, 85_000_000, 160,
                     tiny_stories(tiny), {**details, "source": TINY_ZH_URL})
        return
    for name in ("daily_en", "empathy_en", "topical_en", "bst_en"):
        spec = by_id[name]
        yield Source(f"{name}_remaining", "human_dialogue", False, 1_200_000, 90, local_dialogues(spec, cache),
                     {"files": [path_record(cache / f) for f in spec["files"]["train"]], "sources": spec["urls"]})
    books = [continued / "pg19-train-0.parquet",
             root / "replay-149m-work/sources/train-00001-of-00023-2b13c68dbeba63b5.parquet"]
    for i, book in enumerate(books):
        yield Source(f"pg19_{i}_remaining", "dialogue_rich_book", False, 18_000_000, 500, book_source(book),
                     path_record(book))
    simple = by_id["simple_en"]
    yield Source("simplestories_en_remaining", "synthetic_story", True, 28_000_000, 160,
                 local_dialogues(simple, cache),
                 {"files": [path_record(cache / f) for f in simple["files"]["train"]], "sources": simple["urls"]})


def write_curated(source, writer, tokenizer, language, needed, upper, seen, overlap):
    stats = Counter()
    before = writer.tokens
    for chunk in batches(iter(source.texts), 256):
        filtered, local_keys = [], set()
        for raw in chunk:
            stats["read"] += 1
            cleaned = text_and_bytes(unicodedata.normalize("NFC", raw), language, source.minimum_bytes)
            if cleaned is None or CONTACT.search(cleaned[0]) or CONTROL_MARKER.search(cleaned[0]):
                stats["filtered"] += 1
                continue
            text = cleaned[0]
            norm = canonical(text)
            key = digest(norm)
            if key in seen or key in local_keys:
                stats["duplicate"] += 1
            elif overlap.matches(norm, key):
                stats["heldout"] += 1
            else:
                local_keys.add(key)
                filtered.append((text, key))
        encodings = tokenizer.encode_batch_fast([text for text, _ in filtered], add_special_tokens=False)
        for (_, key), encoded in zip(filtered, encodings, strict=True):
            if writer.tokens + len(encoded.ids) + 1 > upper:
                continue
            writer.add(encoded.ids, key)
            seen.add(key)
            if writer.tokens >= needed:
                break
        if writer.tokens >= needed:
            break
    return {"source_id": source.name, "genre": source.genre, "synthetic": source.synthetic,
            "tokens": writer.tokens - before, "filters": dict(stats), "source": source.provenance}
