"""Pack fresh continuation data while preserving the preceding validation streams."""

import argparse
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import unicodedata
import zipfile

import numpy as np
import pyarrow.parquet as parquet

from dense_llm.data import BilingualCorpus
from scripts.prepare_pretraining_corpus import EvaluationOverlap, atomic_json, canonical, digest
from scripts.prepare_story_dialogue_corpus import CONTACT, CONTROL_MARKER, conversation, write_document
from scripts.sample_bpe_corpus import text_and_bytes
from scripts.train_bpe import artifact_hash, batches, load_tokenizer, records
from scripts.train_dense import read_config
from scripts.verify_pretraining_corpus import check_documents, check_stream


LANGUAGES = ("zh", "en")
DOCUMENT_DTYPE = [("count", "<u4"), ("hash", "V32")]
STORY = re.compile(r"小说|短篇|故事|叙事|写一段情节|人物经历")
SERVICE = re.compile(r"服务员|餐厅|店员|咖啡|顾客|点餐|点单|订座|酒店|前台|预约|退订|菜单")
STORY_OPENING = re.compile(r"开头\s*[:：]\s*(.*?)\s*续写\s*[:：]\s*$", re.S)
OUTLINE = re.compile(r"^\s*(?:[-*]\s|\d+[.、]\s*|#{1,6}\s)", re.M)
ASSISTANT_IDENTITY = re.compile(r"(?:作为|我是|我是个|我只是|毕竟是)(?:一个|一名)?\s*(?:AI\b|人工智能|语言模型)", re.I)
WEB_BOILERPLATE = re.compile(r"点击(?:这里|阅读|下载|收藏)|欢迎转载|版权声明|原文链接|本章完|手机阅读|上一章|下一章|求月票|ICP备|广告|百度网盘")
NARRATIVE_ACTION = re.compile(r"说道|回过头|看见|门口|回到|转身|走进|问道|笑着|点点头|心里|走过来|拉开|起身|忙着")
NARRATIVE_TIME = re.compile(r"那天|第二天|当时|后来|昨晚|记得|小时候|那时候|回忆|有一次|那晚|某天|突然")
DIRECT_SPEECH = re.compile(r"(?:说|回答|问|喊|笑道|答道)[，,：:\s]*[“「『]")
WEB_ARTICLE = re.compile(r"记者|通讯员|讯[（(]|新华社|中新社|本文来源|小编|本文将|欢迎阅读|点击|新闻|广告|元宇宙|数据统计|如何在")
EN_BOOK_BOUNDARY = re.compile(r"(?:END OF (?:THE |THIS )?PROJECT GUTENBERG|\*\*\* END OF)", re.I)


def read_docs(root, manifest, split, language):
    record = manifest["streams"][split][language]
    binary = root / record["file"]
    path = binary.with_suffix(".docs")
    if artifact_hash(path) != record["document_index_sha256"]:
        raise ValueError(f"Invalid document index checksum: {path}")
    docs = np.fromfile(path, dtype=DOCUMENT_DTYPE)
    if len(docs) != record["documents"] or int(docs["count"].sum()) != record["tokens"]:
        raise ValueError(f"Invalid document index sequence lengths: {path}")
    return binary, docs


def decode_docs(binary, docs, engine, selected):
    ends = docs["count"].cumsum(dtype=np.int64)
    token_ids = np.memmap(binary, dtype="<u4", mode="r")
    for chunk in batches(iter(selected), 256):
        rows = [token_ids[int(ends[i] - docs["count"][i]):ends[i] - 1].tolist() for i in chunk]
        yield from engine.decode_batch(rows, skip_special_tokens=False)


def render_turns(turns, language, content_key, role_key):
    clean = [turn for turn in turns if isinstance(turn.get(content_key), str) and turn[content_key].strip()]
    if len(clean) < 4:
        return ""
    return conversation([turn[content_key] for turn in clean], language, [turn[role_key] for turn in clean])


def conversations_from_parquet(path, genre):
    file = parquet.ParquetFile(path)
    # Reading a whole row group avoids a nested-page slicing bug in older PyArrow.
    for group in range(file.num_row_groups):
        for row in file.read_row_group(group, columns=["conversations"]).to_pylist():
            turns = row["conversations"]
            if genre == "story":
                for index in range(1, len(turns)):
                    text = turns[index]["content"]
                    if (turns[index]["role"] == "assistant" and STORY.search(turns[index - 1]["content"])
                            and 250 <= len(text) <= 8000 and ("\n\n" in text or "“" in text)
                            and not OUTLINE.search(text)):
                        yield text
            elif len(turns) >= 4 and (genre != "service" or SERVICE.search(turns[0]["content"])):
                if all(len(turn["content"]) <= 380 and not ASSISTANT_IDENTITY.search(turn["content"]) for turn in turns):
                    yield render_turns(turns, "zh", "content", "role")


def book_chunks(text):
    text = EN_BOOK_BOUNDARY.split(text, maxsplit=1)[0]
    paragraphs = re.split(r"\n\s*\n", text)
    chunk = []
    length = 0
    for paragraph in paragraphs:
        paragraph = " ".join(paragraph.split())
        if not paragraph:
            continue
        if length + len(paragraph) > 6200 and length >= 1200:
            candidate = "\n\n".join(chunk)
            if candidate.count('"') + candidate.count("“") * 2 >= 6:
                yield candidate
            chunk, length = [], 0
        if len(paragraph) <= 6200:
            chunk.append(paragraph)
            length += len(paragraph)
    candidate = "\n\n".join(chunk)
    if len(candidate) >= 1200 and candidate.count('"') + candidate.count("“") * 2 >= 6:
        yield candidate


def source_texts(source, args):
    kind = source["kind"]
    if kind in ("web_narrative", "web_narrative_extended"):
        root = args.web_corpus
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if artifact_hash(args.web_tokenizer) != manifest["tokenizer_sha256"]:
            raise ValueError("The web reference tokenizer differs from the original corpus")
        engine = load_tokenizer(args.web_tokenizer)
        binary, docs = read_docs(root, manifest, "train", "zh")
        chosen = np.flatnonzero((docs["count"] >= 350) & (docs["count"] <= 3200))
        np.random.default_rng(42).shuffle(chosen)
        for text in decode_docs(binary, docs, engine, chosen):
            quotes = text.count("“") + text.count("「") + text.count("『")
            actions = len(NARRATIVE_ACTION.findall(text))
            if WEB_BOILERPLATE.search(text):
                continue
            if kind == "web_narrative":
                if quotes >= 3 and actions >= 4:
                    yield text
            elif actions >= 2 and not WEB_ARTICLE.search(text[:450]):
                times = len(NARRATIVE_TIME.findall(text))
                if times >= 2 or (quotes >= 1 and (times >= 1 or DIRECT_SPEECH.search(text))):
                    yield text
        return

    path = args.sources / source["file"]
    if kind == "lccc":
        with gzip.open(path, "rt", encoding="utf-8") as file:
            for line in file:
                turns = json.loads(line)
                if len(turns) >= 4:
                    yield conversation(turns, "zh")
    elif kind in ("story", "daily", "service"):
        yield from conversations_from_parquet(path, kind)
    elif kind == "ccstories":
        for row in records(path):
            prompt, completion = row["messages"][:2]
            opening = STORY_OPENING.search(prompt["content"])
            if opening and completion["role"] == "assistant":
                yield opening.group(1) + completion["content"]
    elif kind in ("crosswoz", "multiwoz", "risawoz"):
        with zipfile.ZipFile(path) as archive:
            with archive.open(source["entry"]) as file:
                data = json.load(file)
        if kind == "crosswoz":
            for row in data.values():
                yield render_turns(row["messages"], "zh", "content", "role")
        elif kind == "multiwoz":
            for row in data:
                if row["data_split"] == "train":
                    yield render_turns(row["turns"], "en", "utterance", "speaker")
        else:
            for row in data:
                turns = [
                    {"role": role, "text": turn[key]}
                    for turn in row["dialogue"]
                    for role, key in (("user", "user_utterance"), ("system", "system_utterance"))
                ]
                yield render_turns(turns, "zh", "text", "role")
    elif kind == "pg19":
        for batch in parquet.ParquetFile(path).iter_batches(batch_size=4, columns=["text"], use_threads=False):
            for text in batch.column(0).to_pylist():
                yield from book_chunks(text)
    else:
        raise ValueError(f"Unknown source type: {kind}")


def eligible(source, args, seen, overlap, stats):
    for raw in source_texts(source, args):
        stats["rows_read"] += 1
        text = unicodedata.normalize("NFC", raw).strip()
        if not text_and_bytes(text, source["language"], source.get("min_bytes", 96)):
            stats["text_filter"] += 1
            continue
        if CONTACT.search(text) or CONTROL_MARKER.search(text):
            stats["contact_or_markup"] += 1
            continue
        normalized = canonical(text)
        key = digest(normalized)
        if key in seen:
            stats["exact_duplicate"] += 1
        elif overlap.matches(normalized, key):
            stats["near_holdout"] += 1
        else:
            seen.add(key)
            yield text, key


def pack_language(stage, lang, args, sources, engine, eos, controls, seen, overlap, previous=None):
    path = stage / f"train.{lang}.u32"
    index = path.with_suffix(".docs")
    tokens = documents = 0
    segments = {}
    if previous is not None:
        binary = args.from_stage / previous["file"]
        if artifact_hash(binary) != previous["sha256"]:
            raise ValueError(f"Invalid staged stream checksum: {binary}")
        shutil.copyfile(binary, path)
        shutil.copyfile(binary.with_suffix(".docs"), index)
        tokens, documents = previous["tokens"], previous["documents"]
    with path.open("ab") as out, index.open("ab") as idx:
        for source in sources:
            if source["language"] != lang:
                continue
            stats = Counter()
            start = tokens
            count = 0
            for batch in batches(eligible(source, args, seen, overlap, stats), 256):
                for (_, key), encoding in zip(batch, engine.encode_batch_fast(
                    [text for text, _ in batch], add_special_tokens=False
                )):
                    tokens += write_document(out, idx, encoding.ids, key, eos, controls)
                    count += 1
                    if tokens - start >= source["limit_tokens"]:
                        break
                if tokens - start >= source["limit_tokens"]:
                    break
            documents += count
            segments[source["id"]] = {"offset_tokens": start, "tokens": tokens - start,
                                      "documents": count, "rejections": dict(stats)}
            print(f"{source['id']}: {tokens - start:,} IDs across {count:,} documents", flush=True)
    record = {"file": path.name, "tokens": tokens, "documents": documents, "bytes": path.stat().st_size,
              "sha256": artifact_hash(path), "document_index_sha256": artifact_hash(index)}
    return record, segments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("config", "tokenizer", "sources", "source-list", "previous", "web-corpus",
                  "web-tokenizer", "probe-file", "output"):
        parser.add_argument(f"--{field}", required=True, type=Path)
    parser.add_argument("--from-stage", type=Path, help="Append to a previously packed but undersized stage")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    os.environ.setdefault("RAYON_NUM_THREADS", "8")
    config = read_config(args.config)
    specials = config["tokenizer"]["special_ids"]
    eos = specials["eos"]
    tokenizer = load_tokenizer(args.tokenizer)
    previous_path = args.previous / "manifest.json"
    previous = json.loads(previous_path.read_text(encoding="utf-8"))
    previous_hash = artifact_hash(previous_path)
    receipt = json.loads((args.previous / "verification.json").read_text(encoding="utf-8"))
    tok_hash = artifact_hash(args.tokenizer)
    if (tok_hash != previous["tokenizer_sha256"] or not receipt["passed"] or
            receipt["manifest_sha256"] != previous_hash):
        raise ValueError("An unchanged tokenizer and verified preceding corpus are required")
    sources = json.loads(args.source_list.read_text(encoding="utf-8"))
    filenames = {source["file"] for source in sources if "file" in source}
    raw = {name: artifact_hash(args.sources / name) for name in sorted(filenames)}
    stage = Path(tempfile.mkdtemp(prefix=f"{args.output.name}-building-", dir=args.output.parent))

    seen_base = set()
    heldout = []
    for split in ("train", "validation"):
        for lang in LANGUAGES:
            binary, docs = read_docs(args.previous, previous, split, lang)
            seen_base.update(x.tobytes() for x in docs["hash"])
            if split == "validation":
                if artifact_hash(binary) != previous["streams"][split][lang]["sha256"]:
                    raise ValueError("The preceding validation stream hash changed")
                heldout.extend(decode_docs(binary, docs, tokenizer, range(len(docs))))
                for path in (binary, binary.with_suffix(".docs")):
                    shutil.copyfile(path, stage / path.name)
    probe_hash = artifact_hash(args.probe_file)
    probes = {row["prompt"] for row in records(args.probe_file)}
    overlap = EvaluationOverlap([*heldout, *sorted(probes)])
    seen = set(seen_base)
    train, provenance, staged = {}, {}, None
    if args.from_stage is not None:
        staged = json.loads((args.from_stage / "manifest.json").read_text(encoding="utf-8"))
        if (staged["tokenizer_sha256"] != tok_hash or staged["previous_manifest_sha256"] != previous_hash or
                staged["evaluation_probe_sha256"] != probe_hash):
            raise ValueError("Staged data does not match the tokenizer, prior corpus or evaluation prompts")
        for lang in LANGUAGES:
            _, docs = read_docs(args.from_stage, staged, "train", lang)
            seen.update(row.tobytes() for row in docs["hash"])
        provenance.update(staged["training_provenance"])
        if provenance.keys() & {source["id"] for source in sources}:
            raise ValueError("Supplemental source IDs must differ from staged source IDs")
        raw = staged["source_files_sha256"] | raw
    for lang in LANGUAGES:
        train[lang], local = pack_language(
            stage, lang, args, sources, tokenizer, eos, set(specials.values()), seen, overlap,
            staged["streams"]["train"][lang] if staged else None,
        )
        provenance.update(local)
    manifest = {
        "purpose": "Fresh continuation pretraining with unchanged bilingual validation",
        "vocab_size": tokenizer.get_vocab_size(), "eos_id": eos, "dtype": "uint32_le",
        "tokenizer_sha256": tok_hash, "previous_manifest_sha256": previous_hash,
        "evaluation_probe_sha256": probe_hash,
        "streams": {"train": train, "validation": previous["streams"]["validation"]},
        "sources": (staged["sources"] if staged else []) + sources,
        "source_files_sha256": raw, "training_provenance": provenance,
    }
    atomic_json(stage / "manifest.json", manifest)
    corpus = BilingualCorpus(stage, config, args.tokenizer)
    length = corpus.length
    targets = config["pretrain"]["max_tokens"]
    corpus.require_training_sequences(targets // length)
    batch_sequences = config["pretrain"]["micro_batch_size"] * config["pretrain"]["gradient_accumulation_steps"]
    corpus.training_batch(targets // length - batch_sequences, batch_sequences)
    del corpus
    verified = set(seen_base)
    sampled = 0
    for lang in LANGUAGES:
        binary = stage / train[lang]["file"]
        check_stream(binary, train[lang], manifest["vocab_size"], eos)
        sampled += check_documents(binary, train[lang], verified, overlap, tokenizer, eos)
    atomic_json(stage / "verification.json", {
        "passed": True, "manifest_sha256": artifact_hash(stage / "manifest.json"),
        "verified_training_targets": targets, "unchanged_validation_streams": 2,
        "previous_document_hashes_checked": len(seen_base), "frozen_probe_prompts": len(probes),
        "sampled_roundtrips": sampled,
    })
    stage.rename(args.output)
    print(f"Published verified continuation corpus at {args.output}", flush=True)


if __name__ == "__main__":
    main()
