"""Fit byte-level BPE and evaluate nested vocabulary sizes on held-out text."""

import argparse
import hashlib
from itertools import islice
import json
import math
import os
from pathlib import Path
import statistics
import time
import tomllib

import tokenizers
from tokenizers import AddedToken, Regex, Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel, Sequence, Split
from tokenizers.trainers import BpeTrainer


LANGUAGES = ("zh", "en")
ROUNDTRIP_CASES = (
    "猫娘正在写代码。",
    "繁體中文和简体中文一起寫。",
    "一起學 byte-level BPE，Let's go!",
    "She’s reading, and I'm listening.",
    "左  右\t空白\r\n下一行\n末尾空格  ",
    "前导零 0001234，小数 3.14159，负数 -2026。",
    "生僻字 𠮷，缸瓦罐，emoji 🐱👩‍💻🌏。",
    "预组字符 é 和分解字符 e\u0301 分别保留。",
    "def f(x):\n    return x * 2\n",
    "literal <|user|><|assistant|><|eos|><|unk|> text",
    "",
)


def make_pattern(settings):
    han, digits = settings["han_segment_max_chars"], settings["digit_segment_max_chars"]
    return (
        rf" ?\p{{Han}}{{1,{han}}}| ?[\p{{Latin}}\p{{M}}]+(?:['’][\p{{Latin}}\p{{M}}]+)?"
        rf"|\p{{Nd}}{{1,{digits}}}|(?:\r\n|[\r\n])+|[^\S\r\n]+|[^\p{{L}}\p{{M}}\p{{Nd}}\s]+|."
    )


def load_tokenizer(path):
    """Load with reserved control marker strings split when they appear as text."""
    engine = Tokenizer.from_file(str(path))
    engine.encode_special_tokens = True
    return engine


def records(path):
    with path.open(encoding="utf-8") as content:
        yield from map(json.loads, content)


def batches(iterator, size):
    while batch := list(islice(iterator, size)):
        yield batch


def fit(corpus, settings, vocabulary_size):
    specials = settings["special_ids"]
    names = [name for name, _ in sorted(specials.items(), key=lambda item: item[1])]
    engine = Tokenizer(BPE(unk_token="<|unk|>"))
    engine.pre_tokenizer = Sequence([
        Split(Regex(make_pattern(settings)), behavior="isolated"),
        ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    engine.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(
        vocab_size=vocabulary_size,
        min_frequency=settings["bpe_min_frequency"],
        initial_alphabet=ByteLevel.alphabet(),
        special_tokens=[AddedToken(f"<|{name}|>", normalized=False, special=True) for name in names],
        show_progress=False,
    )
    texts = (text for language in LANGUAGES for text in records(corpus / f"train.{language}.jsonl"))
    engine.train_from_iterator(batches(texts, 256), trainer=trainer)
    if engine.get_vocab_size() != vocabulary_size:
        raise ValueError(f"Requested {vocabulary_size} tokens, trained {engine.get_vocab_size()}")
    engine.encode_special_tokens = True
    return engine


def vocabulary_prefix(engine, size):
    """Stop at the merge that created token ID size-1, including earlier merges."""
    if size == engine.get_vocab_size():
        return engine
    specification = json.loads(engine.to_str())
    model = specification["model"]
    vocabulary = model["vocab"]
    prefix = []
    for merge in model["merges"]:
        left, right = merge if isinstance(merge, list) else merge.split(" ")
        output_id = vocabulary[left + right]
        prefix.append(merge)
        if output_id == size - 1:
            break
    else:
        raise ValueError(f"Merge log did not reach vocabulary size {size}")
    model["merges"] = prefix
    model["vocab"] = {token: idx for token, idx in vocabulary.items() if idx < size}
    candidate = Tokenizer.from_str(json.dumps(specification, ensure_ascii=False))
    candidate.encode_special_tokens = True
    if candidate.get_vocab_size() != size:
        raise ValueError("Vocabulary prefix has the wrong number of entries")
    return candidate


def check_roundtrips(engine, special_ids, texts):
    reserved = set(special_ids.values())
    result = []
    for text, encoding in zip(texts, engine.encode_batch(texts, add_special_tokens=False)):
        ids = encoding.ids
        if reserved.intersection(ids):
            raise ValueError("Plain text produced an unknown or reserved token ID")
        if engine.decode(ids, skip_special_tokens=False) != text:
            raise ValueError("Tokenizer round trip changed the original UTF-8 text")
        result.append(len(ids))
    return result


def score(engine, corpus, settings):
    special_ids = settings["special_ids"]
    for name, idx in special_ids.items():
        if engine.token_to_id(f"<|{name}|>") != idx:
            raise ValueError("Control token ID does not match the project configuration")
    vocabulary = engine.get_vocab()
    if set(vocabulary.values()) != set(range(len(vocabulary))):
        raise ValueError("Vocabulary IDs must be contiguous")
    if not set(ByteLevel.alphabet()).issubset(vocabulary):
        raise ValueError("The initial byte alphabet is incomplete")
    check_roundtrips(engine, special_ids, ROUNDTRIP_CASES)
    report = {"vocab_size": len(vocabulary), "roundtrip_examples": len(ROUNDTRIP_CASES),
              "languages": {}}
    for language in LANGUAGES:
        metrics = report["languages"][language] = {"utf8_bytes": 0, "unicode_characters": 0}
        counts = []
        for texts in batches(records(corpus / f"validation.{language}.jsonl"), 128):
            counts.extend(check_roundtrips(engine, special_ids, texts))
            metrics["utf8_bytes"] += sum(len(text.encode("utf-8")) for text in texts)
            metrics["unicode_characters"] += sum(map(len, texts))
        if not counts:
            raise ValueError(f"Missing held-out text in {language}")
        total = sum(counts)
        ordered = sorted(counts)
        metrics.update(documents=len(counts), tokens=total,
                       bytes_per_token=metrics["utf8_bytes"] / total,
                       unicode_characters_per_token=metrics["unicode_characters"] / total,
                       tokens_per_document_p50=statistics.median(counts),
                       tokens_per_document_p95=ordered[math.ceil(0.95 * len(ordered)) - 1],
                       invalid_roundtrips=0, unexpected_control_ids=0)
    return report


def artifact_hash(path):
    with path.open("rb") as content:
        return hashlib.file_digest(content, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/dense_782m.toml"))
    parser.add_argument("--corpus", type=Path, default=Path("data/tokenizer/corpus"))
    parser.add_argument("--output", type=Path, default=Path("tokenizer"))
    parser.add_argument("--candidate-dir", type=Path, default=Path("data/tokenizer/candidates"))
    parser.add_argument("--compare", type=int, default=100_000)
    parser.add_argument("--threads", type=int, default=12)
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    settings = config["tokenizer"]
    selected = settings["vocab_size"]
    storage_limit = {"uint16_le": 2**16, "uint32_le": 2**32}[config["data"]["storage_dtype"]]
    if selected != config["model"]["vocab_size"] or selected > storage_limit:
        raise ValueError("Project vocabulary must match the model and fit the configured ID storage")
    if args.compare < selected or args.threads < 1:
        raise ValueError("The comparison cap must be at least the project size and threads must be positive")
    os.environ["RAYON_NUM_THREADS"] = str(args.threads)
    manifest = json.loads((args.corpus / "sample_manifest.json").read_text(encoding="utf-8"))
    for item in manifest["languages"]:
        for split in ("train", "validation"):
            path = args.corpus / f"{split}.{item['language']}.jsonl"
            if artifact_hash(path) != item[split]["file_sha256"]:
                raise ValueError(f"Source sample hash mismatch: {path}")
    start = time.perf_counter()
    print(f"Training up to {args.compare:,} BPE tokens using {args.threads} CPU threads", flush=True)
    master = fit(args.corpus, settings, args.compare)
    training_seconds = time.perf_counter() - start
    print(f"BPE training completed in {training_seconds:.1f} seconds", flush=True)
    args.candidate_dir.mkdir(parents=True, exist_ok=True)
    sizes = {selected, args.compare}
    sizes.update(size for size in (49_152, 65_536, 80_000) if size <= args.compare)
    comparisons = []
    project_tokenizer = vocabulary_prefix(master, selected)
    for size in sorted(sizes):
        engine = project_tokenizer if size == selected else vocabulary_prefix(master, size)
        report = score(engine, args.corpus, settings)
        report["tied_embedding_parameters"] = size * config["model"]["hidden_size"]
        report["full_model_parameters_if_used"] = (
            config["model"]["expected_parameter_count"] + (size - selected) * config["model"]["hidden_size"]
        )
        comparisons.append(report)
        print(f"Validated {size:,} vocabulary entries on both held-out sets", flush=True)
        if size != selected:
            engine.save(str(args.candidate_dir / f"tokenizer-{size}.json"), pretty=False)
    args.output.mkdir(parents=True, exist_ok=True)
    tokenizer_path = args.output / "tokenizer.json"
    project_tokenizer.save(str(tokenizer_path), pretty=False)
    exports = [Path(path) for path in project_tokenizer.model.save(str(args.output))]
    persisted = load_tokenizer(tokenizer_path)
    selected_report = next(report for report in comparisons if report["vocab_size"] == selected)
    if score(persisted, args.corpus, settings) != {
        key: value for key, value in selected_report.items()
        if key not in ("tied_embedding_parameters", "full_model_parameters_if_used")
    }:
        raise ValueError("Saved tokenizer and in-memory tokenizer differ")
    manifest.update({
        "algorithm": "byte-level BPE",
        "tokenizers_version": tokenizers.__version__,
        "pretokenizer_pattern": make_pattern(settings),
        "source_corpus": manifest["languages"],
        "normalizer": None,
        "vocab_sizes": comparisons,
        "selected_vocab_size": selected,
        "training_seconds": round(training_seconds, 3),
        "artifacts_sha256": {file.name: artifact_hash(file) for file in [tokenizer_path, *exports]},
    })
    del manifest["languages"]
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("Project tokenizer written to", args.output, flush=True)


if __name__ == "__main__":
    main()
