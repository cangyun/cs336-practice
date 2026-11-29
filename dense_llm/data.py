"""Deterministic bilingual batches without replacement within each token stream."""

from fractions import Fraction
import hashlib
import json
from pathlib import Path

import numpy as np


class TokenStream:
    def __init__(self, root, record, sequence_length, seed):
        filename = Path(record["file"])
        if filename.name != record["file"]:
            raise ValueError("Stream files must be inside the packed corpus directory")
        path = root / filename
        dtype = np.dtype("<u4")
        size = record["tokens"] * dtype.itemsize
        if size != record["bytes"] or path.stat().st_size != size:
            raise ValueError(f"Invalid stream length: {path}")
        self.tokens = np.memmap(path, dtype=dtype, mode="r")
        self.length = sequence_length
        self.capacity = (len(self.tokens) - 1) // sequence_length
        self.order = np.random.default_rng(seed).permutation(self.capacity)
        self.positions = np.arange(sequence_length + 1)

    def batch(self, first, count):
        if first < 0 or first + count > self.capacity:
            raise ValueError(f"Requested {first + count:,} sequences from a stream with {self.capacity:,}")
        starts = self.order[first:first + count, None] * self.length
        return self.tokens[starts + self.positions].astype(np.int64)


class BilingualCorpus:
    def __init__(self, root, config, tokenizer_path):
        root = Path(root)
        manifest_bytes = (root / "manifest.json").read_bytes()
        self.manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
        manifest = json.loads(manifest_bytes)
        settings = config["model"]
        if manifest["dtype"] != config["data"]["storage_dtype"] or manifest["dtype"] != "uint32_le":
            raise ValueError("The packed corpus and config must both use little-endian uint32")
        if manifest["vocab_size"] != settings["vocab_size"]:
            raise ValueError("Packed corpus vocabulary does not match the model")
        if manifest["eos_id"] != config["tokenizer"]["special_ids"]["eos"]:
            raise ValueError("Packed corpus uses an unexpected EOS ID")
        with Path(tokenizer_path).open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        if manifest["tokenizer_sha256"] != digest:
            raise ValueError("Packed corpus was encoded with a different tokenizer")
        mix = config["data"]["language_fractions"]
        self.zh_fraction = Fraction(str(mix["zh"]))
        if not 0 < self.zh_fraction < 1 or self.zh_fraction + Fraction(str(mix["en"])) != 1:
            raise ValueError("The two language fractions must be positive and add up to one")
        self.length = settings["max_sequence_length"]
        self.seed = config["pretrain"]["seed"]
        self.streams = {
            split: {
                language: TokenStream(root, manifest["streams"][split][language], self.length,
                                      np.random.SeedSequence([self.seed, split_id, lang_id]))
                for lang_id, language in enumerate(("zh", "en"))
            }
            for split_id, split in enumerate(("train", "validation"))
        }

    def _zh_count(self, sequence_count):
        return sequence_count * self.zh_fraction.numerator // self.zh_fraction.denominator

    def require_training_sequences(self, total):
        zh = self._zh_count(total)
        required = {"zh": zh, "en": total - zh}
        available = {language: stream.capacity for language, stream in self.streams["train"].items()}
        if any(required[language] > available[language] for language in required):
            raise ValueError(f"Insufficient packed sequences, required {required}, available {available}")

    def training_batch(self, first, count):
        zh_first = self._zh_count(first)
        zh_count = self._zh_count(first + count) - zh_first
        streams = self.streams["train"]
        rows = np.concatenate((
            streams["zh"].batch(zh_first, zh_count),
            streams["en"].batch(first - zh_first, count - zh_count),
        ))
        order = np.random.default_rng(np.random.SeedSequence([self.seed, first])).permutation(count)
        return rows[order]
