"""Build deterministic UTF-8 training and validation samples from public shards."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
import io
import json
from pathlib import Path
import random
import re
import tomllib
from urllib.parse import quote

import pyarrow.parquet as parquet
import regex
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


SOURCES = {
    "zh": ("opencsg/chinese-fineweb-edu", "784f118864c0741ce32aa74d9588795bdf1a896b",
           (("Skypile", 0.50), ("cci2", 0.30), ("IndustryCorpus", 0.20))),
    "en": ("HuggingFaceFW/fineweb-edu", "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
           (("sample/10BT", 1.00),)),
}
HUB = "https://huggingface.co"
MIB = 2**20
LETTER = regex.compile(r"\p{L}")
SCRIPTS = {"zh": (regex.compile(r"\p{Han}"), 0.50),
           "en": (regex.compile(r"\p{Latin}"), 0.85)}
INVALID_TEXT = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffd]")


class RemoteParquet(io.RawIOBase):
    """Seekable PyArrow input that rejects a server response to the wrong range."""

    def __init__(self, session, url, size):
        super().__init__()
        self.session, self.url, self.size = session, url, size
        self.offset = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=io.SEEK_SET):
        origin = {io.SEEK_SET: 0, io.SEEK_CUR: self.offset, io.SEEK_END: self.size}[whence]
        self.offset = origin + offset
        if self.offset < 0:
            raise ValueError("negative parquet file offset")
        return self.offset

    def read(self, size=-1):
        if size < 0:
            raise ValueError("unbounded reads are disabled for dataset shards")
        stop = min(self.size, self.offset + size)
        buffer = bytearray()
        while self.offset < stop:
            end = min(stop, self.offset + 16 * MIB) - 1
            expected = f"bytes {self.offset}-{end}/{self.size}"
            with self.session.get(
                self.url,
                params={"download": "true", "slice": f"{self.offset}-{end}"},
                headers={"Range": f"bytes={self.offset}-{end}"},
                stream=True,
                timeout=(10, 45),
            ) as response:
                response.raise_for_status()
                if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                    raise OSError(f"Server did not return {expected}")
                piece = response.content
            if len(piece) != end - self.offset + 1:
                raise OSError("Incomplete Parquet range")
            buffer.extend(piece)
            self.offset = end + 1
        return bytes(buffer)


def text_and_bytes(text, language, min_bytes):
    if not isinstance(text, str):
        return None
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if INVALID_TEXT.search(text):
        return None
    raw = text.encode("utf-8")
    if not min_bytes <= len(raw) <= 65_536:
        return None
    sample = text[:2048]
    count = len(LETTER.findall(sample))
    script, threshold = SCRIPTS[language]
    if count < 24 or len(script.findall(sample)) < count * threshold:
        return None
    return text, raw


def validation_split(document_digest):
    return int.from_bytes(document_digest[:8], "big") % 100 == 0


def rows_from_shard(session, url, item, rng, observed_groups):
    with RemoteParquet(session, url, item["size"]) as reader:
        source = parquet.ParquetFile(reader, buffer_size=8 * MIB, pre_buffer=False)
        groups = list(range(source.num_row_groups))
        rng.shuffle(groups)
        for group in groups:
            observed_groups.append(group)
            for batch in source.iter_batches(
                batch_size=256, row_groups=[group], columns=["text"], use_threads=False
            ):
                yield from batch.column(0).to_pylist()


def sample_language(language, budget, config, destination):
    dataset, revision, partitions = SOURCES[language]
    seed = config["pretrain"]["seed"]
    rng = random.Random(f"{seed}/{language}")
    counters = {split: {"documents": 0, "utf8_bytes": 0}
                for split in ("train", "validation")}
    files = {split: destination / f"{split}.{language}.jsonl" for split in counters}
    partials = {split: path.with_suffix(".jsonl.part") for split, path in files.items()}
    seen = set()
    checks = []
    min_bytes = config["data"]["min_document_bytes"]
    with requests.Session() as session, partials["train"].open("wb") as train, partials["validation"].open("wb") as val:
        session.mount("https://", HTTPAdapter(max_retries=Retry(
            total=2, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504],
        )))
        output = {"train": train, "validation": val}
        cumulative_target = 0
        for index, (partition, fraction) in enumerate(partitions):
            cumulative_target += round(budget * fraction)
            target = budget if index == len(partitions) - 1 else cumulative_target
            tree = session.get(f"{HUB}/api/datasets/{dataset}/tree/{revision}/{partition}",
                               params={"limit": 100}, timeout=(10, 25))
            tree.raise_for_status()
            candidates = sorted((item for item in tree.json() if item["path"].endswith(".parquet")),
                                key=lambda item: item["path"])
            rng.shuffle(candidates)
            shard_budget = max(1, (target - counters["train"]["utf8_bytes"]) // 3)
            for item in candidates:
                if counters["train"]["utf8_bytes"] >= target:
                    break
                shard_target = min(target, counters["train"]["utf8_bytes"] + shard_budget)
                if target - shard_target <= 3 * 65_536:
                    shard_target = target
                groups = []
                record = {"path": item["path"], "row_groups": groups}
                checks.append(record)
                url = f"{HUB}/datasets/{dataset}/resolve/{revision}/{quote(item['path'])}"
                try:
                    with closing(rows_from_shard(session, url, item, rng, groups)) as rows:
                        for value in rows:
                            candidate = text_and_bytes(value, language, min_bytes)
                            if candidate is None:
                                continue
                            text, raw = candidate
                            digest = hashlib.sha256(raw).digest()
                            if digest in seen:
                                continue
                            seen.add(digest)
                            split = "validation" if validation_split(digest) else "train"
                            output[split].write(json.dumps(text, ensure_ascii=False).encode() + b"\n")
                            counters[split]["documents"] += 1
                            counters[split]["utf8_bytes"] += len(raw)
                            if counters["train"]["utf8_bytes"] >= shard_target:
                                break
                except (requests.RequestException, OSError) as error:
                    record["error_type"] = type(error).__name__
                progress = counters["train"]["utf8_bytes"] / MIB
                print(f"{language} {item['path']}: {progress:.1f}/{budget / MIB:.1f} MiB", flush=True)
            if counters["train"]["utf8_bytes"] < target:
                raise RuntimeError(f"{language}/{partition}: not enough usable text for {target} bytes")
    if counters["validation"]["documents"] < 100:
        raise RuntimeError(f"{language}: insufficient validation documents")
    for split, path in files.items():
        partials[split].replace(path)
        with path.open("rb") as content:
            counters[split]["file_sha256"] = hashlib.file_digest(content, "sha256").hexdigest()
    return {"language": language, "dataset": dataset, "revision": revision,
            "shards": checks, **counters}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/dense_782m.toml"))
    parser.add_argument("--output", type=Path, default=Path("data/tokenizer/corpus"))
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    planning = config["tokenizer"]
    total = planning["training_sample_bytes"]
    zh = round(total * planning["chinese_byte_fraction"])
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(sample_language, language, quota, config, args.output)
                   for language, quota in (("zh", zh), ("en", total - zh))]
        manifest = {
            "seed": config["pretrain"]["seed"],
            "validation_split": "first 8 bytes of document SHA-256 modulo 100 equals zero",
            "exact_document_deduplication": "SHA-256 by language after text cleanup",
            "target_training_utf8_bytes": total,
            "languages": [entry.result() for entry in futures],
        }
    path = args.output / "sample_manifest.json"
    temporary = path.with_suffix(".json.part")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    print("BPE corpus ready:", path, flush=True)


if __name__ == "__main__":
    main()
