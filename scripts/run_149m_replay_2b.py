"""Pack verified replay sources, extend the 149M base to 2B, and score it."""

import argparse
import ctypes
import math
import msvcrt
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from dense_llm.data import BilingualCorpus
from scripts.prepare_149m_replay import LANGUAGES, read_json, verified_documents
from scripts.prepare_pretraining_corpus import atomic_json
from scripts.probe_149m_settings import probe_paths
from scripts.run_149m_probe import archive_incomplete
from scripts.run_149m_replay import WORKSPACE, complete_training, now, run_child, write_status
from scripts.train_bpe import artifact_hash
from scripts.train_dense import checkpoints, read_config
from scripts.verify_pretraining_corpus import check_stream


CONFIG = WORKSPACE / "configs/dense_149m_replay_2b.toml"
INITIAL_TOKENS = 1_120_000_000
BRANCH = "web"
SOURCES = (
    "corpus-story-dialogue-149m-zh75",
    "corpus-149m-replay-1b",
    "corpus-149m-probe-1120m-story-dialogue",
)
CHUNK_SIZE = 16 * 2**20


def source_manifest(path, tokenizer_hash):
    receipt = read_json(path / "verification.json")
    manifest_path = path / "manifest.json"
    manifest = read_json(manifest_path)
    if (not receipt["passed"] or receipt["manifest_sha256"] != artifact_hash(manifest_path)
            or manifest["tokenizer_sha256"] != tokenizer_hash):
        raise ValueError(f"Unverified source or incompatible tokenizer: {path}")
    return manifest, receipt["manifest_sha256"]


def pack_training_stream(stage, sources, language, heldout, vocab, eos):
    binary = stage / f"train.{language}.u32"
    index = binary.with_suffix(".docs")
    tokens = documents = 0
    segments = []
    with binary.open("xb") as out, index.open("xb") as out_index:
        for root, manifest, digest in sources:
            record = manifest["streams"]["train"][language]
            path = root / record["file"]
            index_path = path.with_suffix(".docs")
            if artifact_hash(index_path) != record["document_index_sha256"]:
                raise ValueError(f"Invalid document index: {path}")
            packed = verified_documents(root, manifest, "train", language)
            if any(key.tobytes() in heldout for key in packed.index["hash"]):
                raise ValueError(f"Training overlaps validation in {path}")
            del packed
            check_stream(path, record, vocab, eos)
            with path.open("rb") as inp, index_path.open("rb") as inp_index:
                shutil.copyfileobj(inp, out, CHUNK_SIZE)
                shutil.copyfileobj(inp_index, out_index, CHUNK_SIZE)
            segments.append({"source": root.name, "manifest_sha256": digest,
                             "offset_tokens": tokens, "tokens": record["tokens"]})
            tokens += record["tokens"]
            documents += record["documents"]
            print(f"{language}: checked and copied {root.name} ({record['tokens']:,} IDs)", flush=True)
    record = {"file": binary.name, "tokens": tokens, "bytes": binary.stat().st_size,
              "documents": documents, "sha256": artifact_hash(binary),
              "document_index_sha256": artifact_hash(index)}
    return record, segments


def prepare(root, data, config, tokenizer):
    target = config["pretrain"]["max_tokens"]
    if data.exists():
        manifest, _ = source_manifest(data, artifact_hash(tokenizer))
        if (manifest["stage_training_targets"] != target
                or manifest["init_pretraining_tokens"] != INITIAL_TOKENS):
            raise ValueError(f"Existing corpus has an unexpected training budget: {data}")
        return
    tok_hash = artifact_hash(tokenizer)
    sources = [(root / name, *source_manifest(root / name, tok_hash)) for name in SOURCES]
    reference, old, _ = sources[1]
    vocab, eos = old["vocab_size"], old["eos_id"]
    stage = Path(tempfile.mkdtemp(prefix=f"{data.name}-building-", dir=root))
    heldout = set()
    for split in (old["streams"]["validation"], old["fresh_validation"]):
        for language, record in split.items():
            path = reference / record["file"]
            index = path.with_suffix(".docs")
            check_stream(path, record, vocab, eos)
            if artifact_hash(index) != record["document_index_sha256"]:
                raise ValueError(f"Invalid validation document index: {path}")
            docs = verified_documents(reference, {"streams": {"validation": split}}, "validation", language)
            heldout.update(key.tobytes() for key in docs.index["hash"])
            del docs
            for item in (path, index):
                shutil.copyfile(item, stage / item.name)

    streams, provenance = {}, {}
    for language in LANGUAGES:
        streams[language], provenance[language] = pack_training_stream(stage, sources, language, heldout, vocab, eos)
    atomic_json(stage / "manifest.json", {
        "purpose": "149M continuation from the 1.12B web branch to 2B using replay and story-dialogue text",
        "dtype": old["dtype"], "eos_id": eos, "vocab_size": vocab, "tokenizer_sha256": tok_hash,
        "init_pretraining_tokens": INITIAL_TOKENS, "stage_training_targets": target,
        "streams": {"train": streams, "validation": old["streams"]["validation"]},
        "fresh_validation": old["fresh_validation"], "training_provenance": provenance,
    })
    corpus = BilingualCorpus(stage, config, tokenizer)
    corpus.require_training_sequences(math.ceil(target / corpus.length))
    del corpus
    atomic_json(stage / "verification.json", {
        "passed": True, "manifest_sha256": artifact_hash(stage / "manifest.json"),
        "training_targets": target, "cumulative_targets": INITIAL_TOKENS + target,
        "checked_holdout_document_hashes": len(heldout),
    })
    stage.rename(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    config = read_config(CONFIG)
    target = config["pretrain"]["max_tokens"]
    run = root / "runs/pretrain-149m-replay-2b"
    train = run / "pretrain"
    data = root / "corpus-149m-replay-2b"
    _, branch = probe_paths(root, BRANCH)
    initial = branch / "pretrain/weights-120000000.pt"
    tokenizer = root / "tokenizer-149m-zh75/tokenizer.json"
    semantic_reference = read_json(root / "evaluations/base-semantics-v2.json")
    if semantic_reference["arms"]["web-1.12b"]["weights_sha256"] != artifact_hash(initial):
        raise ValueError("Starting weights must match the 1.12B web base evaluated on the frozen benchmark")
    os.environ.setdefault("TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT", "128")
    run.mkdir(parents=True, exist_ok=True)
    with (run / "launcher.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        awake = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
        status = {"launcher_pid": os.getpid(), "started_at": now(), "state": "preparing",
                  "initial_tokens": INITIAL_TOKENS, "stage_tokens": target,
                  "target_cumulative_tokens": INITIAL_TOKENS + target, "keep_system_awake": awake,
                  "initial_weights": str(initial), "initial_branch": BRANCH, "data": str(data)}
        write_status(run, status)
        try:
            prepare(root, data, config, tokenizer)
            weights = train / f"weights-{target}.pt"
            if not complete_training(train, target):
                resume = bool(checkpoints(train))
                if train.exists() and not resume:
                    archive_incomplete(train)
                command = ["scripts.train_dense", "--config", CONFIG, "--data", data, "--tokenizer", tokenizer,
                           "--init-weights", initial, "--output", train]
                if resume:
                    command.append("--resume")
                run_child(command, run, "pretrain.log", "pretraining", status)
            if not complete_training(train, target) or not weights.is_file():
                raise RuntimeError("The 2B training checkpoint was not published")
            report = run / "base-semantics-v2.json"
            if not report.exists():
                run_child(["scripts.evaluate_base_semantics", "--root", root, "--device", "cpu",
                           "--checkpoint", weights, "--output", report], run, "evaluation.log", "evaluating", status)
            evaluation = read_json(report)
            if (evaluation["cases_sha256"] != semantic_reference["cases_sha256"]
                    or evaluation["arms"]["2b"]["weights_sha256"] != artifact_hash(weights)):
                raise ValueError("Final evaluation does not match the benchmark or 2B checkpoint")
            status.update(state="complete", finished_at=now(), weights=str(weights), evaluation=str(report),
                          semantic_summary=evaluation["arms"]["2b"]["summary"])
            write_status(run, status)
        except BaseException as error:
            status.update(state="failed", finished_at=now(), error=str(error))
            write_status(run, status)
            raise
        finally:
            if awake:
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == "__main__":
    main()
