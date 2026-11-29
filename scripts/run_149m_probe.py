"""Continue the 149M model, rerun both matched SFT stages, and evaluate the arms."""

import argparse
import ctypes
import json
import msvcrt
import os
from pathlib import Path

from scripts.probe_149m_settings import CONFIG, INITIAL_TOKENS, MIXTURES, OLD_CHECKPOINT, OLD_RUN, probe_paths
from scripts.run_149m_replay import complete_training, now, run_child, write_status
from scripts.train_bpe import artifact_hash, records
from scripts.train_dense import checkpoints, read_config


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def archive_incomplete(path):
    stamp = now().replace(":", "-")
    path.rename(path.with_name(f"{path.name}-incomplete-{stamp}"))


def matched_sft(root, run, status, phase, baseline, data, initial, weights_name):
    output = run / phase
    reference = read_json(root / "runs" / baseline / "manifest.json")
    dataset = root / data
    tokenizer = root / "tokenizer-149m-zh75/tokenizer.json"
    replay = root / "corpus-story-dialogue-149m-zh75"
    expected = {"tokenizer_sha256": tokenizer, "train_sha256": dataset / "train.jsonl",
                "validation_sha256": dataset / "validation.jsonl", "replay_manifest_sha256": replay / "manifest.json"}
    if any(reference[key] != artifact_hash(path) for key, path in expected.items()):
        raise ValueError(f"Reference SFT inputs changed for {phase}")
    final = output / weights_name
    if output.exists():
        if final.is_file() and (output / "metrics.jsonl").is_file():
            events = list(records(output / "metrics.jsonl"))
            if events and events[-1]["event"] == "complete" and events[-1]["step"] == reference["planned_steps"]:
                return final
        archive_incomplete(output)
    arguments = ["scripts.train_cafe_sft", "--config", "configs/dense_149m.toml", "--tokenizer", tokenizer,
                 "--data", dataset, "--replay-corpus", replay, "--init-weights", initial, "--output", output]
    for key in ("seed", "epochs", "batch_size", "micro_batch_size", "lr_decay_steps", "peak_learning_rate",
                "replay_fraction", "fact_loss_share"):
        if key in reference:
            arguments.extend((f"--{key.replace('_', '-')}", reference[key]))
    if weights_name.startswith("epoch-"):
        arguments.append("--save-each-epoch")
    run_child(arguments, run, f"{phase}.log", phase, status)
    if not final.is_file():
        raise FileNotFoundError(final)
    return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--mixture", choices=MIXTURES, default="web")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    data, run = probe_paths(root, args.mixture)
    prior = root / "runs" / OLD_RUN / OLD_CHECKPOINT
    previous_sft = read_json(root / "runs/general-sft-copy-v2-1250/manifest.json")
    if artifact_hash(prior) != previous_sft["init_weights_sha256"]:
        raise ValueError("The starting base weights differ from the control arm")
    tokenizer = root / "tokenizer-149m-zh75/tokenizer.json"
    manifest = read_json(data / "manifest.json")
    verification = read_json(data / "verification.json")
    target = read_config(CONFIG)["pretrain"]["max_tokens"]
    if (not verification["passed"] or verification["manifest_sha256"] != artifact_hash(data / "manifest.json")
            or verification["training_targets"] != target or verification["cumulative_targets"] != INITIAL_TOKENS + target
            or manifest["tokenizer_sha256"] != artifact_hash(tokenizer) or manifest.get("mixture", "web") != args.mixture):
        raise ValueError("Expected the verified short pretraining corpus")
    run.mkdir(parents=True, exist_ok=True)
    if (run / "launcher.json").exists() and not args.resume:
        raise FileExistsError(f"Use --resume for {run}")
    os.environ.setdefault("TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT", "128")
    with (run / "launcher.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        awake = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
        status = {"launcher_pid": os.getpid(), "started_at": now(), "stage_tokens": target,
                  "initial_tokens": INITIAL_TOKENS, "target_cumulative_tokens": INITIAL_TOKENS + target,
                  "keep_system_awake": awake, "mixture": args.mixture}
        try:
            train = run / "pretrain"
            if not complete_training(train, target):
                resume = bool(checkpoints(train))
                if train.exists() and not resume:
                    archive_incomplete(train)
                arguments = ["scripts.train_dense", "--config", CONFIG, "--data", data, "--tokenizer", tokenizer,
                             "--init-weights", prior, "--output", train]
                if resume:
                    arguments.append("--resume")
                run_child(arguments, run, "pretrain.log", "pretraining", status)
            weights = train / f"weights-{target}.pt"
            if not complete_training(train, target) or not weights.is_file():
                raise RuntimeError("The continuation did not finish or publish its final weights")
            facts = matched_sft(root, run, status, "facts", "general-sft-copy-v2-1250", "general-sft-copy-data-v2",
                                weights, "epoch-2.pt")
            chat = matched_sft(root, run, status, "state", "order-state-sft-v1", "order-state-sft-data-v1",
                               facts, "best.pt")
            report = run / "evaluation.json"
            if not report.is_file():
                run_child(["scripts.evaluate_149m_probe", "--root", root, "--mixture", args.mixture],
                          run, "evaluation.log", "evaluating", status)
            outcomes = read_json(report)
            status.update(state="complete", finished_at=now(), weights=str(weights), chat_weights=str(chat),
                          evaluation=str(report), paired_changes=outcomes["paired_changes"],
                          rollout_recap_changes=outcomes["rollout_recap_changes"])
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
