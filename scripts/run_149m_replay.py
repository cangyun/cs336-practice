"""Train the verified 149M replay mixture and evaluate the saved base checkpoints."""

import argparse
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

from scripts.train_bpe import artifact_hash
from scripts.train_dense import read_config


WORKSPACE = Path(__file__).resolve().parents[1]
CONFIG = WORKSPACE / "configs/dense_149m_replay_1b.toml"
PROBES = WORKSPACE / "configs/fluency_149m_prompts.jsonl"


def write_status(run, status):
    path = run / "launcher.json"
    temporary = path.with_suffix(".json.part")
    temporary.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def run_child(arguments, run, log_name, phase, status):
    command = [sys.executable, "-X", "utf8", "-u", "-m", *map(str, arguments)]
    with (run / log_name).open("ab") as log:
        child = subprocess.Popen(command, cwd=WORKSPACE, stdout=log, stderr=subprocess.STDOUT)
        status.update(state=phase, child_pid=child.pid, command=command, changed_at=now())
        write_status(run, status)
        code = child.wait()
    if code:
        raise RuntimeError(f"{phase} process exited with code {code}. See {run / log_name}")


def complete_training(run, expected):
    path = run / "metrics.jsonl"
    if not path.is_file():
        return False
    with path.open(encoding="utf-8") as metrics:
        last = None
        for line in metrics:
            if line.strip():
                last = json.loads(line)
    return last is not None and last.get("event") == "complete" and last.get("tokens") == expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    data = root / "corpus-149m-replay-1b"
    run = root / "runs/pretrain-149m-replay-1b"
    initial = root / "runs/pretrain-149m-zh75"
    separate = root / "runs/continued-149m-zh75/weights-98238464.pt"
    tokenizer = root / "tokenizer-149m-zh75/tokenizer.json"
    manifest_path = data / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    verified = json.loads((data / "verification.json").read_text(encoding="utf-8"))
    config = read_config(CONFIG)
    expected = config["pretrain"]["max_tokens"]
    if (
        not verified["passed"] or verified["manifest_sha256"] != artifact_hash(manifest_path)
        or verified["training_targets"] != expected or verified["cumulative_targets"] != 1_000_000_000
        or manifest["evaluation_probes_sha256"] != artifact_hash(PROBES)
        or manifest["tokenizer_sha256"] != artifact_hash(tokenizer)
    ):
        raise ValueError("The data, evaluation prompts and training target must match the verified corpus")

    run.mkdir(parents=True, exist_ok=True)
    if any(run.iterdir()) and not args.resume:
        raise FileExistsError(f"Use --resume for the existing run at {run}")
    lock = run / "launcher.lock"
    with lock.open("x", encoding="utf-8") as file:
        file.write(f"{os.getpid()}\n")
    awake = False
    status = {"launcher_pid": os.getpid(), "started_at": now(), "stage_tokens": expected,
              "initial_tokens": manifest["init_pretraining_tokens"],
              "target_cumulative_tokens": verified["cumulative_targets"]}
    try:
        if sys.platform == "win32":
            awake = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
        status["keep_system_awake"] = awake
        if not complete_training(run, expected):
            command = ["scripts.train_dense", "--config", CONFIG, "--data", data, "--tokenizer", tokenizer,
                       "--init-weights", initial / "step-00005000.pt", "--output", run]
            if args.resume:
                command += ["--resume"]
            run_child(command, run, "training.log", "training", status)
        if not complete_training(run, expected):
            raise RuntimeError("The trainer exited without reaching the verified token target")
        final = run / f"weights-{expected}.pt"
        report = run / "fluency-evaluation.json"
        if not report.exists():
            run_child([
                "scripts.evaluate_149m_fluency", "--config", CONFIG, "--data", data, "--tokenizer", tokenizer,
                "--probes", PROBES, "--output", report,
                "--weights", "first-327.68M", initial / "weights-327680000.pt",
                "--weights", "separate-425.92M", separate,
                "--weights", "replay-500M", run / "weights-172320000.pt",
                "--weights", "replay-750M", run / "weights-422320000.pt",
                "--weights", "replay-1000M", final,
            ], run, "fluency-evaluation.log", "evaluating", status)
        if not report.is_file() or not final.is_file():
            raise RuntimeError("The final checkpoint and evaluation report were not published")
        status.update(state="complete", finished_at=now(), weights=str(final), evaluation=str(report))
        write_status(run, status)
    except BaseException as error:
        status.update(state="failed", finished_at=now(), error=str(error))
        write_status(run, status)
        raise
    finally:
        if awake:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        lock.unlink()


if __name__ == "__main__":
    main()
