"""Paths and starting checkpoint for the short 149M pretraining comparison."""

from pathlib import Path


CONFIG = Path("configs/dense_149m_probe_1120m.toml")
CORPUS_NAME = "corpus-149m-probe-1120m"
EXPERIMENT = "pretrain-149m-probe-1120m"
OLD_RUN = "pretrain-149m-replay-1b"
OLD_CHECKPOINT = "weights-672320000.pt"
INITIAL_TOKENS = 1_000_000_000
MIXTURES = ("web", "story-dialogue")


def probe_paths(root, mixture):
    suffix = "-story-dialogue" if mixture == "story-dialogue" else ""
    return root / f"{CORPUS_NAME}{suffix}", root / "runs" / f"{EXPERIMENT}{suffix}"
