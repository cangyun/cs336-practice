"""Fit a chat model using labeled assistant tokens and optional pretraining replay."""

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from dense_llm.chat import IGNORE_INDEX, encode_messages
from dense_llm.data import BilingualCorpus
from dense_llm.model import DenseDecoder
from scripts.train_bpe import artifact_hash, load_tokenizer, records
from scripts.train_dense import learning_rate, make_optimizer, read_config, report


def prepare_examples(path, tokenizer, special, context):
    examples = []
    for row in records(path):
        ids, labels = encode_messages(row["messages"], tokenizer, special)
        if len(ids) > context or all(label == IGNORE_INDEX for label in labels[1:]):
            raise ValueError(f"Invalid supervised example {row['id']}")
        examples.append((ids, labels, row.get("task") == "fact"))
    if not examples:
        raise ValueError(f"No supervised examples in {path}")
    return examples


def batches(examples, batch_size, pad, order):
    for offset in range(0, len(order), batch_size):
        items = [examples[i] for i in order[offset:offset + batch_size]]
        width = max(len(ids) for ids, _, _ in items) - 1
        x = torch.full((len(items), width), pad, dtype=torch.long)
        y = torch.full((len(items), width), IGNORE_INDEX, dtype=torch.long)
        for row, (ids, labels, _) in enumerate(items):
            x[row, :len(ids) - 1] = torch.tensor(ids[:-1])
            y[row, :len(labels) - 1] = torch.tensor(labels[1:])
        supervised = int((y != IGNORE_INDEX).sum())
        yield x, y, supervised, torch.tensor([is_fact for _, _, is_fact in items], dtype=torch.bool)


def loss_sum(model, x, y, device, row_weights=None):
    x, y = x.to(device), y.to(device)
    mask = y != IGNORE_INDEX
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = model(x, logit_positions=mask)
        if row_weights is None:
            return F.cross_entropy(logits.float(), y[mask], reduction="sum")
        token_weights = row_weights.to(device)[:, None].expand_as(y)[mask]
        return (F.cross_entropy(logits.float(), y[mask], reduction="none") * token_weights).sum()


def backward_microbatches(model, x, y, device, token_count, micro_batch_size, weights=None):
    total = torch.zeros((), device=device)
    for start in range(0, x.size(0), micro_batch_size):
        rows = slice(start, start + micro_batch_size)
        row_weights = None if weights is None else weights[rows]
        loss = loss_sum(model, x[rows], y[rows], device, row_weights)
        (loss / token_count).backward()
        total += loss.detach()
    return total


def fact_multiplier(examples, share):
    counts = [0, 0]
    for _, labels, is_fact in examples:
        counts[is_fact] += sum(label != IGNORE_INDEX for label in labels[1:])
    ordinary, factual = counts
    if not ordinary or not factual:
        raise ValueError("Fact weighting requires both factual and other supervised examples")
    return share * ordinary / ((1 - share) * factual)


def fact_batch_weights(labels, facts, supervised, multiplier):
    factual = int(((labels != IGNORE_INDEX) & facts[:, None]).sum())
    mass = factual * multiplier + supervised - factual
    # Keep each batch's total supervised weight fixed relative to its replay tokens.
    scale = supervised / mass
    weights = torch.where(facts, multiplier * scale, scale)
    return weights, factual * multiplier * scale


def replay_batch(corpus, first, count):
    sequences = math.ceil(count / corpus.length)
    rows = torch.from_numpy(corpus.training_batch(first, sequences))
    width = min(count, corpus.length)
    labels = rows[:, 1:width + 1].clone()
    labels[-1, count - (sequences - 1) * corpus.length:] = IGNORE_INDEX
    return rows[:, :width], labels, sequences


@torch.inference_mode()
def validation(model, examples, batch_size, pad, device):
    model.eval()
    total_loss = torch.zeros((), device=device)
    count = 0
    for x, y, supervised, _ in batches(examples, batch_size, pad, list(range(len(examples)))):
        total_loss += loss_sum(model, x, y, device)
        count += supervised
    return float(total_loss) / count


def write_model(path, model, epoch, step):
    partial = path.with_suffix(".pt.part")
    weights = {name: tensor.detach().to(device="cpu", dtype=torch.bfloat16)
               for name, tensor in model.state_dict().items()}
    torch.save({"model": weights, "epoch": epoch, "step": step}, partial)
    partial.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "tokenizer", "init-weights", "data", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--micro-batch-size", type=int, help="Rows to backpropagate at a time within an optimizer update")
    parser.add_argument("--peak-learning-rate", type=float, default=1.8e-4)
    parser.add_argument("--lr-decay-steps", type=int,
                        help="End the cosine decay at this update and hold the minimum learning rate afterward")
    parser.add_argument("--seed", type=int, default=149)
    parser.add_argument("--save-each-epoch", action="store_true")
    parser.add_argument("--replay-corpus", type=Path)
    parser.add_argument("--replay-fraction", type=float, default=0.0,
                        help="Share of loss-bearing tokens used for raw pretraining replay")
    parser.add_argument("--fact-loss-share", type=float, default=0.0,
                        help="Nominal share of supervised weight allocated to fact answers")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if (args.epochs < 1 or args.batch_size < 1 or
            not math.isfinite(args.peak_learning_rate) or args.peak_learning_rate <= 0):
        raise ValueError("The SFT budget and learning rate must be positive")
    if not 0 <= args.replay_fraction < 1 or bool(args.replay_corpus) != bool(args.replay_fraction):
        parser.error("Set a replay corpus and a fraction strictly between zero and one together")
    if not 0 <= args.fact_loss_share < 1:
        parser.error("The fact loss share must be in [0, 1)")
    micro_batch_size = args.batch_size if args.micro_batch_size is None else args.micro_batch_size
    if not 1 <= micro_batch_size <= args.batch_size:
        parser.error("The microbatch must be positive and no larger than the optimizer batch")
    args.output.mkdir(parents=True)
    config = read_config(args.config)
    settings = dict(config["pretrain"])
    settings["peak_learning_rate"] = args.peak_learning_rate
    settings["min_learning_rate"] = args.peak_learning_rate / 10
    settings["weight_decay"] = .03
    tokenizer = load_tokenizer(args.tokenizer)
    special = config["tokenizer"]["special_ids"]
    if tokenizer.get_vocab_size() != config["model"]["vocab_size"] or any(
        tokenizer.token_to_id(f"<|{name}|>") != token_id for name, token_id in special.items()
    ):
        raise ValueError("The tokenizer does not match the configured model")
    pad = special["pad"]
    max_length = config["model"]["max_sequence_length"]
    train_path, val_path = (args.data / f"{name}.jsonl" for name in ("train", "validation"))
    train = prepare_examples(train_path, tokenizer, special, max_length)
    valid = prepare_examples(val_path, tokenizer, special, max_length)
    fact_weight = fact_multiplier(train, args.fact_loss_share) if args.fact_loss_share else None
    replay = BilingualCorpus(args.replay_corpus, config, args.tokenizer) if args.replay_corpus else None
    total_updates = math.ceil(len(train) / args.batch_size) * args.epochs
    decay_steps = total_updates if args.lr_decay_steps is None else args.lr_decay_steps
    if not 1 <= decay_steps <= total_updates:
        parser.error("Learning-rate decay must end between the first and final updates")
    settings["warmup_updates"] = min(64, max(1, decay_steps // 20))
    device = torch.device(args.device)
    if device.type == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("The CUDA SFT run requires BF16")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    with torch.device(device):
        model = DenseDecoder(config["model"])
    checkpoint = torch.load(args.init_weights, map_location="cpu", mmap=True, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    del checkpoint
    optimizer = make_optimizer(model, settings, device)

    manifest = {
        "init_weights": str(args.init_weights), "init_weights_sha256": artifact_hash(args.init_weights),
        "train_sha256": artifact_hash(train_path), "validation_sha256": artifact_hash(val_path),
        "tokenizer_sha256": artifact_hash(args.tokenizer), "seed": args.seed,
        "epochs": args.epochs, "batch_size": args.batch_size, "assistant_only": True,
        "micro_batch_size": micro_batch_size,
        "peak_learning_rate": settings["peak_learning_rate"], "warmup_steps": settings["warmup_updates"],
        "training_dialogues": len(train), "validation_dialogues": len(valid), "planned_steps": total_updates,
    }
    if replay:
        manifest.update(replay_fraction=args.replay_fraction, replay_manifest_sha256=replay.manifest_sha256)
    if fact_weight is not None:
        manifest.update(fact_loss_share=args.fact_loss_share, fact_token_multiplier=fact_weight)
    if args.lr_decay_steps is not None:
        manifest["lr_decay_steps"] = decay_steps
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    step, best = 0, float("inf")
    total_supervised = total_replayed = replay_cursor = 0
    weighted_fact_total = 0.0
    replay_ratio = args.replay_fraction / (1 - args.replay_fraction)
    started = time.perf_counter()
    with (args.output / "metrics.jsonl").open("w", encoding="utf-8") as log:
        baseline = validation(model, valid, micro_batch_size, pad, device)
        report(log, event="eval", epoch=0, step=0, assistant_ce=baseline)
        for epoch in range(1, args.epochs + 1):
            model.train()
            ce_sum = torch.zeros((), device=device)
            tokens = 0
            for x, y, supervised, facts in batches(train, args.batch_size, pad, rng.permutation(len(train))):
                step += 1
                lr = learning_rate(min(step, decay_steps), decay_steps, settings)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                total_supervised += supervised
                replay_count = int(total_supervised * replay_ratio) - total_replayed
                token_count = supervised + replay_count
                weights = None
                if fact_weight is not None:
                    weights, weighted_facts = fact_batch_weights(y, facts, supervised, fact_weight)
                    weighted_fact_total += weighted_facts
                summed = backward_microbatches(model, x, y, device, token_count, micro_batch_size, weights)
                if replay_count:
                    old_x, old_y, sequences = replay_batch(replay, replay_cursor, replay_count)
                    backward_microbatches(model, old_x, old_y, device, token_count, micro_batch_size)
                    replay_cursor += sequences
                    total_replayed += replay_count
                torch.nn.utils.clip_grad_norm_(model.parameters(), settings["clip_grad_norm"],
                                               error_if_nonfinite=True)
                optimizer.step()
                ce_sum += summed
                tokens += supervised
                if step == 1 or step % 50 == 0:
                    report(log, event="train", epoch=epoch, step=step, assistant_ce=float(ce_sum) / tokens)
            score = validation(model, valid, micro_batch_size, pad, device)
            if not math.isfinite(score):
                raise FloatingPointError("Non-finite SFT validation loss")
            report(log, event="eval", epoch=epoch, step=step, assistant_ce=score)
            if args.save_each_epoch:
                write_model(args.output / f"epoch-{epoch}.pt", model, epoch, step)
            if score < best:
                best = score
                write_model(args.output / "best.pt", model, epoch, step)
        fact_stats = ({"fact_effective_supervised_share": weighted_fact_total / total_supervised}
                      if fact_weight is not None else {})
        report(log, event="complete", step=step, best_assistant_ce=best,
               assistant_tokens=total_supervised, replay_tokens=total_replayed,
               wall_seconds=time.perf_counter() - started, **fact_stats)


if __name__ == "__main__":
    main()
