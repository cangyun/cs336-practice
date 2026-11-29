"""Train a causal bilingual Dense decoder from packed token streams."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import time
import tomllib

import torch

from dense_llm.data import BilingualCorpus
from dense_llm.model import DenseDecoder


def read_config(path):
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    base_path = config.pop("base_config", None)
    if base_path is None:
        return config
    base = tomllib.loads(path.with_name(base_path).read_text(encoding="utf-8"))
    for section, values in config.items():
        base[section].update(values)
    return base


def learning_rate(update, total_updates, settings):
    warmup = settings["warmup_updates"]
    peak, minimum = settings["peak_learning_rate"], settings["min_learning_rate"]
    if update <= warmup:
        return peak * update / warmup
    phase = (update - warmup) / (total_updates - warmup)
    return minimum + 0.5 * (peak - minimum) * (1 + math.cos(math.pi * phase))


def make_optimizer(model, settings, device):
    if settings["optimizer"] != "adamw" or settings["decay_scope"] != "attention_and_ffn_weights":
        raise ValueError("Expected AdamW with decay on attention and SwiGLU weights only")
    decay, no_decay = [], []
    for parameter in model.parameters():
        if parameter.ndim == 2 and parameter is not model.embedding.weight:
            decay.append(parameter)
        else:
            no_decay.append(parameter)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": settings["weight_decay"]},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=settings["peak_learning_rate"],
        betas=tuple(settings["betas"]),
        eps=settings["adam_epsilon"],
        fused=device.type == "cuda",
    )


def objective(model, sequences, valid_tokens, z_coefficient, device, use_bf16):
    rows = torch.from_numpy(sequences).to(device)
    precision = torch.autocast(device.type, dtype=torch.bfloat16) if use_bf16 else nullcontext()
    with precision:
        logits = model(rows[:, :-1])
    logits = logits.flatten(0, 1)[:valid_tokens].float()
    labels = rows[:, 1:].reshape(-1)[:valid_tokens]
    log_z = logits.logsumexp(dim=-1)
    targets = logits.gather(1, labels.unsqueeze(1)).squeeze(1)
    ce = (log_z - targets).sum()
    z_loss = log_z.square().sum() * z_coefficient if z_coefficient else ce.new_zeros(())
    return ce, z_loss


@torch.no_grad()
def evaluate(model, corpus, count, micro_batch, device, use_bf16):
    model.eval()
    results = {}
    for language, stream in corpus.streams["validation"].items():
        loss = torch.zeros((), device=device)
        for first in range(0, count, micro_batch):
            size = min(micro_batch, count - first)
            ce, _ = objective(model, stream.batch(first, size), size * corpus.length, 0, device, use_bf16)
            loss += ce
        ce = float(loss) / (count * corpus.length)
        if not math.isfinite(ce):
            raise FloatingPointError(f"Nonfinite validation CE for {language}")
        results[language] = ce
    model.train()
    return results


def checkpoints(output):
    return sorted(output.glob("step-[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9].pt"))


def write_checkpoint(output, model, optimizer, step, tokens, keep, device):
    path = output / f"step-{step:08d}.pt"
    temporary = path.with_suffix(".pt.part")
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "tokens": tokens,
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }, temporary)
    temporary.replace(path)
    for earlier in checkpoints(output)[:-keep]:
        earlier.unlink()


def write_weight_snapshot(output, model, milestone, step, tokens):
    path = output / f"weights-{milestone}.pt"
    temporary = path.with_suffix(".pt.part")
    weights = {name: value.detach().to(device="cpu", dtype=torch.bfloat16)
               for name, value in model.state_dict().items()}
    torch.save({"model": weights, "step": step, "tokens": tokens}, temporary)
    temporary.replace(path)


def restore_checkpoint(output, model, optimizer, device):
    paths = checkpoints(output)
    if not paths:
        raise FileNotFoundError(f"No pretrained checkpoints at {output}")
    state = torch.load(paths[-1], map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda_rng"], device)
    return state["step"], state["tokens"]


def save_run_info(output, identity, resume):
    path = output / "run.json"
    if resume:
        if json.loads(path.read_text(encoding="utf-8")) != identity:
            raise ValueError("Resume requires the same model, data, and training configuration")
    else:
        output.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as file:
            json.dump(identity, file, indent=2)
            file.write("\n")


def report(log, **event):
    line = json.dumps(event, allow_nan=False)
    log.write(line + "\n")
    log.flush()
    print(line, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/dense_782m.toml"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=Path("tokenizer/tokenizer.json"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--stop-after-updates", type=int)
    parser.add_argument("--validation-sequences", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--init-weights", type=Path,
                        help="Load model weights for a new stage with a fresh optimizer")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    config = read_config(args.config)
    training = config["pretrain"]
    if (training["schedule"] != "cosine" or training["precision"] != "bf16"
            or training["parameter_dtype"] != "fp32"
            or training["activation_checkpointing"] not in ("none", "per_block")):
        raise ValueError("Expected BF16/FP32 cosine pretraining with optional block checkpointing")
    model_settings = config["model"]
    micro_batch = training["micro_batch_size"]
    length = model_settings["max_sequence_length"]
    batch_tokens = micro_batch * training["gradient_accumulation_steps"] * length
    total_updates = math.ceil(training["max_tokens"] / batch_tokens)
    milestone_updates = math.ceil(training["milestone_tokens"] / batch_tokens)
    stop = args.stop_after_updates if args.stop_after_updates is not None else milestone_updates
    eval_count = args.validation_sequences
    if eval_count is None:
        eval_count = config["data"]["validation_tokens_per_language"] // length
    if not 1 <= stop <= total_updates or eval_count < 1 or training["retained_full_checkpoints"] < 1:
        raise ValueError("Update limit, evaluation length, and checkpoint retention must be valid")
    corpus = BilingualCorpus(args.data, config, args.tokenizer)
    corpus.require_training_sequences(math.ceil(min(stop * batch_tokens, training["max_tokens"]) / length))
    for language, stream in corpus.streams["validation"].items():
        if eval_count > stream.capacity:
            raise ValueError(f"Validation needs {eval_count:,} {language} sequences, have {stream.capacity:,}")

    device = torch.device(args.device)
    use_bf16 = device.type == "cuda"
    if use_bf16:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA with BF16 support is required")
        torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(training["seed"])
    info = {
        "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
        "data_sha256": corpus.manifest_sha256,
        "device": device.type,
        "validation_sequences": eval_count,
    }
    if args.init_weights is not None:
        with args.init_weights.open("rb") as file:
            info["init_weights_sha256"] = hashlib.file_digest(file, "sha256").hexdigest()
    save_run_info(args.output, info, args.resume)
    with torch.device(device):
        model = DenseDecoder(model_settings, checkpoint_blocks=training["activation_checkpointing"] == "per_block")
    if args.init_weights is not None and not args.resume:
        initial = torch.load(args.init_weights, map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(initial["model"])
        del initial
    optimizer = make_optimizer(model, training, device)
    step, consumed = restore_checkpoint(args.output, model, optimizer, device) if args.resume else (0, 0)
    if not 0 <= step <= stop or consumed != min(step * batch_tokens, training["max_tokens"]):
        raise ValueError("Checkpoint counters and the requested update limit are incompatible")
    with (args.output / "metrics.jsonl").open("a", encoding="utf-8") as log:
        report(log, event="start", update=step, tokens=consumed, parameters=model_settings["expected_parameter_count"],
               device=torch.cuda.get_device_name(device) if use_bf16 else "cpu", bf16=use_bf16)
        report(log, event="eval", update=step, tokens=consumed,
               ce=evaluate(model, corpus, eval_count, micro_batch, device, use_bf16))
        for update in range(step + 1, stop + 1):
            start_time = time.perf_counter()
            count = min(batch_tokens, training["max_tokens"] - consumed)
            rows = corpus.training_batch(consumed // length, math.ceil(count / length))
            optimizer.zero_grad(set_to_none=True)
            ce_sum = torch.zeros((), device=device)
            z_sum = torch.zeros((), device=device)
            for offset in range(0, len(rows), micro_batch):
                micro = rows[offset:offset + micro_batch]
                valid = min(len(micro) * length, count - offset * length)
                ce, z_loss = objective(model, micro, valid, training["z_loss_coefficient"], device, use_bf16)
                ((ce + z_loss) / count).backward()
                ce_sum += ce.detach()
                z_sum += z_loss.detach()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), training["clip_grad_norm"], error_if_nonfinite=True
            )
            lr = learning_rate(update, total_updates, training)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()
            previous = consumed
            consumed += count

            if update == step + 1 or update == stop or update % training["log_interval_updates"] == 0:
                ce, z_loss, norm = torch.stack((ce_sum / count, z_sum / count, gradient_norm)).tolist()
                report(log, event="train", update=update, tokens=consumed, ce=ce, z_loss=z_loss,
                       gradient_norm=norm, learning_rate=lr, tokens_per_second=count / (time.perf_counter() - start_time),
                       peak_gib=torch.cuda.max_memory_allocated(device) / 2**30 if use_bf16 else None)
            if update == stop or update % training["eval_interval_updates"] == 0:
                report(log, event="eval", update=update, tokens=consumed,
                       ce=evaluate(model, corpus, eval_count, micro_batch, device, use_bf16))
            if not args.no_save:
                for milestone in training["weight_snapshot_tokens"]:
                    if previous < milestone <= consumed:
                        write_weight_snapshot(args.output, model, milestone, update, consumed)
                if update in (1, stop) or update % training["checkpoint_interval_updates"] == 0:
                    write_checkpoint(args.output, model, optimizer, update, consumed,
                                     training["retained_full_checkpoints"], device)
        report(log, event="complete", update=max(step, stop), tokens=consumed)


if __name__ == "__main__":
    main()
