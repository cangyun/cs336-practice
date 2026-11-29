"""Generate one cafe assistant reply from a fine-tuned chat checkpoint."""

import argparse
import json
from pathlib import Path

import torch

from dense_llm.chat import encode_messages
from scripts.generate_dense import generate_from_ids, load_for_generation
from scripts.prepare_cafe_sft import SYSTEM


def reply(model, tokenizer, special, messages, *, device, max_new_tokens=64, temperature=.4, seed=42):
    ids, _ = encode_messages(messages, tokenizer, special, assistant_continuation=True)
    return generate_from_ids(
        model, tokenizer, special, ids, device=device, max_new_tokens=max_new_tokens, temperature=temperature,
        top_p=.9, seed=seed, stops=(special["eot"], special["eos"]),
    )


@torch.inference_mode()
def greedy_replies(model, tokenizer, special, prompts, *, device, max_new_tokens=96, batch_size=8, length_bucket=1,
                   use_kv_cache=False):
    """Decode independent conversations with causal right padding."""
    if min(max_new_tokens, batch_size, length_bucket) < 1:
        raise ValueError("Use a positive generation budget, batch size, and length bucket")

    def padded_width(length):
        return min(model.max_length, ((length + length_bucket - 1) // length_bucket) * length_bucket)

    responses = []
    stops = (special["eot"], special["eos"])
    reserved = [token for token in special.values() if token not in stops]
    for offset in range(0, len(prompts), batch_size):
        encoded = [encode_messages(messages, tokenizer, special, assistant_continuation=True)[0]
                   for messages in prompts[offset:offset + batch_size]]
        longest = max(map(len, encoded))
        if longest >= model.max_length:
            raise ValueError("Chat prompt exceeds the available context")
        start = torch.tensor([len(ids) for ids in encoded], device=device)
        budget = min(max_new_tokens, model.max_length - min(map(len, encoded)))
        limits = torch.minimum(start + budget, torch.full_like(start, model.max_length))
        tokens = torch.full((len(encoded), padded_width(longest + budget)),
                            special["pad"], device=device, dtype=torch.long)
        for row, ids in enumerate(encoded):
            tokens[row, :len(ids)] = torch.tensor(ids, device=device)
        rows = torch.arange(len(encoded), device=device)
        lengths = start.clone()
        done = torch.zeros(len(encoded), device=device, dtype=torch.bool)
        cache = model.allocate_kv_cache(len(encoded), tokens.size(1)) if use_kv_cache else None
        for step in range(budget):
            last = lengths - 1
            if cache is None:
                logits = model(tokens[:, :padded_width(longest + step)], logit_positions=(rows, last)).float()
            elif step == 0:
                logits = model(tokens[:, :padded_width(longest)], logit_positions=(rows, last), kv_cache=cache).float()
            else:
                logits = model(tokens[rows, last, None], kv_cache=cache, positions=last)[:, 0].float()
            logits[:, reserved] = -torch.inf
            next_id = logits.argmax(dim=1)
            writing = ~done & (next_id != stops[0]) & (next_id != stops[1])
            tokens[rows[writing], lengths[writing]] = next_id[writing]
            lengths += writing
            done |= ~writing | (lengths >= limits)
            if bool(done.all()):
                break
        for row, length, ids in zip(tokens.cpu(), lengths.tolist(), encoded):
            responses.append(tokenizer.decode(row[len(ids):length].tolist(), skip_special_tokens=False))
    return responses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/dense_149m.toml"))
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument("--messages-file", type=Path, help="UTF-8 JSON turn list with role and text fields")
    parser.add_argument("--temperature", type=float, default=.4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.messages_file is not None:
        messages = json.loads(args.messages_file.read_text(encoding="utf-8-sig"))
    else:
        messages = [{"role": "system", "text": SYSTEM}, {"role": "user", "text": args.prompt}]
    device = torch.device(args.device)
    model, tokenizer, special = load_for_generation(args.config, args.tokenizer, args.weights, device)
    print(reply(model, tokenizer, special, messages, device=device, temperature=args.temperature, seed=args.seed))


if __name__ == "__main__":
    main()
