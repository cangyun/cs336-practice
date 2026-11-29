"""Generate a text continuation from a DenseDecoder weight snapshot."""

import argparse
import math
from pathlib import Path

import torch

from dense_llm.model import DenseDecoder
from scripts.train_bpe import load_tokenizer
from scripts.train_dense import read_config


def load_for_generation(config_path, tokenizer_path, weights_path, device):
    config = read_config(config_path)
    tokenizer = load_tokenizer(tokenizer_path)
    special_ids = config["tokenizer"]["special_ids"]
    if tokenizer.get_vocab_size() != config["model"]["vocab_size"] or any(
        tokenizer.token_to_id(f"<|{name}|>") != token_id for name, token_id in special_ids.items()
    ):
        raise ValueError("Tokenizer vocabulary or special IDs do not match the model configuration")
    snapshot = torch.load(weights_path, map_location="cpu", weights_only=True, mmap=True)
    model = DenseDecoder(config["model"])
    model.load_state_dict(snapshot["model"])
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    model.to(device=device, dtype=dtype).eval()
    return model, tokenizer, special_ids


@torch.inference_mode()
def generate(model, tokenizer, special_ids, prompt, *, device, max_new_tokens, temperature, top_p, seed):
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    return generate_from_ids(model, tokenizer, special_ids, prompt_ids, device=device, max_new_tokens=max_new_tokens,
                             temperature=temperature, top_p=top_p, seed=seed, stops=(special_ids["eos"],))


@torch.inference_mode()
def generate_from_ids(model, tokenizer, special_ids, prompt_ids, *, device, max_new_tokens, temperature,
                      top_p, seed, stops):
    if (
        max_new_tokens < 1
        or not math.isfinite(temperature)
        or temperature < 0
        or not 0 < top_p <= 1
    ):
        raise ValueError("Use a positive token limit, nonnegative temperature and 0 < top_p <= 1")
    if not 0 < len(prompt_ids) < model.max_length:
        raise ValueError(f"Prompt must contain between 1 and {model.max_length - 1} tokens")

    rng = torch.Generator(device=device).manual_seed(seed)
    reserved = [value for value in special_ids.values() if value not in stops]
    context = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    continuation = []
    for _ in range(min(max_new_tokens, model.max_length - len(prompt_ids))):
        logits = model(context)[0, -1].float()
        logits[reserved] = -torch.inf
        if temperature == 0:
            token = logits.argmax()
        else:
            probs, order = (logits / temperature).softmax(dim=-1).sort(descending=True)
            probs.masked_fill_(probs.cumsum(dim=-1) - probs >= top_p, 0)
            token = order[torch.multinomial(probs, 1, generator=rng)[0]]
        next_id = token.item()
        if next_id in stops:
            break
        continuation.append(next_id)
        context = torch.cat((context, token.view(1, 1)), dim=1)
    return tokenizer.decode(continuation, skip_special_tokens=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument("--prompt-file", type=Path, help="Read the prompt from a UTF-8 file")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    prompt = args.prompt if args.prompt is not None else args.prompt_file.read_text(encoding="utf-8-sig")
    device = torch.device(args.device)
    model, tokenizer, special_ids = load_for_generation(args.config, args.tokenizer, args.weights, device)
    print(generate(model, tokenizer, special_ids, prompt, device=device, max_new_tokens=args.max_new_tokens,
                   temperature=args.temperature, top_p=args.top_p, seed=args.seed), end="\n")


if __name__ == "__main__":
    main()
