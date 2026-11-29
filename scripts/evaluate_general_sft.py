"""Score the frozen general SFT experiment and measure old-distribution loss."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

import torch

from dense_llm.chat import encode_messages
from dense_llm.data import BilingualCorpus
from scripts.chat_cafe import greedy_replies
from scripts.generate_dense import load_for_generation
from scripts.prepare_general_sft import canon
from scripts.train_bpe import artifact_hash, batches, records
from scripts.train_dense import evaluate, read_config


CHINESE_NUMBERS = {
    "零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6,
    "七": 7, "八": 8, "九": 9, "十": 10,
}


def normalized_answer(text, language):
    text = canon(text)
    if language == "zh":
        text = re.sub(r"(星期|礼拜)([一二三四五六日天])", lambda m: "周" + m[2].replace("天", "日"), text)
        text = text.replace("周天", "周日")
    return text


def mentions(text, value, language):
    text, value = normalized_answer(text, language), normalized_answer(value, language)
    if value.isdigit():
        n = int(value)
        if any(int(x) == n for x in re.findall(r"(?<!\d)\d+(?!\d)", text)):
            return True
        if language == "zh":
            return any(CHINESE_NUMBERS.get(x) == n for x in re.findall(r"[零一二两三四五六七八九十]+", text))
        return n < 11 and bool(re.search(r"\b" + "zero one two three four five six seven eight nine ten".split()[n] + r"\b", text))
    if language == "en":
        return bool(re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", text))
    return value in text


@torch.inference_mode()
def rank_facts(model, tokenizer, special, facts, device, batch_size):
    margins = []
    for chunk in batches(iter(facts), batch_size):
        sequences, rows, columns, widths = [], [], [], []
        for entry in chunk:
            prefix, _ = encode_messages(entry["messages"], tokenizer, special, assistant_continuation=True)
            for choice in (entry["answer"], entry["other"]):
                ids = tokenizer.encode(choice, add_special_tokens=False).ids
                rows.extend([len(sequences)] * len(ids))
                columns.extend(range(len(prefix) - 1, len(prefix) + len(ids) - 1))
                widths.append(len(ids))
                sequences.append(torch.tensor(prefix + ids, device=device))
        tokens = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=special["pad"])
        i, j = torch.tensor(rows, device=device), torch.tensor(columns, device=device)
        logits = model(tokens, logit_positions=(i, j)).float()
        scores = logits.log_softmax(-1).gather(1, tokens[i, j + 1, None]).flatten()
        scores = [float(seq.mean()) for seq in scores.split(widths)]
        margins.extend(a - b for a, b in zip(scores[::2], scores[1::2], strict=True))
    return margins


def evaluate_tasks(model, tokenizer, special, cases, device, batch_size):
    by_task = {task: [row.copy() for row in cases if row["task"] == task]
               for task in ("fact", "dialogue", "story")}
    facts = by_task["fact"]
    for fact, margin in zip(facts, rank_facts(model, tokenizer, special, facts, device, batch_size), strict=True):
        fact["rank_margin"] = margin
        fact["rank_pass"] = margin > 0
    for task, maximum in (("fact", 28), ("dialogue", 54), ("story", 96)):
        rows = by_task[task]
        responses = greedy_replies(model, tokenizer, special, [row["messages"] for row in rows],
                                   device=device, max_new_tokens=maximum, batch_size=batch_size)
        for row, response in zip(rows, responses, strict=True):
            row["response"] = response
            if task == "fact":
                first = re.split(r"[。！？.!?\n]", response.strip(), maxsplit=1)[0]
                row["generation_pass"] = (mentions(first, row["answer"], row["language"])
                                          and not mentions(response, row["other"], row["language"]))
            if task == "dialogue":
                row["detail_mentioned"] = bool(re.search(row["pattern"], response, re.I))
    stats = {}
    for language in ("zh", "en"):
        selected = [row for row in facts if row["language"] == language]
        pairs = defaultdict(list)
        for row in selected:
            pairs[row["pair"]].append(row)
        if any(len(pair) != 2 or pair[0]["answer"] != pair[1]["other"] or pair[1]["answer"] != pair[0]["other"]
               for pair in pairs.values()):
            raise ValueError("Frozen fact pairs are incomplete")
        dialogue = [row for row in by_task["dialogue"] if row["language"] == language]
        stats[language] = {
            "fact_pairs": len(pairs),
            "fact_pairs_free": sum(all(row["generation_pass"] for row in pair) for pair in pairs.values()),
            "fact_pairs_rank": sum(all(row["rank_pass"] for row in pair) for pair in pairs.values()),
            "facts": len(selected), "facts_free": sum(row["generation_pass"] for row in selected),
            "facts_rank": sum(row["rank_pass"] for row in selected),
            "dialogues": len(dialogue), "dialogue_detail_mentions": sum(row["detail_mentioned"] for row in dialogue),
        }
    return stats, by_task


def comparable_runs(weights):
    configs, budgets = [], {}
    for label, weight in weights:
        manifest = json.loads((weight.parent / "manifest.json").read_text(encoding="utf-8"))
        run = list(records(weight.parent / "metrics.jsonl"))
        last = run[-1]
        if last["event"] != "complete" or last["step"] != manifest["planned_steps"]:
            raise ValueError(f"Incomplete training for {label}")
        budgets[label] = {key: last[key] for key in ("step", "assistant_tokens", "replay_tokens", "best_assistant_ce")}
        budgets[label]["initial_assistant_ce"] = run[0]["assistant_ce"]
        configs.append({key: value for key, value in manifest.items() if not key.startswith("init_weights")})
    if any(x != configs[0] for x in configs) or len({
        (b["step"], b["assistant_tokens"], b["replay_tokens"]) for b in budgets.values()
    }) != 1:
        raise ValueError("The A/B training budgets or input manifests differ")
    return budgets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("config", "tokenizer", "data", "old-corpus", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--weights", action="append", nargs=2, metavar=("LABEL", "PATH"), required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    test = args.data / "test.jsonl"
    sha = artifact_hash(test)
    if json.loads((args.data / "benchmark.json").read_text(encoding="utf-8"))["test_sha256"] != sha:
        raise ValueError("The frozen test hash changed")
    cases = list(records(test))
    weights = [(label, Path(path)) for label, path in args.weights]
    budgets = comparable_runs(weights)
    config = read_config(args.config)
    old = BilingualCorpus(args.old_corpus, config, args.tokenizer)
    count = config["data"]["validation_tokens_per_language"] // old.length
    device = torch.device(args.device)
    result = {"test_sha256": sha, "validation_tokens_per_language": count * old.length, "arms": {}}
    for label, path in weights:
        model, tok, special = load_for_generation(args.config, args.tokenizer, path, device)
        stats, samples = evaluate_tasks(model, tok, special, cases, device, args.batch_size)
        old_loss = evaluate(model, old, count, config["pretrain"]["micro_batch_size"], device, device.type == "cuda")
        result["arms"][label] = {"weights": str(path), "training": budgets[label], "old_validation_ce": old_loss,
                                 "statistics": stats, "responses": samples}
        print(json.dumps({"label": label, "old_validation_ce": old_loss, "stats": stats}, ensure_ascii=False), flush=True)
        del model
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, ensure_ascii=False, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
