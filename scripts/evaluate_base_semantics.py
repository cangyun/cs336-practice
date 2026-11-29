"""Probe raw language-model probabilities on frozen, counterfactual short texts."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

import torch

from scripts.generate_dense import load_for_generation
from scripts.train_bpe import artifact_hash, batches, load_tokenizer, records


CONFIG = Path("configs/dense_149m.toml")
PER_TASK = 24
NAMES = {"zh": ("小禾", "小宁", "阿晴", "小川", "安安", "小雨", "阿乐", "小林"),
         "en": ("Emma", "Mia", "Tom", "Leo", "Alice", "Ben", "Nora", "Sam")}
ITEMS = {"zh": ("雨伞", "钥匙", "手套", "围巾", "笔记本", "纸盒", "毛巾", "镜子", "袜子", "帽子", "茶杯", "铅笔"),
         "en": ("umbrella", "key", "glove", "scarf", "notebook", "box", "towel", "mirror", "sock", "hat", "cup", "pencil")}
PLACES = {"zh": ("桌上", "柜子里", "抽屉里", "门边", "篮子里", "椅子上", "书架上", "窗边"),
          "en": ("on the table", "in the cupboard", "in the drawer", "by the door", "in the basket", "on the chair", "on the shelf", "by the window")}
TEMPLATES = {
    "zh": {
        "binding": (
            "{p}拿了{a}，{q}拿了{b}。两人各自回家。{p}带回家的是：",
            "{q}把{b}放进自己的包里。{p}的包里只装了{a}。{p}打开自己的包，看见了：",
            "{p}选中{a}，{q}选中{b}。她们没有交换东西。{q}选中的是：",
            "{q}领到了{b}，{p}领到了{a}。回到座位时，{q}手里拿着：",
        ),
        "location": (
            "家里有两个东西。{p}放在{a}，{q}放在{b}。要找{p}的话，它就在：",
            "先记下{q}的位置，在{b}。再记下{p}的位置，在{a}。{p}还在原位，也就是：",
            "{p}一直在{a}，{q}一直在{b}。小禾要拿的{q}就放在：",
            "{q}放在{b}，{p}放在{a}。她要找的{q}在：",
        ),
        "negation": (
            "{p}说，她不要{b}，只要{a}。最后她拿走了：",
            "{p}拿的是{a}。她说{b}不用给她。她手里只有：",
            "{p}面前是{a}和{b}。她把{b}留在原处。她带走了：",
            "{p}说这次只带{a}，把{b}留在家里。出门时她带的是：",
        ),
        "revision": (
            "{p}原先想拿{b}。出门前她改了主意，决定拿{a}。最后她拿走了：",
            "{p}最终选定了{a}。忘掉原先记的{b}。现在她要的是：",
            "{p}先把{b}记在清单上，后来删掉它，改成了{a}。按更新后的清单，她要拿：",
            "{p}最后的决定是带{a}。早上她还想带{b}，但那个决定已经作废。她出门时带的是：",
        ),
        "quantity": (
            "桌上原来有{n}块饼干。{p}{action}了一块。现在桌上有：",
            "盒子里一开始装了{n}块饼干。{p}{action}一块。盒里现在有：",
            "盘里先有{n}块饼干，{p}随后{action}了一块。盘里现在有：",
        ),
    },
    "en": {
        "binding": (
            "{p} took the {a}, and {q} took the {b}. They went home separately. The item {p} brought home was the:",
            "{q} put the {b} into a bag. {p} put only the {a} into a different bag. The thing in {p}'s own bag was the:",
            "{p} picked the {a}, and {q} picked the {b}. They did not swap. The thing {q} chose was the:",
            "{q} collected the {b}, and {p} collected the {a}. When they went back to their seats, {q} held the:",
        ),
        "location": (
            "The {p} was {a}, and the {q} was {b}. To find the {p}, look:",
            "The {q} was left {b}. The {p} was left {a}. Nobody moved them. The {p} is still:",
            "The {p} has always been {a}, and the {q} has always been {b}. To find the {q}, look:",
            "The {q} was put {b}, while the {p} was put {a}. Someone looking for the {q} should look:",
        ),
        "negation": (
            "{p} said to leave the {b} alone and that they only wanted the {a}. In the end, {p} took the:",
            "{p} took the {a}. The {b} was left behind. The item {p} took was the:",
            "There were two objects on the table, the {a} and the {b}. {p} left the {b} there. The thing they took was the:",
            "{p} took only the {a} and said to leave the {b} at home. The thing {p} brought along was the:",
        ),
        "revision": (
            "At first {p} wanted the {b}. Before leaving, {p} changed their mind and picked the {a}. In the end, {p} took the:",
            "{p}'s final choice was the {a}. Forget the old note about the {b}. The current choice is the:",
            "{p} originally wrote {b} on the list, but crossed it out and wrote {a}. According to the revised list, {p} needs the:",
            "The final decision was to carry the {a}. That morning {p} had planned to carry the {b}, but that plan was canceled. {p} carried the:",
        ),
        "quantity": (
            "There were {n} cookies on the table. {p} {action} one cookie. The number on the table now is:",
            "A box started with {n} cookies. {p} {action} one cookie. The box now contains:",
            "The plate held {n} cookies before {p} {action} one cookie. The number on the plate afterward is:",
        ),
    },
}
NUMBERS = {"zh": "零 一 两 三 四 五 六 七 八 九 十".split(),
           "en": "zero one two three four five six seven eight nine ten".split()}


def make_case(lang, task, index, rng):
    p, q = rng.sample(ITEMS[lang] if task == "location" else NAMES[lang], 2)
    phrase = TEMPLATES[lang][task][index % len(TEMPLATES[lang][task])]
    if task == "quantity":
        n = rng.randint(2, 8)
        here = NUMBERS[lang][n]
        if lang == "zh":
            actions = ("往盒里放进", "从盒里拿出") if index % 3 == 1 else ("放上去", "拿下来")
            raw = [NUMBERS[lang][n + 1] + "块饼干", NUMBERS[lang][n - 1] + "块饼干"]
        else:
            actions = ("put in", "took out") if index % 3 == 1 else ("added", "removed")
            raw = [NUMBERS[lang][n + 1], NUMBERS[lang][n - 1]]
        contexts = [phrase.format(n=here, p=p, action=word) for word in actions]
    else:
        a, b = rng.sample(PLACES[lang] if task == "location" else ITEMS[lang], 2)
        contexts = [phrase.format(p=p, q=q, a=a, b=b), phrase.format(p=p, q=q, a=b, b=a)]
        raw = [b, a] if task in ("location", "binding") and index % 4 >= 2 else [a, b]
    separator = "。" if lang == "zh" else ". "
    (from_a, _, stem_a), (from_b, _, stem_b) = (context.rpartition(separator) for context in contexts)
    if stem_a != stem_b:
        raise ValueError(f"The two contexts must share the last sentence stem: {lang}/{task}/{index}")
    prefix_end = "。" if lang == "zh" else "."
    stem = stem_a[:-1]
    endings = [f"{stem}{x}。" if lang == "zh" else f" {stem} {x}." for x in raw]
    return {"id": f"{lang}-{task}-{index+1:02d}", "language": lang, "task": task,
            "contexts": [from_a + prefix_end, from_b + prefix_end], "endings": endings, "correct_indices": [0, 1]}


def encode_case(case, tokenizer):
    sequences = []
    for context in case["contexts"]:
        prefix = tokenizer.encode(context, add_special_tokens=False).ids
        full = [tokenizer.encode(context + ending, add_special_tokens=False).ids for ending in case["endings"]]
        if any(ids[:len(prefix)] != prefix or len(ids) <= len(prefix) for ids in full):
            return None
        if len(full[0]) != len(full[1]):
            return None
        sequences.extend((ids, len(prefix)) for ids in full)
    return sequences


def build_cases(tokenizer):
    rng = random.Random(381947)
    cases, known = [], set()
    for lang, tasks in TEMPLATES.items():
        for task in tasks:
            for i in range(PER_TASK):
                for _ in range(256):
                    case = make_case(lang, task, i, rng)
                    key = tuple(case["contexts"])
                    if key not in known and encode_case(case, tokenizer):
                        cases.append(case)
                        known.update((key, key[::-1]))
                        break
                else:
                    raise ValueError(f"Cannot construct matched pair {lang}/{task}/{i}")
    return cases


@torch.inference_mode()
def score_model(model, cases, tokenizer, special, device):
    results = []
    for portion in batches(iter(cases), 4):
        sequences, rows, columns, widths = [], [], [], []
        for case in portion:
            for ids, prefix in encode_case(case, tokenizer):
                width = len(ids) - prefix
                rows.extend([len(sequences)] * width)
                columns.extend(range(prefix, prefix + width))
                widths.append(width)
                sequences.append(torch.tensor([special["bos"], *ids], device=device))
        tokens = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=special["pad"])
        row, col = torch.tensor(rows, device=device), torch.tensor(columns, device=device)
        logits = model(tokens, logit_positions=(row, col)).float()
        values = logits.log_softmax(-1).gather(1, tokens[row, col + 1, None]).flatten()
        sums = [float(part.sum()) for part in values.split(widths)]
        for n, case in enumerate(portion):
            a, b, c, d = sums[4 * n:4 * n + 4]
            first, second = a - b, d - c
            results.append({"id": case["id"], "language": case["language"], "task": case["task"],
                            "correct_margins": [first, second], "both_correct": min(first, second) > 0,
                            "direction_correct": first + second > 0})
    return results


def summarize(results):
    groups = defaultdict(list)
    for row in results:
        for key in (row["language"], f"{row['language']}/{row['task']}"):
            groups[key].append(row)
    return {k: {"pairs": len(v), "both_correct": sum(r["both_correct"] for r in v),
                "direction_correct": sum(r["direction_correct"] for r in v),
                "individual_correct": sum(margin > 0 for r in v for margin in r["correct_margins"])}
            for k, v in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.checkpoint is not None and args.output is None:
        parser.error("--checkpoint requires --output")
    root = args.root.resolve()
    tok_path = root / "tokenizer-149m-zh75/tokenizer.json"
    tokenizer = load_tokenizer(tok_path)
    benchmark = root / "evaluations/base-semantics-v2-cases.jsonl"
    frozen = build_cases(tokenizer)
    if benchmark.exists():
        if list(records(benchmark)) != frozen:
            raise ValueError("The frozen benchmark differs from its generator")
    else:
        with benchmark.open("x", encoding="utf-8") as out:
            for case in frozen:
                out.write(json.dumps(case, ensure_ascii=False) + "\n")
    print(f"Frozen {len(frozen)} pairs, SHA-256 {artifact_hash(benchmark)}", flush=True)
    device = torch.device(args.device)
    output = args.output or root / "evaluations/base-semantics-v2.json"
    if output.exists():
        raise FileExistsError(output)
    branches = {"2b": args.checkpoint} if args.checkpoint is not None else {
        "1b": "pretrain-149m-replay-1b/weights-672320000.pt",
        "web-1.12b": "pretrain-149m-probe-1120m/pretrain/weights-120000000.pt",
        "story-dialogue-1.12b": "pretrain-149m-probe-1120m-story-dialogue/pretrain/weights-120000000.pt",
    }
    report = {"cases_sha256": artifact_hash(benchmark), "tokenizer_sha256": artifact_hash(tok_path), "arms": {}}
    for name, path in branches.items():
        weights = root / "runs" / path
        model, _, special = load_for_generation(CONFIG, tok_path, weights, device)
        results = score_model(model.float(), frozen, tokenizer, special, device)
        stats = summarize(results)
        report["arms"][name] = {"weights_sha256": artifact_hash(weights), "summary": stats, "pairs": results}
        print(json.dumps({"arm": name, "summary": stats}, ensure_ascii=False), flush=True)
        del model
    temporary = output.with_suffix(".json.part")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)


if __name__ == "__main__":
    main()
