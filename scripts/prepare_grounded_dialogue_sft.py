"""Freeze and build natural-language order updates for the small bilingual model."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import random
import re
import shutil
import unicodedata

from scripts.prepare_general_sft import SYSTEM, turns, write_rows
from scripts.train_bpe import artifact_hash, records


TRAIN_NAMES = "海盐 杏仁 燕麦 芝麻 琥珀 蜜桃 椰香 红豆 杏桃 柚蜜 焦糖 雪梨 麦香 香草 薄荷 木瓜 桂花 豆乳 黑糖 红枣".split()
TEST_NAMES = "玄米 香柚 黑莓 山梨 冻梨 姜枣 荔枝 蔓越莓 藕香 桑椹 龙眼 黑巧".split()
DRINKS = ("拿铁", "乌龙", "奶茶", "奶咖", "可可", "奶绿")
SNACKS = ("布丁", "司康", "曲奇", "吐司", "小卷", "奶冻")
TEMPERATURES = ("温热", "冰")
MILKS = ("燕麦奶", "全脂奶", "无乳糖奶", "豆奶")
SUGARS = ("无糖", "少糖", "半糖")
ALTERNATIVES = {
    "燕麦奶": ("燕麦奶", "燕麦牛奶"), "全脂奶": ("全脂奶", "全脂牛奶"),
    "无乳糖奶": ("无乳糖奶", "无乳糖牛奶"), "豆奶": ("豆奶", "豆浆"),
    "无糖": ("无糖", "不要糖", "不加糖", "零糖", "0糖"), "少糖": ("少糖",), "半糖": ("半糖",),
}
SCENARIOS = ("temperature", "milk", "snack", "two_drinks")
CN_COUNTS = {"1": "一", "2": "两", "3": "三", "4": "四"}


@dataclass(frozen=True)
class Selection:
    name: str
    quantity: int
    temperature: str = ""
    milk: str = ""
    sugar: str = ""


def count_prefix(value, unit, rng):
    return rng.choice((str(value), CN_COUNTS[str(value)])) + unit


def describe(item, rng):
    if not item.temperature:
        return f"{count_prefix(item.quantity, '份', rng)}{item.name}"
    amount = count_prefix(item.quantity, "杯", rng)
    return rng.choice((
        f"{amount}{item.temperature}的{item.name}，用{item.milk}，{item.sugar}",
        f"{item.name}{amount}，{item.temperature}的，{item.milk}，{item.sugar}",
        f"{amount}{item.name}做{item.temperature}的，{item.milk}配{item.sugar}",
    ))


def confirmation(order, task, rng):
    opening = rng.choice({
        "order": ("好呀，我这样记。", "收到，给你记好了。", "好，这单是。", "我先确认一下。"),
        "edit": ("可以，给你改好了。", "好，更新后的单是。", "明白，我按改后的来。", "改好了，我再念一遍。"),
        "recap": ("现在是。", "我给你核一下。", "对，目前这单是。", "你听一下。"),
    }[task])
    return opening + "；".join(describe(item, rng) for item in order) + "。"


def sample_order(rng, scenario, pools):
    selected = rng.sample(pools, 6)
    drinks = [Selection(a + rng.choice(DRINKS), rng.randint(1, 2), rng.choice(TEMPERATURES),
                        rng.choice(MILKS), rng.choice(SUGARS)) for a in selected[:3]]
    sides = [Selection(a + rng.choice(SNACKS), rng.randint(1, 2)) for a in selected[3:]]
    choices = [i.name for i in drinks + sides]
    rng.shuffle(choices)
    order = [drinks[0], sides[0]]
    if scenario == "two_drinks":
        order.insert(1, drinks[1])
    return order, choices


def initial_order(order, rng, test):
    text = "，再来".join(describe(item, rng) for item in order)
    if test:
        return rng.choice((f"我把想要的说一下，{text}。麻烦替我记全。", f"今天这单要{text}。你先帮我登记一下。"))
    return rng.choice((f"帮我点{text}。", f"你好，我想要{text}。", f"{text}，帮我记一下。"))


def first_edit(order, scenario, rng, test):
    index = rng.randrange(2) if scenario == "two_drinks" else 0
    item = order[index]
    name = item.name if scenario == "two_drinks" else rng.choice(("刚才那杯", "饮料", "咖啡"))
    if scenario in ("temperature", "two_drinks"):
        value = next(x for x in TEMPERATURES if x != item.temperature)
        updated = replace(item, temperature=value)
        train = (f"{name}换成{value}的，没说的都照原单。你能把整单确认一下吗？",
                 f"改一下，{name}做{value}的，其他继续原样。")
        heldout = (f"刚才的冰热我想反过来，{name}现在要{value}的。原来那些配料和吃的照放。你念一下改完的单。",
                   f"我想了想，只有{name}的冰热动一下，做{value}的。其余按最开始那单，麻烦你说完整。")
    elif scenario == "milk":
        value = rng.choice([x for x in MILKS if x != item.milk])
        updated = replace(item, milk=value)
        train = (f"{name}的奶改成{value}，别的都按原先。复述一遍吧。", f"奶换{value}，其他规格和甜点照旧。")
        heldout = (f"奶我刚说错了，{name}用{value}就行。其他要求都保留，麻烦你核一下整单。",
                   f"这杯的奶单独换成{value}，冰热和甜度用刚开始的。帮我连甜点一起念一下。")
    else:
        index = len(order) - 1
        item = order[index]
        value = item.quantity + 1
        updated = replace(item, quantity=value)
        train = (f"甜点数量改成{CN_COUNTS[str(value)]}份，喝的还照旧。可以复述一下吗？",
                 f"{item.name}多加一份，饮料不变，帮我确认整单。")
        heldout = (f"那份点心想多要一份，饮料一项也别改。你帮我念一下现在点了多少。",
                   f"朋友也想吃同样的点心，给他加一份。这单的喝的不用动，你能再确认一遍吗？")
    new = [updated if j == index else x for j, x in enumerate(order)]
    return rng.choice(heldout if test else train), new, updated.name


def second_edit(order, scenario, rng, test):
    if scenario in ("snack", "two_drinks"):
        new = order[:-1]
        return (("吃的那项先从单里去掉，喝的都留下。现在还剩什么？" if test else
                 "取消甜点，饮料保留。请确认现在剩的单。"), new, order[-1].name)
    item = order[0]
    next_sugar = rng.choice([x for x in SUGARS if x != item.sugar])
    new = [replace(item, sugar=next_sugar), *order[1:]]
    return ((f"对了，甜度我最后决定用{next_sugar}。刚刚改好的部分和点心照留，再确认一下吧。" if test else
             f"甜度再改成{next_sugar}就好。刚改的其他要求都保留，再报一次。"), new, item.name)


def example(index, scenario, rng, test):
    pools = TEST_NAMES if test else TRAIN_NAMES
    order, menu = sample_order(rng, scenario, pools)
    intro = SYSTEM["zh"] + "\n你是咖啡馆店员。确认点单、修改或复核时，简洁说出当前订单的品名、数量和客人指定的规格。\n本店菜单：" + "、".join(menu)
    rows = []

    def step(user, order, task, changed=None):
        rows.append({"user": user, "assistant": confirmation(order, task, rng),
                     "order": [asdict(item) for item in order], "task": task, "changed": changed})

    step(initial_order(order, rng, test), order, "order")
    user, order, changed = first_edit(order, scenario, rng, test)
    step(user, order, "edit", changed)
    if index % 3 == 0:
        user, order, changed = second_edit(order, scenario, rng, test)
        step(user, order, "edit", changed)
    else:
        options = (("我想先去门边等朋友，可以吗？", "可以呀，你先去门边等就好。"),
                   ("我把书包放椅子下面一会儿。", "好，放那里就行。"),
                   ("可以先拿一张纸巾吗？", "可以，我拿一张过来。")) if test else (
                   ("我朋友还要等几分钟。", "没事，可以慢慢等。"),
                   ("我先把伞放在门边。", "好，先放在门边吧。"),
                   ("我坐到窗边等可以吗？", "当然，窗边有空位。"))
        user, answer = rng.choice(options)
        rows.append({"user": user, "assistant": answer, "order": None, "task": "aside", "changed": None})
    final = ("我刚去拿了点东西，麻烦把现在点的都念一下，喝的规格也说全。", "结单前我想再听一次，数量和饮品的要求都帮我说清楚。") if test else (
        "现在整单是哪些？帮我把数量和规格再确认一遍。", "我确认下最后这单，你把品名和要求说一下。")
    step(rng.choice(final), order, "recap")
    return {"id": f"{'test' if test else 'train'}-{index:04}", "scenario": scenario, "menu": menu, "system": intro, "turns": rows}


def canonical(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def check_confirmation(response, expected, menu):
    """Check each item's fields in its own sentence, allowing varied ordering."""
    expected_names = {item["name"] for item in expected}
    clauses = [canonical(line) for line in re.split(r"[。！？；;!?\n]", response) if line.strip()]
    clauses = [line for line in clauses if not (
        any(name in line for name in menu if name not in expected_names)
        and any(word in line for word in ("取消", "撤掉", "已经去掉", "不留", "不再保留"))
    )]
    unexpected = any(any(name in line for line in clauses) for name in menu if name not in expected_names)
    unexpected |= any(not any(name in line for name in expected_names)
                      and re.search(r"[1-4一二两三四](?:杯|份|块)", line)
                      and any(line.endswith(ending) or ending + "，" in line for ending in (*DRINKS, *SNACKS))
                      for line in clauses)
    results = {}
    complete_items = []
    for item in expected:
        name, q = item["name"], item["quantity"]
        other_names = [other for other in menu if other != name]
        matches = [line for line in clauses if name in line and not any(other in line for other in other_names)]
        unit = "杯" if item["temperature"] else "(?:份|块|个)"
        counts = {1: "1|一", 2: "2|两|二", 3: "3|三", 4: "4|四"}
        amount = rf"(?<!\d)(?:{counts[q]}){unit}"
        keys = ("name", "quantity", "temperature", "milk", "sugar") if item["temperature"] else ("name", "quantity")
        candidates = []
        for line in matches:
            quantity = bool(re.search(amount, line))
            wrong_amounts = [re.search(rf"(?<!\d)(?:{counts[other]}){unit}", line)
                             for other in range(1, 5) if other != q]
            checks = {"name": True, "quantity": quantity and not any(wrong_amounts)}
            if item["temperature"]:
                attributes = line.replace(name, "")
                hot, iced = "热" in attributes, "冰" in attributes
                checks["temperature"] = hot and not iced if item["temperature"] == "温热" else iced and not hot
                for key, choices in (("milk", MILKS), ("sugar", SUGARS)):
                    checks[key] = (any(v in attributes for v in ALTERNATIVES[item[key]])
                                   and not any(v in attributes for different in choices if different != item[key]
                                               for v in ALTERNATIVES[different]))
            candidates.append(checks)
        best = max(candidates, key=lambda v: sum(v.values()), default=dict.fromkeys(keys, False))
        results[name] = best
        complete_items.append(all(best.values()) and len(matches) == 1)
    return not unexpected and all(complete_items), results


def validate_case(case):
    for row in case["turns"]:
        if row["order"] is not None and not check_confirmation(row["assistant"], row["order"], case["menu"])[0]:
            raise ValueError(f"Reference reply fails scoring: {case['id']} {row}")


def messages_from(case):
    values = [text for row in case["turns"] for text in (row["user"], row["assistant"])]
    prepared = turns("zh", values)
    prepared[0]["text"] = case["system"]
    return prepared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    src, output = args.source, args.output
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ("train.jsonl", "training-probe.jsonl", "validation.jsonl", "training.json")):
        raise FileExistsError(f"Training artifacts already exist in {output}")
    rng = random.Random(10841)
    tests = [example(i, SCENARIOS[i % 4], rng, True) for i in range(48)]
    for case in tests:
        validate_case(case)
    test_path, benchmark_path = output / "test.jsonl", output / "benchmark.json"
    if test_path.exists():
        if list(records(test_path)) != tests:
            raise ValueError(f"Frozen test cases differ from the generator: {test_path}")
    else:
        write_rows(test_path, tests)
    test_sha = artifact_hash(test_path)
    benchmark = {"test_sha256": test_sha, "conversations": len(tests)}
    if benchmark_path.exists():
        if json.loads(benchmark_path.read_text(encoding="utf-8")) != benchmark:
            raise ValueError(f"Frozen benchmark manifest does not match: {benchmark_path}")
    else:
        with benchmark_path.open("x", encoding="utf-8") as out:
            json.dump(benchmark, out, indent=2)
            out.write("\n")
    print(f"Frozen {len(tests)} independent conversations, {test_sha}", flush=True)

    rng = random.Random(78125)
    old = list(records(src / "train.jsonl"))
    eligible = [i for i, r in enumerate(old) if r["task"] == "dialogue" and r["language"] == "zh"]
    replace_rows = sorted(rng.sample(eligible, 2400))
    probe_ids = set(random.Random(2027).sample(range(len(replace_rows)), 24))
    probe = []
    seen, menus = set(), set()
    for j, index in enumerate(replace_rows):
        for _ in range(100):
            case = example(j, SCENARIOS[j % 4], rng, False)
            msgs = messages_from(case)
            key = tuple(canonical(m["text"]) for m in msgs)
            if key not in seen:
                seen.add(key)
                break
        else:
            raise ValueError(f"Repeated dialogue at replacement {j}")
        validate_case(case)
        if j in probe_ids:
            probe.append(case)
        menus.update(case["menu"])
        base = old[index]
        old[index] = {**base, "source": "grounded-dialogue", "task": "grounded-dialogue", "messages": msgs}
    if menus & {name for row in tests for name in row["menu"]}:
        raise ValueError("A held-out menu item appeared in training")
    write_rows(output / "train.jsonl", old)
    write_rows(output / "training-probe.jsonl", probe)
    shutil.copyfile(src / "validation.jsonl", output / "validation.jsonl")
    manifest = {"test_sha256": test_sha, "train_sha256": artifact_hash(output / "train.jsonl"),
                "validation_sha256": artifact_hash(output / "validation.jsonl"),
                "training_probe_sha256": artifact_hash(output / "training-probe.jsonl"),
                "tasks": dict(Counter(r["task"] for r in old)), "untouched_rows": len(old) - len(replace_rows)}
    with (output / "training.json").open("x", encoding="utf-8") as out:
        json.dump(manifest, out, ensure_ascii=False, indent=2)
        out.write("\n")
    print(json.dumps(manifest, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
