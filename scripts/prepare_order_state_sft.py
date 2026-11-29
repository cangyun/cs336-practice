"""Create paired order edits and explicit state supervision for the 149M model."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import random
import shutil

from scripts.prepare_general_sft import SYSTEM, write_rows
from scripts.prepare_grounded_dialogue_sft import (
    MILKS, SUGARS, TRAIN_NAMES, check_confirmation, confirmation, initial_order, sample_order,
)
from scripts.train_bpe import artifact_hash, records


HELD_OUT_NAMES = "石榴 青杏 香橼 佛手 栗香 酸梅 雨露 落葵 月桃 紫苏 金莓 桦蜜".split()
TASKS = ("milk", "quantity", "temperature", "target", "cancel")
OPEN_TAG, CLOSE_TAG = "[订单]", "[/订单]"
STATE_INSTRUCTION = (
    "\n每次点单、改单或核单时，先在[订单]和[/订单]之间写更新后的完整订单。"
    "每项用|分隔字段，饮品写品名|数量|温度|奶|甜度，点心写品名|数量，各项用；分隔。"
    "写完再自然地回复客人。闲聊只自然回复。"
)


def state_and_reply(order, reply):
    items = []
    for item in order:
        fields = [item["name"], str(item["quantity"])]
        if item["temperature"]:
            fields.extend((item["temperature"], item["milk"], item["sugar"]))
        items.append("|".join(fields))
    return f"{OPEN_TAG}{'；'.join(items)}{CLOSE_TAG}\n{reply}"


def reply_text(text):
    return text.partition(CLOSE_TAG)[2].lstrip() if CLOSE_TAG in text else text


def state_correct(text, order):
    if not text.startswith(OPEN_TAG) or CLOSE_TAG not in text:
        return False
    predicted = text[len(OPEN_TAG):].split(CLOSE_TAG, 1)[0].strip().replace(";", "；")
    expected = state_and_reply(order, "")[len(OPEN_TAG):].split(CLOSE_TAG, 1)[0]
    return sorted(x.strip() for x in predicted.split("；")) == sorted(expected.split("；"))


def with_state(case):
    return {**case, "system": case["system"] + STATE_INSTRUCTION, "turns": [
        {**row, "assistant": state_and_reply(row["order"], row["assistant"])} if row["order"] is not None else row
        for row in case["turns"]
    ]}


def edits(order, task, rng, held_out):
    drink, snack = order[0], order[-1]
    if task == "milk":
        values = rng.sample([milk for milk in MILKS if milk != drink.milk], 2)
        templates = ("我想换个奶底，刚才那杯用{v}出，甜度和冰热照原来。", "刚那杯我改主意啦，奶底帮我用{v}，其余照单。") if held_out else (
            "那杯的奶换成{v}，其余不变。", "饮料的奶能改用{v}吗？别的照旧。", "请用{v}做刚才的饮料，其他都保留。")
        variants = [(v, [replace(drink, milk=v), *order[1:]], drink.name) for v in values]
    elif task == "quantity":
        templates = ("点心人数有点变动，刚下的那份按原数{v}一件，饮料照先前。", "吃的那项，在已经点好的基础上{v}一份就行。") if held_out else (
            "点心再{v}一份，喝的照旧。", "甜点数量{v}一份，别的都不动。", "原来的点心帮我{v}一份。")
        variants = [(word, [*order[:-1], replace(snack, quantity=snack.quantity + delta)], snack.name)
                    for word, delta in (("加", 1), ("减", -1))]
    elif task == "temperature":
        templates = ("冰热我最后定了，刚才那杯按{v}的出，甜度和用奶照原样。", "那杯入口想喝{v}的，规格里只看这一项。") if held_out else (
            "那杯做{v}的，其他照旧。", "冰热这项选{v}的，原单别的都保留。", "饮料设成{v}的，甜点不变。")
        variants = [(v, [replace(drink, temperature=v), *order[1:]], drink.name) for v in ("冰", "温热")]
    elif task == "target":
        value = "冰" if drink.temperature == "温热" else "温热"
        templates = (f"两种饮料里只动{{v}}的冰热，最后按{value}的出，另一种别跟着改。", f"只把{{v}}做成{value}的，剩下那杯还是原来的喝法。") if held_out else (
            f"只改{{v}}，做{value}的，其他照原单。", f"把{{v}}换成{value}的，另一杯照旧。", f"我只调整{{v}}的温度，最后要{value}的。")
        variants = [(item.name, [replace(x, temperature=value) if x == item else x for x in order], item.name)
                    for item in order[:2]]
    else:
        templates = ("我这单少留一项，{v}就从订单上撤下来，别的仍然要。", "{v}先别算在里面了，其余帮我照之前留好。") if held_out else (
            "取消{v}，剩下的照原单。", "{v}不要了，别的都保留。", "麻烦去掉{v}，只改这一项。")
        variants = [(item.name, [x for x in order if x != item], item.name) for item in (drink, snack)]
    template = rng.choice(templates)
    rng.shuffle(variants)
    return [(template.format(v=value), updated, changed) for value, updated, changed in variants]


def generate_pair(index, rng, held_out):
    task = TASKS[index % len(TASKS)]
    order, menu = sample_order(rng, "two_drinks" if task == "target" else task,
                               HELD_OUT_NAMES if held_out else TRAIN_NAMES)
    if task == "quantity":
        order[-1] = replace(order[-1], quantity=rng.choice((2, 3)))
    if task == "target":
        order[1] = replace(order[1], temperature=order[0].temperature)
    root_id = f"{'test' if held_out else 'train'}-pair-{index:04}"
    system = SYSTEM["zh"] + "\n你是咖啡馆店员。确认时说出当前订单的品名、数量和客人指定的规格。\n本店菜单：" + "、".join(menu)

    def turn(user, current, kind, changed=None):
        return {"user": user, "assistant": confirmation(current, kind, rng), "order": [asdict(item) for item in current],
                "task": kind, "changed": changed}

    first = turn(initial_order(order, rng, held_out), order, "order")
    aside = rng.choice((
        ("我先回条消息。", "好，你慢慢来。"), ("能给我拿一张纸巾吗？", "好呀，给你一张纸巾。"),
        ("我在这儿等朋友，可以吗？", "可以，这里有空位。"),
    ))
    recap = "离开前帮我数一遍最后这单，规格也念上。" if held_out else "麻烦确认下现在的整单和规格。"
    cases = []
    for side, (utterance, updated, changed) in enumerate(edits(order, task, rng, held_out)):
        second = turn(utterance, updated, "edit", changed)
        if index % 3 == 0 and task != "cancel":
            v = rng.choice([sugar for sugar in SUGARS if sugar != updated[0].sugar])
            updated = [replace(updated[0], sugar=v), *updated[1:]]
            third = turn(f"第一杯饮料最后定{v}，其他照刚改过的来。", updated, "edit", updated[0].name)
        else:
            third = dict(user=aside[0], assistant=aside[1], order=None, task="aside", changed=None)
        case = {"id": f"{root_id}-{side}", "scenario": task, "menu": menu, "system": system,
                "turns": [first, second, third, turn(recap, updated, "recap")]}
        for row in case["turns"]:
            if row["order"] is not None and not check_confirmation(row["assistant"], row["order"], menu)[0]:
                raise ValueError(f"Invalid order reference for {case['id']}: {row}")
        cases.append(case)
    if cases[0]["turns"][1]["order"] == cases[1]["turns"][1]["order"]:
        raise ValueError(f"Pair has identical updated orders: {root_id}")
    return {"id": root_id, "scenario": task, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, output = args.source, args.output
    output.mkdir(parents=True)
    test = output / "paired-test.jsonl"
    rng = random.Random(26112801)
    tests = [generate_pair(i, rng, True) for i in range(50)]
    write_rows(test, tests)
    test_sha = artifact_hash(test)
    print(f"Frozen {len(tests)} edit pairs: {test_sha}", flush=True)
    old = list(records(source / "train.jsonl"))
    slots = [i for i, row in enumerate(old) if row["task"] == "grounded-dialogue" and row["language"] == "zh"]
    if len(slots) != 2400:
        raise ValueError("Expected exactly 2,400 Chinese grounded-dialogue rows")
    rng = random.Random(26112802)
    train_cases = [with_state(case) for i in range(len(slots) // 2) for case in generate_pair(i, rng, False)["cases"]]
    menu = {name for pair in tests for name in pair["cases"][0]["menu"]}
    if menu & {name for case in train_cases for name in case["menu"]}:
        raise ValueError("Paired-test names overlap with the new training menus")
    for index, case in zip(slots, train_cases, strict=True):
        messages = [{"role": "system", "text": case["system"]}]
        for turn in case["turns"]:
            messages.extend(({"role": "user", "text": turn["user"]}, {"role": "assistant", "text": turn["assistant"]}))
        old[index] = {**old[index], "messages": messages, "source": "explicit-order-state", "task": "order-state"}
    train_path, validation_path = output / "train.jsonl", output / "validation.jsonl"
    write_rows(train_path, old)
    shutil.copyfile(source / "validation.jsonl", validation_path)
    manifest = {"paired_test_sha256": test_sha, "train_sha256": artifact_hash(train_path),
                "validation_sha256": artifact_hash(validation_path), "old_test_sha256": artifact_hash(source / "test.jsonl"),
                "replaced_rows": len(slots), "untouched_rows": len(old) - len(slots), "test_pairs": len(tests)}
    (output / "training.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
