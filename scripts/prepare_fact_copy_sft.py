"""Replace the narrow factual subset with paired examples of copying context values."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import shutil

from scripts.prepare_general_sft import RELATIONS, canon, turns, variants, write_rows
from scripts.train_bpe import artifact_hash, records


KINDS = ("color", "keys", "date", "bag", "menu", "count", "destination", "loan")
LANGUAGES = ("zh", "en")

NAMES = {
    "zh": ("林 江 周 许 夏 唐 何 殷 陆 温 宋 简 叶 秦 沈 白 李 程".split(),
           "一桐 书瑶 望川 明音 知遥 青圆 溪文 时安 子晴 暖春 海宁 落舟 云秋 予星 文枝 月深 欣竹 冬野".split()),
    "en": ("Mira Rosa Isaac Nora Hannah Theo Leo Maya Evan Kara Jessie James Elias Hazel Iris Nina Vera Rowan".split(),
           "Bell Brooks Chen Cole Diaz Flores Grey Hill King Lee Moss Nguyen Park Reed Shaw Stone Wells Young".split()),
}


def compounds(language, prefixes, heads):
    sep = "" if language == "zh" else " "
    return [f"{prefix}{sep}{head}" for prefix in prefixes.split() for head in heads.split()]


def value_library(language):
    if language == "zh":
        return (
            compounds(language, "浅 深 灰 淡 暖 雾 亮 珍珠", "青色 蓝色 金色 褐色 红色 绿色 黄色 紫色"),
            compounds(language, "玄关 窗边 走廊 阁楼 阳台 门口 书桌 茶几 楼梯", "抽屉 木盒 篮子 柜子"),
            [f"{month}月{day}日" for month in range(1, 13) for day in range(1, 29)],
            compounds(language, "蓝布 红条纹 防水 格纹 折叠 小号 木柄", "笔袋 毛巾 水壶 围巾 手套 雨披 鞋套 工具包"),
            compounds(language, "青梅 蜜桃 焦糖 桂花 黑芝麻 紫薯 红豆 燕麦 青提 金桔", "拿铁 奶冻 司康 乌龙 酸奶 曲奇"),
            [str(n) for n in range(1, 100)],
            compounds(language, "石桥 青禾 西溪 柳湾 榆坡 枫港 北湖 东林 长桥", "汽车站 文化馆 码头 广场 东门 停车场"),
            compounds(language, "蓝色 旧款 折叠 木制 白边 条纹 备用", "雨伞 剪刀 台灯 画框 望远镜 手电筒"),
        )
    months = "January February March April May June July August September October November December".split()
    return (
        compounds(language, "light dark dusty vivid pale warm deep muted", "blue red green gold brown pink purple orange"),
        compounds(language, "entryway bedside kitchen hallway office attic laundry", "drawer basket cupboard shelf"),
        [f"{month} {day}" for month in months for day in range(1, 29)],
        compounds(language, "striped blue red travel leather folding green small", "notebook towel scarf flask gloves raincoat"),
        compounds(language, "peach honey lemon almond maple oat berry sesame ginger mint", "tea latte muffin biscuit pudding tart"),
        [str(n) for n in range(1, 100)],
        compounds(language, "Orchard Willow Maple Pine Harbor River Cedar Rose", "Station Market Hall Park"),
        compounds(language, "brass wooden spare silver folding plain striped", "compass torch ruler umbrella frame"),
    )


def value_splits():
    rng = random.Random(51793)
    output = {}
    test_values = set()
    train_values = set()
    numbers = [str(n) for n in range(1, 100) if n not in (7, 8, 9, 10)]
    random.Random(4895).shuffle(numbers)
    for language in LANGUAGES:
        forbidden = {canon(x) for row in RELATIONS[language] for x in variants(row[-1])}
        for kind, values in zip(KINDS, value_library(language), strict=True):
            if kind == "count":
                pool = numbers.copy()
            else:
                pool = sorted({value for value in values if canon(value) not in forbidden})
                rng.shuffle(pool)
            test_size = max(6, len(pool) // 5)
            test, train = pool[:test_size], pool[test_size:]
            if len(train) < 15:
                raise ValueError(f"Insufficient train values for {language}/{kind}")
            output[language, kind] = train, test
            test_values.update(canon(v) for v in test)
            train_values.update(canon(v) for v in train)
    if test_values & train_values:
        raise ValueError("A held-out answer is present in a factual training pool")
    return output


# The same relations as the earlier fact experiment, with explicit continuation or extraction prompts.
SENTENCES = {
    "zh": (
        ("{name}拿了{value}的雨伞", "{name}拿的雨伞是什么颜色？", "雨伞颜色"),
        ("{name}把钥匙放在{value}", "{name}把钥匙放在哪儿？", "钥匙位置"),
        ("{name}在{value}去看展览", "{name}几月几日去看展览？", "看展日期"),
        ("{name}的袋子里装着{value}", "{name}的袋子里装的是什么？", "袋中物品"),
        ("{name}点的是{value}", "{name}点的是哪种食物或饮品？", "点单品名"),
        ("{name}拿走了{value}张照片", "{name}拿走了几张照片？", "照片张数"),
        ("{name}的车开往{value}", "{name}的车开到哪儿？", "目的地"),
        ("{name}借走了{value}", "{name}借走的东西是什么？", "借用物品"),
    ),
    "en": (
        ("{name} took the {value} umbrella", "What color was {name}'s umbrella?", "Umbrella color"),
        ("{name} left their keys in the {value}", "Where did {name} leave the keys?", "Key location"),
        ("{name} planned to visit the exhibit on {value}", "On which date did {name} plan to visit?", "Visit date"),
        ("{name} packed the {value} in a bag", "What did {name} pack in the bag?", "Bag item"),
        ("{name} ordered the {value}", "What menu item did {name} order?", "Menu item"),
        ("{name} bought {value} postcards", "How many postcards did {name} buy?", "Postcard count"),
        ("{name} was headed to {value}", "Which destination was {name} headed to?", "Destination"),
        ("{name} borrowed the {value}", "What did {name} borrow?", "Borrowed object"),
    ),
}


def prompt_text(language, style, statements, named_values, field, question, target, heldout):
    if language == "zh":
        if style == "records":
            records = "\n".join(f"姓名：{name}，{field}：{value}" for name, value in named_values)
            ask = f"请核对 {target} 的{field}。" if heldout else f"只抄写 {target} 对应的{field}一项。"
            return f"{records}\n{ask}只写值。"
        body = "。".join(statements) + "。"
        if heldout:
            return f"核对下面的情况。\n{body}\n{question}\n将原文里的值填入答案，只填该值。"
        return f"{body}\n{question}\n照抄原文对应的值，只写答案。"
    if style == "records":
        records = "\n".join(f"Name: {name}; {field}: {value}" for name, value in named_values)
        ask = f"Look up {field.lower()} for {target}." if heldout else f"Copy the {field.lower()} for {target}."
        return f"{records}\n{ask} Give only the value."
    body = ". ".join(statements) + "."
    if heldout:
        return f"Check these details.\n{body}\n{question}\nFill in the original value and nothing else."
    return f"{body}\n{question}\nCopy the exact value from the text. Give only the answer."


def generate_pairs(language, n, split, pools, seed):
    heldout = split == "test"
    rng = random.Random(seed)
    left, right = NAMES[language]
    names = [a + ("" if language == "zh" else " ") + b for a in left for b in right]
    rng.shuffle(names)
    names = names[:56] if heldout else names[56:]
    seen = set()
    for group in range(n):
        index = group % len(KINDS)
        kind = KINDS[index]
        sentence, question, field = SENTENCES[language][index]
        values = pools[language, kind][heldout]
        style = "records" if group % 3 == 0 else "prose"
        for _ in range(300):
            pair_names = rng.sample(names, 2)
            a, b = rng.sample(values, 2)
            target = rng.randrange(2)
            ordered = (target, 1 - target) if (group // len(KINDS)) % 2 == 0 else (1 - target, target)
            pair_id = f"copy-{split}-{language}-{group:04}"
            rows = []
            for i, ordered_values in enumerate(((a, b), (b, a))):
                nd = [(pair_names[j], ordered_values[j]) for j in ordered]
                facts = [sentence.format(name=name, value=value) for name, value in nd]
                user = prompt_text(language, style, facts, nd, field, question.format(name=pair_names[target]),
                                   pair_names[target], heldout)
                rows.append({
                    "id": f"{pair_id}-{i}", "pair": pair_id, "kind": kind, "style": style,
                    "target_first": ordered[0] == target, "language": language, "task": "fact",
                    "answer": ordered_values[target], "other": ordered_values[1 - target],
                    "messages": turns(language, (user,)),
                })
            fingerprints = {canon(row["messages"][-1]["text"]) for row in rows}
            if len(fingerprints) == 2 and not fingerprints & seen:
                seen.update(fingerprints)
                yield from rows
                break
        else:
            raise ValueError(f"Could not form a new copy pair {language}/{kind}/{group}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    old, new = args.source, args.output
    new.mkdir(parents=True)
    original = json.loads((old / "benchmark.json").read_text(encoding="utf-8"))
    if original["test_sha256"] != artifact_hash(old / "test.jsonl"):
        raise ValueError("The original frozen test has changed")

    pools = value_splits()
    novel = [row for language, groups in (("zh", 90), ("en", 30))
             for row in generate_pairs(language, groups, "test", pools, 3077)]
    write_rows(new / "novel-facts.jsonl", novel)
    shutil.copyfile(old / "test.jsonl", new / "test.jsonl")
    manifest = {**original, "novel_sha256": artifact_hash(new / "novel-facts.jsonl"), "novel_pairs": len(novel) // 2}
    with (new / "benchmark.json").open("x", encoding="utf-8") as out:
        json.dump(manifest, out, ensure_ascii=False, indent=2)
        out.write("\n")
    print(json.dumps(manifest, ensure_ascii=False), flush=True)

    replacements = {lang: iter(generate_pairs(lang, size, "train", pools, 3077))
                    for lang, size in (("zh", 1125), ("en", 375))}
    total = Counter()
    seen_values = set()
    rows = []
    for old_row in records(old / "train.jsonl"):
        row = old_row
        if row["task"] == "fact":
            fresh = next(replacements[row["language"]])
            row = {**old_row, "source": "fact-copy", "messages": fresh["messages"] + [
                {"role": "assistant", "text": fresh["answer"]},
            ]}
            total[row["language"], fresh["kind"], fresh["style"]] += 1
            seen_values.update(canon(x) for x in (fresh["answer"], fresh["other"]))
        rows.append(row)
    hidden_values = {canon(x) for q in novel for x in (q["answer"], q["other"])}
    if seen_values & hidden_values or any(next(stream, None) is not None for stream in replacements.values()):
        raise ValueError("The training counts have changed or a held-out value leaked")
    write_rows(new / "train.jsonl", rows)
    shutil.copyfile(old / "validation.jsonl", new / "validation.jsonl")
    payload = {
        "train_sha256": artifact_hash(new / "train.jsonl"), "validation_sha256": artifact_hash(new / "validation.jsonl"),
        "fact_examples": sum(total.values()), "unchanged_examples": len(rows) - sum(total.values()),
        "distinct_fact_values": len(seen_values), "distinct_hidden_fact_values": len(hidden_values),
        "counts": {"/".join(key): count for key, count in sorted(total.items())},
        **manifest,
    }
    with (new / "training.json").open("x", encoding="utf-8") as out:
        json.dump(payload, out, ensure_ascii=False, indent=2)
        out.write("\n")
    print(json.dumps({k: v for k, v in payload.items() if k != "counts"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
