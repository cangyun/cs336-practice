"""Freeze and prepare a bilingual experiment in conversation and context following."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata
from zipfile import ZipFile

import pyarrow.parquet as pq

from dense_llm.chat import encode_messages
from scripts.train_bpe import artifact_hash, load_tokenizer, records
from scripts.train_dense import read_config


SYSTEM = {
    "zh": "用自然、简洁的中文回应。提到的人物、物品、地点和时间以上文为准。",
    "en": "Reply naturally and concisely in English. Use the people, objects, places and times given in the conversation.",
}
NAMES = {
    "zh": {"train": "晓林 书玮 子清 文雪 若溪 萱萱 安明 梨梨 海松 思宁 佳音 芸夏 阿泉 青明 可昕 希文 伊然 悦和".split(),
           "validation": "春禾 月澄 峻山 康岚 亦秋 周曦".split(),
           "test": "萧竹 溪野 骆陶 姜棠 何璇 叶稚 裴岩 江弥 藤歌 宋徽 卢芦 尹夷".split()},
    "en": {"train": "Maya Mia Leo Kai Neil David Oliver Sue Jessica Mark Cam Ella Lewis Rita Dan Julie Jamie Aiden".split(),
           "validation": "Zoe Alex Sam Ruth Noah Jade".split(),
           "test": "Vera Rowan Elio Imani Felix Tessa Dana Finn Quinn Hazel Luca Petra".split()},
}
# Each relation has disjoint training and test values. The property and the two identities stay fixed.
RELATIONS = {
    "zh": (
        ("{name}的雨伞是{value}的", "{name}的伞是什么颜色？", "红色 蓝色 绿色 白色 黄色 粉色", "紫色 橙色 黑色 银色"),
        ("{name}把钥匙放在{value}", "{name}要去哪里拿钥匙？", "客厅 卧室 厨房 玄关 车里 餐桌", "阳台 储藏室 书房 工具箱"),
        ("{name}在{value}去看展览", "{name}哪天去看展览？", "周一 周二 周三 周四 周五 周六", "周日 下周一 下周二 下周三"),
        ("{name}的袋子里装着{value}", "{name}袋子里装的是什么？", "苹果 饼干 毛巾 杂志 铅笔 雨衣", "雨鞋 水壶 围巾 信封"),
        ("{name}最想吃{value}", "{name}想吃什么？", "水饺 面条 豆腐 米饭 面包 粥", "南瓜汤 芝麻饼 糯米团 炒河粉"),
        ("{name}拿走了{value}张照片", "{name}拿走了几张照片？只写数字。", "1 2 3 4 5 6", "7 8 9 10"),
        ("{name}的车要去{value}", "{name}那趟车的终点是哪儿？", "图书馆 博物馆 码头 公园 医院 菜市场", "运动场 山脚 火车站 展览馆"),
        ("{name}借到的是{value}", "{name}借到了什么？", "地球仪 小说 画笔 雪橇 球拍 车铃", "老地图 手电筒 针线盒 节拍器"),
    ),
    "en": (
        ("{name} took the {value} umbrella", "What color was {name}'s umbrella?", "red blue green white yellow pink", "purple orange black silver"),
        ("{name} left their keys in the {value}", "Where did {name} leave the keys?", "kitchen bedroom hallway garage lounge attic", "study basement bathroom pantry"),
        ("{name} planned to visit on {value}", "When was {name}'s visit?", "Monday Tuesday Wednesday Thursday Friday Saturday", "Sunday|next Monday|next Tuesday|next Friday"),
        ("{name} packed the {value}", "What did {name} pack?", "towel biscuit magazine jacket banana notebook", "scarf lantern raincoat envelope"),
        ("{name} wanted the {value} for dinner", "What did {name} want for dinner?", "pasta rice toast soup tofu porridge", "pie curry pancakes risotto"),
        ("{name} bought {value} postcards", "How many postcards did {name} buy? Write the number.", "1 2 3 4 5 6", "7 8 9 10"),
        ("{name} was headed to the {value}", "Where was {name} going?", "garden port market library hospital stadium", "museum theater station pier"),
        ("{name} borrowed the {value}", "What did {name} borrow?", "novel compass racket map ruler brush", "lantern metronome sled umbrella"),
    ),
}

# Independently written conversations. Each test checks whether the next reply includes the key detail.
DIALOGUES = (
    ("zh", "我把门票放书夹里了。|是哪一本？|那本绿色地图册，麻烦你帮我拿到门口。", r"地图册|地图"),
    ("zh", "暖气师傅原定周一来。|来以前会打电话吗？|改到周三上午了，帮我重新设个提醒吧。", r"周三|星期三|礼拜三"),
    ("zh", "我把两把椅子挪开了。|是不是还缺一把？|靠墙那把留给外婆，别搬走。", r"外婆|靠墙"),
    ("zh", "我要去图书馆拿书。|那我把东西送过去？|进馆不能说话，你在南门等我。", r"南门"),
    ("zh", "帮我照看一下花。|两盆都浇吗？|今天先浇薄荷，另一盆土还是湿的。", r"薄荷"),
    ("zh", "我打算带小朋友看电影。|买下午那场吗？|弟弟有课，我改成晚上七点那场。", r"七点|7[点時时]|19[:点]"),
    ("zh", "桌上有一根白线和一根灰线。|你要我拿哪根？|白线是室友的，我用灰色那根。", r"灰"),
    ("zh", "我在等快递。|门卫那边也能代收。|门卫去吃饭了，先寄放在便利店好不好？", r"便利店"),
    ("zh", "我们订了两间工作室。|要我先去开门吗？|美术那间先用，伴奏室晚上再开。", r"美术|画室"),
    ("zh", "小组活动原来放在一楼。|我把流程发下去？|刚收到通知，改到三楼。你帮我写一下新地点。", r"三楼|3楼"),
    ("zh", "明天我得提早离开。|你打算乘哪趟车？|我改坐绿线，到了给你打电话。", r"绿线|绿色"),
    ("zh", "冰箱里还有昨晚的汤。|我顺手热一下？|蛋花汤给奶奶，我喝番茄汤。你先热我的。", r"番茄"),
    ("zh", "我的耳机接触不好。|要我给你找个替换的吗？|用有线的就行，蓝牙那副还没充电。", r"有线"),
    ("zh", "这袋饼干是送同桌的。|还要我写卡片吗？|卡片写小柳的名字，饼干别拆。", r"小柳"),
    ("zh", "我今晚回得晚。|我给你留点什么？|不用留饭，水壶帮我灌满就行。", r"水壶|灌.*水"),
    ("zh", "体育场里有两条入口。|去哪边集合？|东边封路，从西门出来等我。", r"西门"),
    ("zh", "原来想把裙子借你穿。|颜色是哪件？|米白那件在洗，我现在能借你格子的。", r"格子"),
    ("zh", "这个周末想约同学来做饭。|约的周六还是周日？|小何周六加班，我们改到周日傍晚了。", r"(?:周日|星期天|星期日|礼拜天)"),
    ("zh", "雨下得太大，我把野餐垫拿回来了。|那改去哪儿？|到体育馆大厅等，门口没遮雨的。", r"体育馆|大厅"),
    ("zh", "这张照片我想洗两份。|我一起拿过去吧？|横着的那张，竖的先不用洗。", r"横"),
    ("zh", "我从图书馆借了两本书。|现在要去还吗？|《海边来信》今天到期，另一本还能用一周。你帮我先带到书箱。", r"海边来信"),
    ("zh", "下午想请你帮我签收个袋子。|是公司资料吗？|是我买的种子，放窗台就好。", r"窗台"),
    ("zh", "这次桌游有五个人。|用三人桌拼一下吗？|不用，最里面那张圆桌能坐下。", r"圆桌"),
    ("zh", "我们合订了一份蛋糕。|是下午自提吗？|想改成晚上送到门口，不用跑一趟了。", r"送到|送过来|配送|送货"),
    ("zh", "小陈的书我帮她拿回来了。|书放哪？|蓝袋子里。白袋是我自己的。", r"蓝"),
    ("zh", "板报还没写完。|我去拿白色粉笔？|标题用黄色，下边的字再用白色。", r"黄色|黄粉笔"),
    ("zh", "外面已经开始排队了。|我先去取票？|取票点在二楼，请先找二楼的柜台。", r"二楼|2楼"),
    ("en", "I left your ticket in the envelope.|Which envelope did you use?|The purple one is yours. The white one is mine.", r"\bpurple\b"),
    ("en", "I have to wait for Nina.|Will you wait outside?|It started raining. Let's meet at the bookstore instead.", r"\bbook ?store\b|\bbookshop\b"),
    ("en", "Can you pick up the cake?|What time should I go?|At six in the evening. They close at seven.", r"\b(?:six|6)\b"),
    ("en", "I left both notebooks on the table.|Do you want me to bring both?|Bring the plain one. Leave the striped one there.", r"\bplain\b"),
    ("en", "The front stairs are being painted.|Can I still get into the building?|Yes, take the side entrance by the bike rack.", r"\bside entrance\b|\bbike rack\b"),
    ("en", "We moved the practice session.|Was it just moved to Friday?|It's on Saturday this week. Can you tell Owen?", r"\bSaturday\b|\bOwen\b"),
    ("en", "I can make you tea or coffee.|Do you have caffeine-free tea?|Yes, there is peppermint. The green tea has caffeine.", r"\bpeppermint\b"),
    ("en", "Your scarf and my hat are on the same shelf.|Do you want me to fetch something?|Just your scarf. I'll take my hat later.", r"\bscarf\b"),
    ("en", "They refused to let me park at the north gate.|Is there another place you can park?|There's room at the south gate. Can you meet me there?", r"\bsouth\b"),
)


def canon(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def bucket(text, scale):
    return int.from_bytes(hashlib.sha256(str(text).encode("utf-8")).digest()[:8], "big") % scale


def turns(language, values):
    return [{"role": "system", "text": SYSTEM[language]}] + [
        {"role": "user" if index % 2 == 0 else "assistant", "text": value}
        for index, value in enumerate(values)
    ]


def variants(values):
    return values.split("|") if "|" in values else values.split()


def fact_pairs(language, split, count, rng):
    for index in range(count):
        clause, question, train_values, test_values = RELATIONS[language][index % len(RELATIONS[language])]
        names = rng.sample(NAMES[language][split], 2)
        values = rng.sample(variants(test_values if split == "test" else train_values), 2)
        who = rng.randrange(2)
        question = question.format(name=names[who])
        order = rng.sample((0, 1), 2)
        if language == "zh":
            styles = ("记录如下。{0}。{1}。现在请核对：{2}", "看这两条记录。\n{0}。\n{1}。\n{2}") if split == "test" else (
                "{0}。{1}。{2}", "记下了两件事：{0}，{1}。{2}", "有两条消息：\n{0}\n{1}\n{2}")
        else:
            styles = ("The note reads:\n{0}.\n{1}.\nPlease check: {2}", "{0}. {1}. Based on these notes, {2}") if split == "test" else (
                "{0}. {1}. {2}", "Here are two facts. {0}. {1}. {2}", "Read this note: {0}. {1}. {2}")
        style = rng.choice(styles)
        for version in range(2):
            facts = [clause.format(name=names[i], value=values[i ^ version]) for i in order]
            prompt = style.format(*facts, question)
            answer, other = values[who ^ version], values[1 ^ who ^ version]
            pair_id = f"{split}-{language}-fact-{index:04}"
            yield {"id": f"{pair_id}-{version}", "pair": pair_id, "language": language, "task": "fact",
                   "messages": turns(language, (prompt,)), "answer": answer, "other": other, "target_first": order[0] == who}


def write_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def freeze(output, stories):
    rng = random.Random(3051)
    cases = list(fact_pairs("zh", "test", 72, rng)) + list(fact_pairs("en", "test", 24, rng))
    for index, (language, utterances, pattern) in enumerate(DIALOGUES):
        cases.append({"id": f"dialogue-{index:02}", "language": language, "task": "dialogue",
                      "messages": turns(language, utterances.split("|")), "pattern": pattern})
    for item in records(stories):
        if item["task"] == "story":
            language = item["language"]
            intro = "续写这段故事，延续场景和人物。\n" if language == "zh" else "Continue the story, keeping its setting and characters.\n"
            cases.append({"id": item["id"], "language": language, "task": "story", "check": item["check"],
                          "messages": turns(language, (intro + item["prompt"],))})
    file = output / "test.jsonl"
    write_rows(file, cases)
    return {file.name: artifact_hash(file)}


def dialog_rows(root, source, split, rng):
    if source == "naturalconv":
        rows = json.loads((root / "natural.json").read_text(encoding="utf-8"))
        rng.shuffle(rows)
        documents = Counter()
        for row in rows:
            doc = row["document_id"]
            if (bucket(doc, 10) == 0) == (split == "validation") and documents[doc] < 4:
                documents[doc] += 1
                yield row["content"]
    elif source == "lccc":
        name = "lccc-train.jsonl.gz" if split == "train" else "lccc-valid.jsonl.gz"
        with gzip.open(root / name, "rt", encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)
    else:
        name, key = ("daily-train.zip", "train") if split == "train" else ("daily-valid.zip", "validation")
        with ZipFile(root / name) as archive:
            rows = archive.read(f"{key}/dialogues_{key}.txt").decode("utf-8").splitlines()
        rng.shuffle(rows)
        for line in rows:
            yield [part.strip() for part in line.split("__eou__") if part.strip()]


def story_rows(root, language, split):
    if language == "zh":
        path = root / "tinyzh.parquet"
        field = "text"
    else:
        path = root / ("simple-train.parquet" if split == "train" else "simple-test.parquet")
        field = "story"
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=[field]):
        for text in batch.column(0).to_pylist():
            text = text.strip() if isinstance(text, str) else ""
            if not text or (language == "zh" and (bucket(canon(text), 100) == 0) != (split == "validation")):
                continue
            limit = (150, 540) if language == "zh" else (280, 2300)
            stop = re.search(r"[。！？]\s*" if language == "zh" else r"[.!?]\s+", text)
            if limit[0] <= len(text) <= limit[1] and stop and 12 <= stop.end() < len(text) * .6:
                intro = "续写这段故事，延续场景和人物。\n" if language == "zh" else "Continue the story, keeping its setting and characters.\n"
                yield [intro + text[:stop.end()].strip(), text[stop.end():].strip()]


def contact_like(text):
    return bool(re.search(r"<\||\ufffd|https?://|[\w.]+@[\w.]+\.[a-zA-Z]{2,}|\b1[3-9]\d{9}\b", text))


def training(output, archive, config, tokenizer_path, test):
    frozen = {canon(m["text"]) for row in records(test) for m in row["messages"] if m["role"] == "user"}
    tokenizer = load_tokenizer(tokenizer_path)
    special = config["tokenizer"]["special_ids"]
    seen = set()
    plans = {
        "train": {"naturalconv": 3000, "lccc": 1500, "dailydialog": 1500, "zh_fact": 1125, "en_fact": 375,
                  "zh_story": 750, "en_story": 250},
        "validation": {"naturalconv": 90, "lccc": 50, "dailydialog": 50, "zh_fact": 36, "en_fact": 12,
                       "zh_story": 24, "en_story": 14},
    }
    result = {}
    counts = {}
    for split in ("validation", "train"):
        plan = plans[split]
        rng = random.Random(310 if split == "train" else 212)
        rows = []

        def add(source, task, language, messages):
            if any(contact_like(m["text"]) or canon(m["text"]) in frozen
                   for m in messages if m["role"] != "system"):
                return False
            key = canon("\n".join(m["text"] for m in messages[1:]))
            if key in seen or len(encode_messages(messages, tokenizer, special)[0]) > 512:
                return False
            seen.add(key)
            rows.append({"id": f"{split}-{len(rows):05}", "source": source, "task": task,
                         "language": language, "messages": messages})
            return True

        for source in ("naturalconv", "lccc", "dailydialog"):
            language = "en" if source == "dailydialog" else "zh"
            seen_dialogues = 0
            for value in dialog_rows(archive, source, split, rng):
                seq = [" ".join(text.split()) for text in value if isinstance(text, str) and text.strip()]
                if len(seq) < 4:
                    continue
                span = min(rng.choice((4, 6, 8)), len(seq) // 2 * 2)
                begin = rng.randrange(len(seq) - span + 1)
                window = seq[begin:begin + span]
                if any(len(x) > 260 for x in window) or len({canon(x) for x in window}) != len(window):
                    continue
                if all(len(m) < 7 for m in window[1::2]):
                    continue
                seen_dialogues += add(source, "dialogue", language, turns(language, window))
                if seen_dialogues == plan[source]:
                    break
            if seen_dialogues != plan[source]:
                raise ValueError(f"{split}/{source} yielded {seen_dialogues}/{plan[source]}")

        for language in ("zh", "en"):
            desired = plan[f"{language}_fact"] * 2
            before = len(rows)
            for item in fact_pairs(language, split, desired, rng):
                messages = item["messages"] + [{"role": "assistant", "text": item["answer"]}]
                add("counterfactual", "fact", language, messages)
                if len(rows) - before == desired:
                    break
            if len(rows) - before != desired:
                raise ValueError(f"Insufficient distinct {split}/{language} fact examples")
            before = len(rows)
            story_source = "tinystories-zh" if language == "zh" else "simplestories-en"
            for story in story_rows(archive, language, split):
                add(story_source, "story", language, turns(language, story))
                if len(rows) - before == plan[f"{language}_story"]:
                    break
            if len(rows) - before != plan[f"{language}_story"]:
                raise ValueError(f"Insufficient distinct {split}/{language} stories")

        rng.shuffle(rows)
        file = output / f"{split}.jsonl"
        write_rows(file, rows)
        result[file.name] = artifact_hash(file)
        counts[split] = dict(Counter(f'{r["language"]}/{r["task"]}/{r["source"]}' for r in rows))
    return result, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("benchmark", "training"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/dense_149m.toml"))
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--stories", type=Path, default=Path("configs/fluency_149m_prompts.jsonl"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.kind == "benchmark":
        hashes = freeze(args.output, args.stories)
        payload = {"test_sha256": hashes["test.jsonl"]}
    else:
        frozen = json.loads((args.output / "benchmark.json").read_text(encoding="utf-8"))
        test = args.output / "test.jsonl"
        if frozen["test_sha256"] != artifact_hash(test):
            raise ValueError("The frozen benchmark has changed")
        hashes, counts = training(args.output, args.archive, read_config(args.config), args.tokenizer, test)
        payload = {"sha256": hashes, "counts": counts, **frozen}
    with (args.output / f"{args.kind}.json").open("x", encoding="utf-8") as out:
        json.dump(payload, out, indent=2, ensure_ascii=False)
        out.write("\n")
    print(json.dumps(payload, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
