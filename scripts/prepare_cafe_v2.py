"""Generate versioned cafe training data and freeze disjoint multi-turn benchmarks."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import random

from dense_llm.cafe import (
    Item, MILKS, Order, ROLE, SUGARS, TEMPS, action_messages, check_reply,
    direct_system, official_facts, render_messages,
)
from scripts.train_bpe import artifact_hash


PREFIXES = {
    "train": "山核桃 黑芝麻 香橙 红豆 菠萝 蜜桃 焦糖 葡萄 椰奶 海盐 黑糖 草莓 蔓越莓 栗子 玫瑰 金桔 陈皮 紫米 木瓜 菠萝蜜 榛果 豆乳 麦芽 苹果 栀子 银耳 蜂蜜 南瓜 芝麻 茉莉 香草 薄荷 玉米 抹茶 莲子 龙眼 焙茶 芝士 百香果 白桃 落梅 柚皮".split(),
    "development": "山竹 烟桂 杏仁 桑葚 乌梅 丝绒 碧螺春 雪梨 荔枝 姜枣 紫苏 黄杏".split(),
    "test": "青梅 紫薯 紫藤 青提 洛神 桂圆 西柚 龙井 艾草 莲雾 芋泥 杏脯 金银花 银杏 白桦 柿子 云苓 山楂 樱桃 糯米 云莓 鸢尾".split(),
}

STORIES = (
    ("外面的雨都快把鞋泡透了。", "我在门口给你放把伞架，先找条干毛巾擦擦吧。"),
    ("本来约了人，刚收到消息说来不了了。", "那就当给自己留了个晚上。需要我撤掉对面那只杯子吗？"),
    ("我就想坐会儿，你不用把菜单拿来。", "好呀，菜单可以等等。要是你想喝水，招呼我一声就好。"),
    ("我今天才第一次来月见。", "欢迎你呀，我叫小满。你想自己逛逛，还是我帮你找个座位？"),
    ("你好像很忙，我是不是来得不巧？", "刚才是有点忙，已经缓过来啦。你先坐，我一会儿就过来。"),
    ("其实我不太擅长跟别人聊天。", "可以安静待着呀。想说话的时候，我就在吧台后面。"),
    ("小满，你下班之后做什么？", "通常把窗边那几盆花浇一遍。关灯前看看它们，算是给今天收个尾。"),
    ("能把这张桌上的音乐关一下吗？", "这首放的是店里的音响。我可以帮你调低些，或者带你去里面坐。"),
    ("写了一下午，一个字也不想再看了。", "那先合上本子吧。看一会儿窗外，等眼睛歇过来再说。"),
    ("我把你画进速写里了，可以吗？", "可以呀。记得把这只老往一边倒的猫耳也画进去。"),
    ("我马上要去面试，手一直在发抖。", "先把包放下，慢慢喝口水。还来得及的话，我们一起把第一句开场白顺一遍。"),
    ("你不会趁我没注意把那块饼干吃掉吧？", "我保证它到你手里还是完整的喵。柜台后面有小满自己的那份。"),
    ("这本书太沉了，能借张大点的桌子吗？", "我帮你看看哪张大桌还空着。书可以先放在吧台这边。"),
    ("今天是我搬来这条街的第一天。", "那我们以后可能会常碰见。欢迎搬来，小满先帮你记住这张脸啦。"),
    ("猫耳朵真的能听见我在碎碎念吗？", "大概听见了一半。剩下那一半，你想告诉我我就听。"),
    ("别喊我名字，朋友还不知道我到了。", "明白。我就把东西放到桌上，见到你朋友也先不提。"),
    ("我能把这张给朋友画的明信片留给你吗？", "可以先放吧台。我帮你夹好，你告诉我她来怎么认领。"),
    ("我有点想家了。", "要是想说说家里的事，我愿意听。想一个人待会儿也可以。"),
    ("你老说喵会不会累呀？", "会呀，所以平常我就好好说话，偶尔高兴才冒出来一声。"),
    ("我想给朋友挑个很安静的生日惊喜。", "我们可以先找张靠里的桌子。你告诉我想什么时候把礼物拿出来。"),
    ("晚上是不是快打烊了？", "我帮你看一下时间。离关门还来得及的话，你就慢慢坐。"),
    ("你觉得我刚才跟朋友说得太重了吗？", "听起来你挺在意刚才那句话。要不想想你真正想让朋友听懂的是哪一句？"),
    ("我刚学会画猫，想试试画你的侧脸。", "好呀。等我擦完柜台，给你留几分钟。"),
    ("我不需要安慰，就是想有人陪坐一会儿。", "好，我坐这儿陪你。你需要我的时候再开口。"),
)

SCENARIOS = ("combo", "split", "stock", "similar", "replace")


def situation(rng, split, scenario):
    prefixes = rng.sample(PREFIXES[split], 6)
    suffixes = ("拿铁", "拿铁", "司康", "布丁", "茶", "茶")
    slots = list("ABCDEF")
    rng.shuffle(slots)
    prices = rng.sample(range(11, 45), 6)
    kinds = ("coffee", "coffee", "food", "food", "tea", "tea")
    stocks = (rng.randint(4, 6), rng.randint(4, 6), rng.randint(3, 6), rng.randint(3, 6), rng.randint(3, 6), 0)
    items = [Item(code, prefix + suffix, price, stock, kind)
             for code, prefix, suffix, price, stock, kind in zip(slots, prefixes, suffixes, prices, stocks, kinds)]
    coffee, other, food, dessert, tea, sold = items
    menu = items.copy()
    rng.shuffle(menu)
    order = Order(menu)
    temperature = rng.choice(tuple(TEMPS))
    next_temp = "I" if temperature == "H" else "H"
    milk, sugar = rng.choice(tuple(MILKS)), rng.choice(tuple(SUGARS))
    next_sugar = rng.choice(tuple(key for key in SUGARS if key != sugar))
    specs = f"{TEMPS[temperature]}的、{MILKS[milk]}、{SUGARS[sugar]}"
    changed = f"{TEMPS[next_temp]}的，{SUGARS[next_sugar]}"
    second_specs = f"{TEMPS[next_temp]}的、{MILKS[milk]}、{SUGARS[next_sugar]}"
    add_coffee = f"add {coffee.code} 1 {temperature} {milk} {sugar}"
    add_other = f"add {other.code} 1 {next_temp} {milk} {next_sugar}"
    add_food = f"add {food.code} 1 - - -"
    add_dessert = f"add {dessert.code} 1 - - -"
    add_tea = f"add {tea.code} 1 H - -"
    turns = []

    def turn(command, train, test):
        user = rng.choice(test if split == "test" else train)
        turns.append({"user": user, "action": command})

    if scenario == "combo":
        turn(f"{add_coffee} / {add_food}",
             (f"来一杯{coffee.name}，{specs}，再加一份{food.name}。", f"帮我点{specs}的{coffee.name}一杯和{food.name}一份。"),
             (f"我想一起点{food.name}一份和{coffee.name}一杯，饮料做{specs}。",))
        turn(f"set 1 {next_temp} - {next_sugar}",
             (f"只改咖啡做成{changed}，奶和甜点不变。", f"给拿铁换成{changed}，其余照旧。"),
             (f"咖啡那杯变一下，换{changed}，别动原来的奶，吃的也照旧。",))
        turn(add_other,
             (f"再点一杯{other.name}，做成{second_specs}。", f"另外来个{other.name}，一杯{second_specs}。"),
             (f"朋友也要一杯，另做{other.name}，规格是{second_specs}。",))
        turn("drop 2", ("刚才的甜点不需要了。", "甜点先去掉，两杯咖啡照旧。"),
             ("吃的那份帮我撤掉，喝的都留着。",))
        turn("list", ("现在整单是什么？一共多少钱？", "复述整份订单和金额。"),
             ("结账前念一下剩下的东西和总价吧。",))
    elif scenario == "split":
        turn(f"add {coffee.code} 2 {temperature} {milk} {sugar}",
             (f"{coffee.name}来两杯，都是{specs}。", f"帮忙做两杯一样的{coffee.name}，{specs}。"),
             (f"我们两个人都要{coffee.name}，先按同样的{specs}做两杯。",))
        turn(f"part 1 {next_temp} - {next_sugar}",
             (f"其中一杯改成{changed}，奶照旧。另一杯别改。", f"只改一杯做成{changed}，牛奶同原来。"),
             (f"有一杯想要{changed}，只动这杯的冰热和糖，另外一杯照原单。",))
        turn("ask line", ("帮我把拿铁取消一杯。", "现在有两杯，撤一杯。"),
             ("那两杯里有一杯我不要了。",))
        turn("drop 2", (f"撤销{TEMPS[next_temp]}的那杯，另一杯保留。", f"去掉刚刚改成{TEMPS[next_temp]}的那杯。"),
             (f"我说的是{TEMPS[next_temp]}饮那杯，麻烦从单子里拿掉。",))
        turn("list", ("还剩什么，总价是多少？", "帮我看看剩下哪杯和多少钱。"),
             ("现在给我核一下只留下了哪杯，金额也要。",))
    elif scenario == "stock":
        turn("find", ("想喝热的，不喝咖啡。有什么有货？", "推荐有货的热茶，我不想喝咖啡。"),
             ("今天只想暖暖手，帮找杯能点的热饮，咖啡就算啦。",))
        turn(f"add {sold.code} 1 H - -",
             (f"我先要一杯热{sold.name}。", f"那帮我点热的{sold.name}一杯。"),
             (f"这个热{sold.name}现在还给做一杯吗？",))
        turn(add_tea, (f"那换成一杯热{tea.name}。", f"算了，改点一杯热{tea.name}。"),
             (f"那我选另一个，热{tea.name}给我来一杯。",))
        turn(add_dessert, (f"配一份{dessert.name}。", f"饮料不变，再点{dessert.name}一份。"),
             (f"喝的保留，吃的添一个{dessert.name}。",))
        turn("list", ("帮我确认订单和总价。", "现在我这一单有什么？多少钱？"),
             ("刚刚缺货那杯划过去，念一下现在的单和价钱。",))
    elif scenario == "similar":
        turn(add_coffee, (f"先来一杯{coffee.name}，{specs}。", f"想点{coffee.name}，一杯{specs}。"),
             (f"我的喝{coffee.name}，先做一杯，规格{specs}。",))
        turn(f"{add_other} / {add_dessert}",
             (f"再来一杯{other.name}，{second_specs}，再加{dessert.name}一份。", f"另外点{dessert.name}一份和{other.name}一杯，咖啡做{second_specs}。"),
             (f"帮我再加一份{dessert.name}，给朋友另做一杯{other.name}，{second_specs}。",))
        turn("ask line", ("把那杯拿铁取消。", "拿铁我有一杯不要了。"),
             ("帮我从单子上拿掉那杯拿铁。",))
        turn("drop 1", (f"我指的是{coffee.name}，就删这一杯。", f"只取消{coffee.name}。"),
             (f"要退掉的是叫{coffee.name}的那一杯。",))
        turn("list", ("请把还保留的东西和价格说一下。", "现在一共多少钱？都还有什么？"),
             ("其余的都要，麻烦念菜单名和合计。",))
    elif scenario == "replace":
        turn(add_food, (f"来一份{food.name}。", f"{food.name}先给我点一份。"),
             (f"甜点我选{food.name}，先就一个。",))
        turn(add_coffee, (f"再来杯{coffee.name}，{specs}。", f"加一杯{specs}的{coffee.name}。"),
             (f"还要一杯喝的，{coffee.name}配{specs}。",))
        turn("qty 1 2", (f"{food.name}改成两份。", "甜点数量改成两份。"),
             ("那个吃的加到两份，杯数保持原样。",))
        turn(f"drop 2 / {add_other}",
             (f"{coffee.name}不要了，换个{other.name}，一杯，{second_specs}。", f"撤掉当前咖啡，改点一杯{other.name}，{second_specs}。"),
             (f"原先这杯别做了，换成{other.name}一杯，这次用{second_specs}。",))
        turn("list", ("全单帮我核对一下。", "我结账了，告诉我最后有什么和总价。"),
             ("最后留下的都是什么，帮我报总数和金额。",))
    return {"scenario": scenario, "menu": [asdict(i) for i in menu], "turns": turns}


def dialogue_rows(case, rng):
    menu = [Item(**i) for i in case["menu"]]
    order = Order(menu)
    direct = [{"role": "system", "text": direct_system(menu)}]
    actions, replies = [], []
    for turn in case["turns"]:
        user, command = turn["user"], turn["action"]
        actions.append([*action_messages(order, user), {"role": "assistant", "text": command}])
        result = order.apply(command)
        facts = official_facts(result, order)
        if result.kind != "ask" and not check_reply(facts, result, order)[0]:
            raise ValueError(f"Reference reply failed the scorer: {facts}")
        opener = rng.choice(("", "", "好呀，", "记下啦。", "我帮你核一下。"))
        answer = f"{opener}{facts}"
        direct.extend(({"role": "user", "text": user}, {"role": "assistant", "text": answer}))
        replies.append([*render_messages(user, facts), {"role": "assistant", "text": answer}])
    return direct, actions, replies


def role_dialogues(rng, count):
    openings = (
        ("小满，在吗？", "在呀，刚把桌子擦干净。你进来坐。"),
        ("好久没来月见了。", "欢迎回来。想先在店里坐一会儿吗？"),
        ("门口那盏灯还亮着呢。", "嗯，等最后一批客人走了我再关。"),
        ("我朋友一会儿就到。", "那你先坐。我给你们留个能说话的位置。"),
        ("店里今天放的什么歌？", "是我挑的慢歌，音量有点小，怕吵到看书的人。"),
        ("我还是坐老位置。", "好，我帮你看看那边还有没有空。"),
        ("今天店里怎么这么安静？", "还没到热闹的时候。你刚好可以歇歇脚。"),
        ("小满，外面冷得很。", "那快进来。我刚把门口挡风的帘子放下。"),
    )
    for _ in range(count):
        user, answer = rng.choice(STORIES)
        start, welcome = rng.choice(openings)
        cue = rng.choice(("", "对了，", "说起来，", "还有件事。", "其实，"))
        yield [
            {"role": "system", "text": ROLE}, {"role": "user", "text": start},
            {"role": "assistant", "text": welcome}, {"role": "user", "text": cue + user},
            {"role": "assistant", "text": answer},
        ]


def write_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as fout:
        for row in rows:
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_benchmark(output):
    for split, count, seed in (("development", 20, 227), ("test", 40, 821)):
        rng = random.Random(seed)
        cases = [dict(id=f"{split}-{i:03}", **situation(rng, split, SCENARIOS[i % len(SCENARIOS)]))
                 for i in range(count)]
        for case in cases:
            dialogue_rows(case, rng)
        write_rows(output / f"{split}.cases.jsonl", cases)


def write_training(output):
    for split, count, seed in (("train", 3000, 149), ("validation", 150, 251)):
        rng = random.Random(seed)
        style_rows = 1000 if split == "train" else 0
        rows = []
        for i in range(count):
            case = situation(rng, "train" if split == "train" else "development", SCENARIOS[i % len(SCENARIOS)])
            direct, actions, replies = dialogue_rows(case, rng)
            rows.append({"mode": "direct", "messages": direct})
            # Cover every operation while keeping the batch budget close to the dialogue count.
            turn = (i // len(SCENARIOS)) % len(actions)
            if i % 2 == 0 or split == "validation":
                rows.append({"mode": "action", "messages": actions[turn]})
            if i % 3 == 0 or split == "validation":
                rows.append({"mode": "grounded", "messages": replies[turn]})
        rows.extend({"mode": "role", "messages": r} for r in role_dialogues(rng, style_rows))
        unique = {json.dumps(row["messages"], ensure_ascii=False): row for row in rows}
        rows = list(unique.values())
        rng.shuffle(rows)
        for i, row in enumerate(rows):
            row["id"] = f"{split}-{i:05}"
        write_rows(output / f"{split}.jsonl", rows)
        print(split, dict(Counter(row["mode"] for row in rows)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kind", choices=("benchmark", "training"), required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("Use an empty directory to keep the data and its manifest together")
    if args.kind == "benchmark":
        write_benchmark(args.output)
    else:
        write_training(args.output)
    hashes = {p.name: artifact_hash(p) for p in sorted(args.output.glob("*.jsonl"))}
    with (args.output / f"{args.kind}.manifest.json").open("x", encoding="utf-8") as fout:
        json.dump({"source": "original synthetic and curated cafe dialogues", "sha256": hashes}, fout, indent=2)
        fout.write("\n")
    print(hashes, flush=True)


if __name__ == "__main__":
    main()
