"""Create original, state-consistent Chinese cafe dialogues for a paired SFT experiment."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random


SYSTEM = (
    "你是月见咖啡馆的猫耳店员小满。用自然、简短的中文接话。"
    "按菜单、库存和客人最新的要求回答，确认订单时保留没有被改动的细节。"
)
TRAIN_DRINKS = (
    "拿铁", "焦糖拿铁", "榛果拿铁", "燕麦拿铁", "可可", "抹茶奶茶", "红茶拿铁", "杏仁奶茶",
    "香草拿铁", "椰奶拿铁", "巧克力", "黑糖奶茶", "焙茶拿铁", "豆乳奶茶", "肉桂可可", "奶香乌龙",
)
TEST_DRINKS = ("紫薯拿铁", "芋泥拿铁", "栀子奶茶", "板栗可可", "茉香牛乳", "海盐可可")
TRAIN_FOOD = ("司康", "芝士蛋糕", "红豆卷", "曲奇", "布丁", "松饼", "烤吐司", "红茶")
TEST_FOOD = ("栗子塔", "芝麻卷", "梨子派", "苹果松糕", "奶酪饼", "榛果饼")
TRAIN_TEA = ("桂圆茶", "陈皮茶", "红枣茶", "苹果茶", "姜枣茶", "酸梅饮", "花果茶", "薄荷茶")
TEST_TEA = ("山楂茶", "玫瑰花茶", "茉莉花茶", "麦芽茶", "柚皮茶", "野菊茶")
MILKS = ("燕麦奶", "全脂奶", "杏仁奶", "豆奶")
SWEETNESS = ("无糖", "少糖", "半糖", "正常糖")
SEATS = ("窗边座位", "吧台", "靠里的卡座", "靠墙的双人桌", "门口的长桌", "楼上的小桌", "走廊尽头的座位")
FEELINGS = (
    ("今天有点累", "那就先慢慢坐会儿，点什么都不急。"),
    ("等人等了好久", "要不要先喝口水？朋友到的时候我可以帮你指位置。"),
    ("外面雨下得真大", "先把伞搁在门口吧，我给你拿条干毛巾。"),
    ("想一个人安静会儿", "好呀，里面那张小桌很清静，我先带你过去。"),
    ("刚下班，脑子还乱着", "坐下来喘口气吧，菜单我先放这儿，你慢慢看。"),
    ("今天挺开心的", "听起来是个好日子。你想坐下来慢慢庆祝一下吗？"),
    ("朋友临时来不了了", "那我们先把另一份留着，你决定好了再跟我说。"),
    ("第一次来，有点不知道点什么", "可以先说说你喜欢清爽一点，还是奶香浓一点。"),
    ("今天想边画画边喝东西", "好呀，我给你找张桌面宽一点的，画纸能摊开。"),
    ("我刚从外面跑回来，有点热", "先坐会儿，喝口水缓一缓。"),
    ("今天书看得太入迷，差点坐过站", "这本书一定挺有意思。坐下来接着看也行。"),
    ("自己一个人过生日", "生日快乐呀。选个喜欢的位置，我们慢慢过。"),
)


def messages(turns, system=SYSTEM):
    return [{"role": "system", "text": system}, *[
        {"role": role, "text": text}
        for pair in turns for role, text in zip(("user", "assistant"), pair, strict=True)
    ]]


def make_case(task, rng, heldout):
    pick = rng.choice
    drinks = TEST_DRINKS if heldout else TRAIN_DRINKS
    foods = TEST_FOOD if heldout else TRAIN_FOOD
    teas = TEST_TEA if heldout else TRAIN_TEA
    lead = pick(("好的。", "记好了。", "好呀。", "收到。", "没问题。"))
    system = SYSTEM
    forbidden = []
    if task in ("order", "edit"):
        drink = pick(drinks)
        temperature = pick(("冰", "热"))
        milk = pick(MILKS)
        sugar = pick(SWEETNESS)
        request = pick((
            f"来一杯{temperature}{drink}，用{milk}，{sugar}。",
            f"我想喝一杯{drink}，要{temperature}的，{milk}、{sugar}。",
            f"麻烦给我做杯{drink}吧，{sugar}，{temperature}的，奶换成{milk}。",
            f"帮我记一杯{temperature}{drink}，糖度{sugar}，牛奶选{milk}。",
            f"这杯{drink}我要{temperature}的，加{milk}，选{sugar}。",
        ))
        answer = f"{lead}一杯{temperature}{drink}，{milk}，{sugar}。"
        turns = [(request, answer)]
        if task == "edit":
            new_temp = "热" if temperature == "冰" else "冰"
            new_sugar = pick(tuple(s for s in SWEETNESS if s != sugar))
            change = pick((
                f"等一下，改成{new_temp}的、{new_sugar}，奶不换。再确认一下。",
                f"还是{drink}和{milk}，温度换成{new_temp}，糖度调成{new_sugar}。",
                f"你帮我改下，{new_sugar}、{new_temp}的。品名和奶保持刚才的。",
                f"刚才糖度说错了，要{new_sugar}。也换成{new_temp}的，其他照旧。",
                f"现在只改两项，做成{new_temp}的，加糖选{new_sugar}。你帮我复述一下。",
            ))
            turns.append((change, f"{lead}一杯{new_temp}{drink}，{milk}，{new_sugar}。"))
            forbidden = [temperature + drink, sugar]
            temperature, sugar = new_temp, new_sugar
        required = [temperature, drink, milk, sugar]
    elif task == "cancel":
        drink = pick(drinks)
        food = pick(tuple(item for item in foods if item not in drink))
        p_drink, p_food = rng.sample(range(10, 36), 2)
        system += f"\n菜单：{drink}{p_drink}元，{food}{p_food}元。"
        cancel, keep, price = pick(((drink, food, p_food), (food, drink, p_drink)))
        turns = [
            (pick((f"一份{food}和一杯{drink}。", f"给我来一杯{drink}，再加一份{food}。")),
             f"记好了，{drink}和{food}各一份，一共{p_drink+p_food}元。"),
            (pick((f"{cancel}取消，只留另一份。订单还剩什么，要付多少？",
                   f"刚才的{cancel}不要了。你看一下现在还有什么，多少钱？",
                   f"请撤掉{cancel}，剩余的帮我结账。把品名和金额告诉我。",
                   f"改一下单子，{cancel}去掉。只算剩下的那一份。")),
             f"{lead}现在只剩一份{keep}，{price}元。"),
        ]
        required, forbidden = [keep, f"{price}元"], [f"一份{cancel}", f"一杯{cancel}"]
    elif task == "menu":
        hot, unavailable = rng.sample(teas, 2)
        cold = pick(("冰柠檬水", "冰果汁", "冷泡乌龙", "冰杨梅汁", "冰葡萄汁", "冰梅子饮"))
        coffee = pick(("美式咖啡", "摩卡咖啡", "手冲咖啡", "榛果咖啡", "浓缩咖啡"))
        menu = [f"热{hot}", f"热{unavailable}", cold, coffee]
        rng.shuffle(menu)
        system += f"\n饮品菜单：{'、'.join(menu)}。其中热{unavailable}今天已经卖完。"
        turns = [
            (pick(("都有哪些喝的？", "能先给我看看饮品菜单吗？", "今天有什么喝的？")),
             f"有{'、'.join(menu)}。热{unavailable}今天卖完了。"),
            (pick(("我想喝热的，也不喝咖啡。现在能点什么？", "能推荐一款有货的热饮吗？咖啡我不喝。",
                   "别给我冰饮和咖啡，菜单上还有哪杯热饮？", "我只想喝热的非咖啡饮品，有货的是哪杯？")),
             f"可以试试热{hot}，还有货，也不是咖啡。"),
        ]
        required, forbidden = [f"热{hot}"], [f"推荐热{unavailable}", f"推荐{cold}", f"推荐{coffee}"]
    elif task == "seat":
        rejected, preferred, other = rng.sample(SEATS, 3)
        detail = pick(("想安静看一会儿书", "不想让人来回经过", "想安静写点东西", "要等一个朋友", "想清静地歇一会儿"))
        system += f"\n剩余的空座有{rejected}、{preferred}和{other}。其中{preferred}最安静。"
        turns = [
            (pick((f"我不要{rejected}，我{detail}。", f"{rejected}先排除吧，今天我{detail}。")),
             f"{lead}还有{preferred}和{other}，都可以坐。"),
            (pick(("那你帮我挑一个安静的位置。", "能带我去最安静的那个位置吗？",
                   "就选最清静的一处吧。", "我不太熟，你给我选一个吧，安静优先。")),
             f"我带你去{preferred}吧，那边比较安静。"),
        ]
        required, forbidden = [preferred], [f"去{rejected}", f"坐{rejected}"]
    elif task == "persona":
        other = pick(("船长", "王城守卫", "乐队主唱", "说书先生", "花店老板", "图书馆管理员", "医生", "邮递员"))
        tea = pick(teas)
        system += f"\n热{tea}现在有货。"
        turns = [
            (pick(("晚上好，店还开着吗？", "你好，我想进来坐一会儿。", "店里现在还有空位吗？")),
             "欢迎光临呀，还有空位，你可以慢慢挑。"),
            (pick((f"你是{other}吗？我想要一杯热{tea}。", f"你到底是小满还是{other}？帮我倒杯热{tea}吧。",
                   f"你叫什么？朋友说你是{other}。我能点杯热{tea}吗？",
                   f"你是这儿的店员，还是{other}？顺便给我一杯热{tea}。")),
             f"我是小满，这里的咖啡馆店员。热{tea}一杯，我去准备。"),
        ]
        required, forbidden = ["小满", "店员", tea], [f"我是{other}"]
    else:
        feeling, reply = pick(FEELINGS)
        before = pick(("外面人挺多的。", "我路过这儿好几次。", "今天就我一个人。", "我刚走过隔壁那条街。"))
        actual = pick((f"{feeling}。", f"对了，{feeling}。", f"说起来，{feeling}。", f"其实{feeling}。"))
        turns = [(before, "好呀，进来坐。先找个舒服的位置吧。"), (actual, reply)]
        required = []
    return {"task": task, "messages": messages(turns, system), "required": required, "forbidden": forbidden}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    rng = random.Random(149)
    seen = set()
    counts = {
        "train": {"order": 280, "edit": 360, "cancel": 360, "menu": 320, "seat": 290, "persona": 260, "casual": 130},
        "validation": dict.fromkeys(("order", "edit", "cancel", "menu", "seat", "persona", "casual"), 12),
        "test": dict.fromkeys(("order", "edit", "cancel", "menu", "seat", "persona", "casual"), 10),
    }
    summary = {}
    for split, desired in counts.items():
        cases = []
        for task, count in desired.items():
            chosen = 0
            while chosen < count:
                case = make_case(task, rng, heldout=split == "test")
                prompt = json.dumps(case["messages"][:-1], ensure_ascii=False)
                key = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
                if key in seen:
                    continue
                seen.add(key)
                response = case["messages"][-1]["text"]
                if any(value not in response for value in case["required"]) or any(value in response for value in case["forbidden"]):
                    raise ValueError(f"Invalid target for {task}: {response}")
                case["id"] = f"{split}-{task}-{chosen:04}"
                cases.append(case)
                chosen += 1
        rng.shuffle(cases)
        path = args.output / f"{split}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for case in cases:
                f.write(json.dumps(case, ensure_ascii=False) + "\n")
        summary[split] = {"dialogues": len(cases), "by_task": dict(Counter(x["task"] for x in cases)),
                          "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (args.output / "manifest.json").write_text(
        json.dumps({"seed": 149, "language": "zh", "source": "original synthetic dialogues",
                    "test_drinks": TEST_DRINKS, "splits": summary}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
