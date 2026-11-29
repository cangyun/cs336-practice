"""Order state and prompts for the cafe prototype."""

from dataclasses import dataclass, replace
import re


TEMPS = {"H": "热", "I": "冰"}
MILKS = {"O": "燕麦奶", "W": "全脂奶", "S": "豆奶"}
SUGARS = {"Z": "无糖", "L": "少糖", "M": "半糖"}
ROLE = "你是月见咖啡馆的猫耳店员小满。自然、简短地接话。"


@dataclass(frozen=True)
class Item:
    code: str
    name: str
    price: int
    stock: int
    kind: str


@dataclass(frozen=True)
class Line:
    item: str
    count: int
    temp: str = "-"
    milk: str = "-"
    sugar: str = "-"


@dataclass(frozen=True)
class Result:
    kind: str
    detail: str = ""


class Order:
    def __init__(self, items):
        self.items = {item.code: item for item in items}
        self.lines = {}
        self.next_line = 1

    def available(self, item):
        return self.items[item].stock - sum(line.count for line in self.lines.values() if line.item == item)

    def total(self):
        return sum(self.items[line.item].price * line.count for line in self.lines.values())

    def snapshot(self):
        return {number: line for number, line in self.lines.items()}

    def apply(self, command):
        """Apply one response transactionally, including multi-item additions."""
        pending = Order(self.items.values())
        pending.lines, pending.next_line = self.lines.copy(), self.next_line
        try:
            result = pending._apply(command)
        except (KeyError, ValueError):
            return Result("ask", "line")
        if result.kind == "receipt":
            self.lines, self.next_line = pending.lines, pending.next_line
        return result

    def _apply(self, command):
        parts = command.strip().split("/")
        if not command.strip() or len(parts) > 3:
            raise ValueError("Invalid action")
        for part in parts:
            fields = part.split()
            if not fields:
                raise ValueError("Missing action")
            op, operands = fields[0], fields[1:]
            if op in ("list", "find", "ask", "chat"):
                if len(parts) != 1:
                    raise ValueError("A query cannot be combined with an edit")
                if op == "list" and not operands:
                    return Result("receipt")
                if op == "find" and not operands:
                    candidate = next((i.code for i in self.items.values()
                                      if i.kind == "tea" and self.available(i.code) > 0), "")
                    return Result("recommend", candidate)
                if op == "ask" and operands in (["line"], ["menu"]):
                    return Result("ask", operands[0])
                if op == "chat" and not operands:
                    return Result("chat")
                raise ValueError("Invalid query")
            if op == "add" and len(operands) == 5:
                code, count, temp, milk, sugar = operands
                item = self.items[code]
                line = Line(code, int(count), temp, milk, sugar)
                self._validate(line, item)
                if self.available(code) < line.count:
                    return Result("stock", code)
                self.lines[self.next_line] = line
                self.next_line += 1
            elif op == "drop" and len(operands) == 1:
                del self.lines[int(operands[0])]
            elif op == "qty" and len(operands) == 2:
                number, count = map(int, operands)
                line = self.lines[number]
                updated = replace(line, count=count)
                self._validate(updated, self.items[line.item])
                if self.available(line.item) + line.count < count:
                    return Result("stock", line.item)
                self.lines[number] = updated
            elif op in ("set", "part") and len(operands) == 4:
                number, temp, milk, sugar = operands
                number = int(number)
                line = self.lines[number]
                updated = replace(line, temp=line.temp if temp == "-" else temp,
                                  milk=line.milk if milk == "-" else milk,
                                  sugar=line.sugar if sugar == "-" else sugar)
                self._validate(updated, self.items[line.item])
                if op == "part":
                    if line.count < 2:
                        raise ValueError("There is no line to split")
                    self.lines[number] = replace(line, count=line.count - 1)
                    self.lines[self.next_line] = replace(updated, count=1)
                    self.next_line += 1
                else:
                    self.lines[number] = updated
            else:
                raise ValueError("Unknown or malformed action")
        return Result("receipt")

    @staticmethod
    def _validate(line, item):
        if not 1 <= line.count <= 9:
            raise ValueError("Invalid quantity")
        if item.kind == "coffee" and (line.temp in TEMPS and line.milk in MILKS and line.sugar in SUGARS):
            return
        if item.kind == "tea" and (line.temp, line.milk, line.sugar) == ("H", "-", "-"):
            return
        if item.kind == "food" and (line.temp, line.milk, line.sugar) == ("-", "-", "-"):
            return
        raise ValueError("Invalid options for the item")


def describe_line(line, item):
    name = f"「{item.name}」"
    if item.kind == "food":
        return f"{line.count}份{name}"
    temperature = TEMPS[line.temp]
    detail = f"（{MILKS[line.milk]}、{SUGARS[line.sugar]}）" if item.kind == "coffee" else ""
    return f"{line.count}杯{temperature}{name}{detail}"


def official_facts(result, order):
    if result.kind == "receipt":
        if not order.lines:
            return "订单已清空，合计0元。"
        lines = "；".join(describe_line(line, order.items[line.item]) for line in order.lines.values())
        return f"{lines}，合计{order.total()}元。"
    if result.kind == "stock":
        return f"「{order.items[result.detail].name}」库存不足。"
    if result.kind == "recommend":
        return f"有货的热非咖啡饮品是「{order.items[result.detail].name}」。" if result.detail else "目前没有有货的热非咖啡饮品。"
    if result.kind == "ask":
        return "请问你指的是哪一项订单？" if result.detail == "line" else "请问你想点菜单上的哪一项？"
    return ""


def menu_text(items):
    kinds = {"coffee": "咖啡，可冰可热", "tea": "热茶，不含咖啡", "food": "甜点"}
    return "\n".join(f"{i.code}={i.name} {i.price}元 {kinds[i.kind]} 库存{i.stock}" for i in items)


def direct_system(items):
    return f"{ROLE}按当前菜单和客人要求回答。每次订单变化都确认完整品名、数量、规格和总价。\n菜单：\n{menu_text(items)}"


def action_messages(order, user):
    system = (
        "从菜单和当前订单判断客人操作，只输出操作码。加两项用 / 分开。"
        "add 菜单号 数量 温度 奶 糖；set 行号 温度 奶 糖；part 行号 温度 奶 糖（只改其中一杯）；"
        "drop 行号；qty 行号 数量；list 查单；find 推荐有货热茶；ask line 指代不清；ask menu 菜单外；chat 闲聊。"
        "温度H热/I冰，奶O燕麦/W全脂/S豆奶，糖Z无/L少/M半。- 表示不适用或修改时保持原样。"
        f"\n菜单：\n{menu_text(order.items.values())}"
    )
    rows = "\n".join(
        f"{number}: {line.item} {line.count} {line.temp} {line.milk} {line.sugar}"
        for number, line in order.lines.items()
    )
    return [{"role": "system", "text": f"{system}\n当前订单：\n{rows or '空'}"},
            {"role": "user", "text": user}]


def render_messages(user, facts):
    return [
        {"role": "system", "text": f"{ROLE}把以下店内结果原样带入答复，不要改品名、规格、数量和价格。\n店内结果：{facts}"},
        {"role": "user", "text": user},
    ]


def normalized_command(command):
    return "/".join(" ".join(part.split()) for part in command.strip().split("/"))


def bind_additions(command, user, order):
    """Ground a decoded addition when the user names one catalog item of that kind."""
    fields = [part.split() for part in command.split("/")]
    additions = [part for part in fields if len(part) == 6 and part[0] == "add"]
    if not additions or not order.items:
        return command
    by_name = {item.name: item for item in order.items.values()}
    pattern = "|".join(re.escape(name) for name in sorted(by_name, key=len, reverse=True))
    mentions = {by_name[match[0]] for match in re.finditer(pattern, user)}
    kinds = ["food" if part[3] == "-" else ("tea" if part[4] == "-" else "coffee") for part in additions]
    for part, kind in zip(additions, kinds, strict=True):
        candidates = [i.code for i in mentions if i.kind == kind]
        if len(candidates) == kinds.count(kind) == 1:
            part[1] = candidates[0]
    return " / ".join(" ".join(part) for part in fields)


_AMOUNTS = re.compile(r"(?<!\d)(\d+)\s*元")
_COUNT = {"一": "1", "两": "2", "二": "2", "三": "3", "四": "4", "五": "5"}


def amount_matches(text, total):
    amounts = [int(value) for value in _AMOUNTS.findall(text)]
    return bool(amounts) and all(price == total for price in amounts)


def check_reply(text, result, order):
    """Strict scoring of the prototype's receipt format, with common wording variants."""
    text = re.sub(r"\s+", "", text)
    compact = text.replace("「", "").replace("」", "")
    compact = re.sub(r"[一两二三四五](?=[杯份])", lambda m: _COUNT[m[0]], compact)
    if result.kind == "receipt":
        matches = []
        for line in order.lines.values():
            item = order.items[line.item]
            unit = "份" if item.kind == "food" else "杯"
            temperature = TEMPS.get(line.temp, "")
            pattern = rf"(?<!\d){line.count}{unit}{temperature}{re.escape(item.name)}(?=$|[（(，。；、])"
            if item.kind == "coffee":
                pattern += rf".{{0,4}}{MILKS[line.milk]}.{{0,4}}{SUGARS[line.sugar]}"
            matches.append(bool(re.search(pattern, compact)))
        line_count = len(re.findall(r"(?<!\d)\d+[杯份]", compact))
        correct = all(matches) and amount_matches(compact, order.total()) and line_count == len(matches)
        return correct, sum(matches), len(matches)
    if result.kind == "stock":
        item = order.items[result.detail]
        return item.name in compact and any(word in compact for word in ("库存不足", "售罄", "卖完", "没货")), 0, 0
    if result.kind == "recommend":
        target = order.items[result.detail].name if result.detail else ""
        if not target:
            return "没有" in compact and "有货" in compact, 0, 0
        other = (item.name for item in order.items.values() if item.code != result.detail)
        remainder = compact.replace(target, "")
        return target in compact and not any(name in remainder for name in other), 0, 0
    if result.kind == "ask":
        is_question = "？" in text or "?" in text
        terms = ("哪", "指", "确认")
        return is_question and any(term in compact for term in terms), 0, 0
    raise ValueError(f"Cannot score {result.kind}")
