"""Run the small cafe model with a local menu and persistent order state."""

import argparse
import json
from pathlib import Path

import torch

from dense_llm.cafe import Item, Order, ROLE, action_messages, bind_additions, menu_text, official_facts
from scripts.chat_cafe import greedy_replies
from scripts.generate_dense import load_for_generation


DEMO_MENU = (
    Item("A", "桂花拿铁", 22, 6, "coffee"),
    Item("B", "青梅拿铁", 24, 6, "coffee"),
    Item("C", "榛子司康", 13, 6, "food"),
    Item("D", "桂圆茶", 18, 5, "tea"),
    Item("E", "洛神茶", 19, 0, "tea"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/dense_149m.toml"))
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--menu", type=Path, help="JSON array with code, name, price, stock and kind")
    parser.add_argument("--input-file", type=Path, help="Use UTF-8 lines instead of interactive input")
    parser.add_argument("--trace", action="store_true", help="Print the predicted operation after each request")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    items = DEMO_MENU if args.menu is None else tuple(
        Item(**item) for item in json.loads(args.menu.read_text(encoding="utf-8-sig"))
    )
    if not items or len({i.code for i in items}) != len(items) or len({i.name for i in items}) != len(items):
        parser.error("Menu items must have distinct codes and names")
    if any(not i.code.isascii() or not i.code.isalnum() or not i.name.strip()
           or type(i.price) is not int or i.price <= 0 or type(i.stock) is not int or i.stock < 0
           or i.kind not in ("coffee", "tea", "food") for i in items):
        parser.error("Invalid menu item")
    order = Order(items)
    device = torch.device(args.device)
    model, tokenizer, special = load_for_generation(args.config, args.tokenizer, args.weights, device)
    small_talk = [{"role": "system", "text": ROLE}]

    def respond(messages, budget):
        return greedy_replies(model, tokenizer, special, [messages], device=device, max_new_tokens=budget)[0]

    def answer(user):
        if user == "菜单":
            return menu_text(items)
        if user.startswith("闲聊："):
            small_talk.append({"role": "user", "text": user.removeprefix("闲聊：").strip() or "你好。"})
            text = respond(small_talk, 80) or "我在听呢。"
            small_talk.append({"role": "assistant", "text": text})
            del small_talk[1:-8]
            return text
        operation = respond(action_messages(order, user), 36)
        grounded = bind_additions(operation, user, order)
        if args.trace:
            print(f"操作 {operation}" if grounded == operation else f"操作 {operation} → {grounded}")
        result = order.apply(grounded)
        facts = official_facts(result, order)
        return ("帮你核一下。 " if result.kind == "receipt" else "") + (
            facts or "我在听呢。需要点单时告诉我想改哪一项。"
        )

    print("小满 欢迎来月见。输入「菜单」看选项，「闲聊：」开头聊别的。")
    if args.input_file:
        users = args.input_file.read_text(encoding="utf-8-sig").splitlines()
    else:
        users = iter(lambda: input("客人 "), "退出")
    try:
        for user in users:
            if user.strip():
                if args.input_file:
                    print(f"客人 {user}")
                print(f"小满 {answer(user.strip())}")
    except (EOFError, KeyboardInterrupt):
        print()


if __name__ == "__main__":
    main()
