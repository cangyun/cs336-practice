"""Evaluate complete cafe conversations under one frozen set of menus and requests."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

import torch

from dense_llm.cafe import (
    Item, Order, action_messages, amount_matches, bind_additions, check_reply, direct_system, normalized_command,
    official_facts, render_messages,
)
from scripts.chat_cafe import greedy_replies
from scripts.generate_dense import load_for_generation
from scripts.train_bpe import artifact_hash, records


class Session:
    def __init__(self, case):
        self.case = case
        items = [Item(**item) for item in case["menu"]]
        self.reference = Order(items)
        self.actual = Order(items)
        self.history = [{"role": "system", "text": direct_system(items)}]
        self.passed = defaultdict(list)


def evaluate(cases, decode, mode, out):
    sessions = [Session(case) for case in cases]
    scores = defaultdict(Counter)
    for index in range(max(len(session.case["turns"]) for session in sessions)):
        active = [session for session in sessions if index < len(session.case["turns"])]
        turns = [session.case["turns"][index] for session in active]
        users = [turn["user"] for turn in turns]
        references = [session.reference.apply(turn["action"]) for session, turn in zip(active, turns, strict=True)]
        commands = [None] * len(active)
        executed = commands
        actual_results = [None] * len(active)
        if mode == "direct":
            prompts = []
            for session, user in zip(active, users, strict=True):
                session.history.append({"role": "user", "text": user})
                prompts.append(session.history)
            answers = decode(prompts)
            for session, answer in zip(active, answers, strict=True):
                session.history.append({"role": "assistant", "text": answer or "…"})
        elif mode == "oracle":
            prompts = [render_messages(user, official_facts(result, session.reference))
                       for user, result, session in zip(users, references, active, strict=True)]
            answers = decode(prompts)
        elif mode in ("pipeline", "bound"):
            commands = decode([action_messages(session.actual, user)
                               for session, user in zip(active, users, strict=True)], max_new_tokens=36)
            executed = ([bind_additions(command, user, session.actual)
                         for command, user, session in zip(commands, users, active, strict=True)]
                        if mode == "bound" else commands)
            actual_results = [session.actual.apply(command) for session, command in zip(active, executed, strict=True)]
            facts = [official_facts(result, session.actual) or "请问你想先做什么？"
                     for result, session in zip(actual_results, active, strict=True)]
            answers = (facts if mode == "bound" else decode(
                [render_messages(user, rendered) for user, rendered in zip(users, facts, strict=True)]
            ))
        else:
            raise ValueError(f"Unknown evaluation mode: {mode}")

        for pos, (session, turn, result, answer) in enumerate(zip(active, turns, references, answers, strict=True)):
            expected = official_facts(result, session.reference)
            replies = {mode: answer}
            if mode == "pipeline":
                replies["state_only"] = facts[pos]
            for route, response in replies.items():
                passed, correct_lines, line_count = check_reply(response, result, session.reference)
                groups = [scores[route], scores[f"{route}/{session.case['scenario']}"]]
                session.passed[route].append(passed)
                correct_amount = amount_matches(response, session.reference.total()) if result.kind == "receipt" else None
                for group in groups:
                    group.update(turns=1, correct_turns=int(passed), lines=line_count, correct_lines=correct_lines)
                    group.update({f"{result.kind}_turns": 1, f"correct_{result.kind}_turns": int(passed)})
                    if correct_amount is not None:
                        group.update(correct_amounts=int(correct_amount))
                    if actual_results[pos] is not None:
                        correct_action = normalized_command(commands[pos]) == normalized_command(turn["action"])
                        state_matches = (actual_results[pos] == result
                                         and session.actual.snapshot() == session.reference.snapshot())
                        group.update(actions=1, correct_actions=int(correct_action), correct_states=int(state_matches))
                row = {
                    "route": route, "id": session.case["id"], "scenario": session.case["scenario"], "turn": index + 1,
                    "user": turn["user"], "response": response, "expected": expected, "passed": passed,
                    "correct_lines": correct_lines, "lines": line_count, "amount_correct": correct_amount,
                    "gold_action": turn["action"],
                }
                if commands[pos] is not None:
                    row.update(action=commands[pos], executed_action=executed[pos],
                               action_correct=correct_action, state_correct=state_matches)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        out.flush()
    for session in sessions:
        for route, passes in session.passed.items():
            for key in (route, f"{route}/{session.case['scenario']}"):
                scores[key].update(sessions=1, complete_sessions=int(all(passes)))
    return {key: dict(counts) for key, counts in scores.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("config", "tokenizer", "weights", "cases", "output"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    parser.add_argument("--modes", nargs="+", default=["direct"], choices=("direct", "oracle", "pipeline", "bound"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    cases = list(records(args.cases))
    if not cases:
        raise ValueError("No evaluation cases")
    model, tokenizer, special = load_for_generation(args.config, args.tokenizer, args.weights, device)

    def decode(prompts, *, max_new_tokens=90):
        return greedy_replies(model, tokenizer, special, prompts, device=device,
                              max_new_tokens=max_new_tokens, batch_size=args.batch_size)

    started = time.perf_counter()
    scores = {}
    with args.output.open("x", encoding="utf-8", newline="\n") as out:
        for mode in args.modes:
            scores.update(evaluate(cases, decode, mode, out))
    summary = {"cases_sha256": artifact_hash(args.cases), "weights_sha256": artifact_hash(args.weights),
               "seconds": time.perf_counter() - started, "scores": scores}
    with args.output.with_suffix(".summary.json").open("x", encoding="utf-8") as out:
        json.dump(summary, out, ensure_ascii=False, indent=2)
        out.write("\n")
    print({key: value for key, value in scores.items() if "/" not in key}, flush=True)


if __name__ == "__main__":
    main()
