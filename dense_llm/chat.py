"""Serialize chat turns and identify the assistant's supervised targets."""


IGNORE_INDEX = -100


def encode_messages(messages, tokenizer, special_ids, *, assistant_continuation=False):
    ids = [special_ids["bos"]]
    labels = [IGNORE_INDEX]
    has_user = False
    previous = None
    for index, message in enumerate(messages):
        role, text = message["role"], message["text"]
        if role == "system":
            valid_role = index == 0
        elif role == "user":
            valid_role = previous in (None, "system", "assistant")
            has_user = True
        else:
            valid_role = role == "assistant" and previous == "user"
        if not valid_role or not isinstance(text, str) or not text.strip():
            raise ValueError(f"Invalid chat message at position {index}")
        previous = role
        content = tokenizer.encode(text, add_special_tokens=False).ids
        if set(content).intersection(special_ids.values()):
            raise ValueError("Chat message content contains reserved tokens")
        turn = [*content, special_ids["eot"]]
        ids.extend([special_ids[role], *turn])
        labels.append(IGNORE_INDEX)
        labels.extend(turn if role == "assistant" else [IGNORE_INDEX] * len(turn))
    expected_last = "user" if assistant_continuation else "assistant"
    if not has_user or previous != expected_last:
        raise ValueError(f"Chat must end on a {expected_last} turn")
    if assistant_continuation:
        ids.append(special_ids["assistant"])
        labels.append(IGNORE_INDEX)
    return ids, labels
