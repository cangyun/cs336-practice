"""Compare three 149M base checkpoints on public and held-out continuations."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from io import BytesIO, StringIO
import json
import math
from pathlib import Path
import random
import re
import tarfile
import xml.etree.ElementTree as ET

import pyarrow.parquet as pq
import requests
import torch

from scripts.generate_dense import load_for_generation
from scripts.prepare_149m_replay import verified_documents
from scripts.train_bpe import artifact_hash, load_tokenizer


CONFIG = Path("configs/dense_149m.toml")
HF = "https://hf-mirror.com/datasets"
ZHO_REVISION = "e8402762a563c13def19080a31e2cbb8d89e4ef3"
SOURCES = {
    "ZhoBLiMP": f"https://raw.githubusercontent.com/sjtu-compling/ZhoBLiMP/{ZHO_REVISION}/data/ZhoBLiMP.tar.gz",
    "XCOMPS-ZH": f"{HF}/chinese-babylm-org/xcomps-zh/resolve/main/data/train-00000-of-00001.parquet",
    "XCOPA-zh": "https://raw.githubusercontent.com/cambridgeltl/xcopa/master/data/zh/test.zh.jsonl",
    "COPA-en": "https://asgordon.github.io/downloads/COPA-resources.tgz",
    **{f"XStoryCloze-{lang}": f"{HF}/juletxara/xstory_cloze/resolve/main/"
       f"spring2016.val.{lang}.tsv.split_20_80_eval.tsv" for lang in ("zh", "en")},
}
CHECKPOINTS = {
    "1b": "pretrain-149m-replay-1b/weights-672320000.pt",
    "web-1.12b": "pretrain-149m-probe-1120m/pretrain/weights-120000000.pt",
    "2b": "pretrain-149m-replay-2b/pretrain/weights-880000000.pt",
}
SENTENCES = re.compile(r'[^。！？.!?]+[。！？.!?]+(?:[”’\"])?')


def download(item):
    name, url = item
    error = None
    for _ in range(2):
        try:
            response = requests.get(url, timeout=(12, 30))
            response.raise_for_status()
            print(f"Downloaded {name} ({len(response.content):,} bytes)", flush=True)
            return name, response.content
        except requests.RequestException as exc:
            error = exc
    raise RuntimeError(f"Could not retrieve {name}: {url}") from error


def case(id_, context, first, second, label):
    return {"id": id_, "context": context, "choices": [first, second], "label": label}


def copa_case(row, language):
    premise = row["premise"].rstrip().rstrip("。！？.!?")
    cause = row["question"] == "cause"
    choices = [row["choice1"].strip(), row["choice2"].strip()]
    if language == "en":
        choices = [value[0].lower() + value[1:] for value in choices]
        link = " because" if cause else " so"
        choices = [" " + value for value in choices]
    else:
        link = "，因为" if cause else "，所以"
    return case(str(row["idx"]), premise + link, *choices, row["label"])


def public_cases(data):
    out = {}
    rng = random.Random(20261129)
    zho = []
    with tarfile.open(fileobj=BytesIO(data["ZhoBLiMP"])) as archive:
        for member in sorted(archive.getmembers(), key=lambda m: m.name):
            if member.isfile() and member.name.endswith(".jsonl") and not Path(member.name).name.startswith("._"):
                rows = [json.loads(line) for line in archive.extractfile(member) if line.strip()]
                for row in rng.sample(rows, 3):
                    zho.append(case(f"{row['UID']}/{row['pairID']}", "", row["sentence_good"], row["sentence_bad"], 0))
    if len(zho) != 354:
        raise ValueError(f"Expected three ZhoBLiMP items for each of 118 paradigms, got {len(zho)}")
    out["ZhoBLiMP"] = zho

    rows = pq.read_table(BytesIO(data["XCOMPS-ZH"])).to_pylist()
    out["XCOMPS-ZH"] = [case(str(i), "", rows[i]["acceptable_sent"], rows[i]["unacceptable_sent"], 0)
                        for i in sorted(rng.sample(range(len(rows)), 400))]
    out["XCOPA-zh"] = [copa_case(json.loads(line), "zh") for line in data["XCOPA-zh"].splitlines() if line.strip()]
    with tarfile.open(fileobj=BytesIO(data["COPA-en"])) as archive:
        xml = next(f for f in archive.getmembers() if f.isfile() and f.name.endswith("/copa-test.xml"))
        out["COPA-en"] = [copa_case({"premise": row.findtext("p"), "choice1": row.findtext("a1"),
                                    "choice2": row.findtext("a2"), "question": row.attrib["asks-for"],
                                    "label": int(row.attrib["most-plausible-alternative"]) - 1,
                                    "idx": row.attrib["id"]}, "en")
                          for row in ET.parse(archive.extractfile(xml)).getroot().findall("item")]
    stories = {lang: {r["story_id"]: r for r in csv.DictReader(StringIO(data[f"XStoryCloze-{lang}"].decode("utf-8-sig")),
                                                               delimiter="\t", quoting=csv.QUOTE_NONE)}
               for lang in ("zh", "en")}
    keys = sorted(rng.sample(sorted(stories["zh"].keys() & stories["en"].keys()), 300))
    for lang, items in stories.items():
        out[f"XStoryCloze-{lang}"] = [case(key, " ".join(r[f"input_sentence_{i}"] for i in range(1, 5)),
                                             " " + r["sentence_quiz1"], " " + r["sentence_quiz2"],
                                             int(r["answer_right_ending"]) - 1)
                                      for key in keys for r in [items[key]]]
    if len(out["XCOPA-zh"]) != 500 or len(out["COPA-en"]) != 500:
        raise ValueError("Expected the complete 500-item public COPA test split in each language")
    return out


def heldout_cases(root, tokenizer):
    source = root / "corpus-story-dialogue-149m-zh75"
    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    out = {}
    for lang, genre in (("zh", "tiny_zh"), ("en", "simple_en")):
        record = manifest["streams"]["validation"][lang]
        if artifact_hash(source / record["file"]) != record["sha256"]:
            raise ValueError(f"Held-out {lang} validation checksum changed")
        packed = verified_documents(source, manifest, "validation", lang)
        segment = manifest["source_segments"]["validation"][genre]
        rows = packed.rows_in(segment["offset_tokens"], segment["tokens"])
        candidates = []
        for index, story in zip(rows, packed.texts(tokenizer, rows)):
            matches = list(SENTENCES.finditer(story.strip()))
            if len(matches) < 5 or matches[0].start() != 0:
                continue
            prefix = story.strip()[:matches[3].end()]
            next_sentence = matches[4].group()
            size = len(tokenizer.encode(next_sentence, add_special_tokens=False).ids)
            if 5 <= size <= 32:
                candidates.append((size, index, prefix, next_sentence))
        rng = random.Random(2729)
        rng.shuffle(candidates)
        candidates = sorted(candidates[:256], key=lambda item: item[0])
        if len(candidates) != 256:
            raise ValueError(f"Insufficient valid held-out stories for {lang}: {len(candidates)}")
        test = []
        for (_, i, a, choice_a), (_, j, b, choice_b) in zip(candidates[::2], candidates[1::2]):
            test.extend([case(f"{i}/{j}", a, choice_a, choice_b, 0),
                         case(f"{j}/{i}", b, choice_a, choice_b, 1)])
        out[f"Heldout-story-{lang}"] = test
    return out, {"manifest": str(manifest_path), "sha256": artifact_hash(manifest_path)}


def encode_requests(cases, tokenizer, bos):
    requests = {}
    for item in cases:
        prefix = item["context"]
        for choice in item["choices"]:
            key = (prefix, choice)
            if key in requests:
                continue
            enc = tokenizer.encode(prefix + choice, add_special_tokens=False)
            boundary = next(i for i, (_, end) in enumerate(enc.offsets) if end > len(prefix))
            requests[key] = ([bos, *enc.ids], boundary)
    return sorted(requests.items(), key=lambda row: len(row[1][0]))


@torch.inference_mode()
def log_likelihoods(model, cases, tokenizer, specials, batch_size):
    encoded = encode_requests(cases, tokenizer, specials["bos"])
    scores = {}
    for first in range(0, len(encoded), batch_size):
        batch = encoded[first:first + batch_size]
        batch_ids, rows, cols, widths = [], [], [], []
        for row, (_, (ids, boundary)) in enumerate(batch):
            width = len(ids) - 1 - boundary
            batch_ids.append(torch.tensor(ids))
            rows.extend([row] * width)
            cols.extend(range(boundary, len(ids) - 1))
            widths.append(width)
        tokens = torch.nn.utils.rnn.pad_sequence(batch_ids, batch_first=True, padding_value=specials["pad"])
        row, col = torch.tensor(rows), torch.tensor(cols)
        logits = model(tokens, logit_positions=(row, col)).float()
        values = logits.gather(1, tokens[row, col + 1, None]).squeeze(1) - logits.logsumexp(dim=1)
        for (key, _), vals in zip(batch, values.split(widths)):
            scores[key] = (float(vals.sum()), float(vals.mean()))
    return scores


def evaluate_task(model, cases, tokenizer, special, batch_size):
    scores = log_likelihoods(model, cases, tokenizer, special, batch_size)
    results = []
    for item in cases:
        first, second = (scores[(item["context"], choice)] for choice in item["choices"])
        direction = 1 if item["label"] == 0 else -1
        results.append({"id": item["id"], "label": item["label"],
                        "sum_margin": direction * (first[0] - second[0]),
                        "mean_margin": direction * (first[1] - second[1])})
    return results


def summarize(results):
    n = len(results)
    correct = sum(row["sum_margin"] > 0 for row in results)
    norm = sum(row["mean_margin"] > 0 for row in results)
    return {"n": n, "correct": correct, "accuracy": 100 * correct / n,
            "token_normalized_correct": norm, "token_normalized_accuracy": 100 * norm / n}


def compare(previous, final):
    changes = [(a["sum_margin"] > 0, b["sum_margin"] > 0) for a, b in zip(previous, final, strict=True)]
    gain = changes.count((False, True))
    loss = changes.count((True, False))
    n = gain + loss
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(gain, loss) + 1)) / 2**n)
    return {"gains": gain, "losses": loss, "delta_points": 100 * (gain - loss) / len(changes),
            "paired_exact_p_uncorrected": p}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=24)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    root = args.root.resolve()
    tokenizer_path = root / "tokenizer-149m-zh75/tokenizer.json"
    torch.set_num_threads(args.threads)
    with ThreadPoolExecutor() as pool:
        data = dict(pool.map(download, SOURCES.items()))
    tasks = public_cases(data)
    holdout, provenance = heldout_cases(root, load_tokenizer(tokenizer_path))
    tasks.update(holdout)
    print(json.dumps({"ready": {task: len(cases) for task, cases in tasks.items()}}), flush=True)
    report = {"dataset_sources": {tag: {"url": url, "sha256": hashlib.sha256(data[tag]).hexdigest()}
                                  for tag, url in SOURCES.items()},
              "holdout_source": provenance, "tokenizer_sha256": artifact_hash(tokenizer_path),
              "method": "Zero-shot FP32 CPU. Candidate continuation summed log likelihood. "
                        "Whole sentence for minimal pairs. Average log likelihood per token also reported.",
              "arms": {}, "comparison": {}}
    for checkpoint, relative in CHECKPOINTS.items():
        path = root / "runs" / relative
        model, tokenizer, special = load_for_generation(CONFIG, tokenizer_path, path, torch.device("cpu"))
        arm = {"sha256": artifact_hash(path), "summary": {}, "items": {}}
        for task, cases in tasks.items():
            results = evaluate_task(model, cases, tokenizer, special, args.batch_size)
            arm["summary"][task] = summarize(results)
            arm["items"][task] = results
            print(json.dumps({"checkpoint": checkpoint, "task": task, **arm["summary"][task]}), flush=True)
        report["arms"][checkpoint] = arm
        del model
    for checkpoint in ("1b", "web-1.12b"):
        before, after = (report["arms"][key]["items"] for key in (checkpoint, "2b"))
        report["comparison"][f"2b-vs-{checkpoint}"] = {task: compare(before[task], after[task]) for task in tasks}
    temporary = args.output.with_suffix(".json.part")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
