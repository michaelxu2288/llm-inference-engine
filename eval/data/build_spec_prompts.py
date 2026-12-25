#!/usr/bin/env python3
"""Rebuild the frozen prompts from local inputs; benchmark runs do not use this."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil

REVISION = "b494d0c6b4e7935f1764f8439e75da3e66beccc7"
SOURCE_SHA256 = "119565adbab82227089cefdb44c8d7e2cf04dc0a0ec233634c82e7d4e2a944f7"
BASE = f"https://raw.githubusercontent.com/lm-sys/FastChat/{REVISION}"
HERE = Path(__file__).resolve().parent


def sha(data):
    return hashlib.sha256(data).hexdigest()


def long_prompt(case, target_tokens, tokenizer):
    sites = ["Willow Pier", "Cedar Ridge", "Maple Crossing", "Birch Harbor"]
    site = sites[case]
    facts = [
        ("the north bridge is closed", "use the east ferry", "Mara", "Thursday"),
        ("the main pump has failed", "use the reserve well", "Ivo", "Monday"),
        ("the cold room is too warm", "move supplies to the stone cellar", "Lena", "Friday"),
        ("the radio mast is damaged", "send messages through the hill relay", "Oren", "Tuesday"),
    ]
    issue, action, owner, deadline = facts[case]
    header = (
        "The following notes describe fictional field stations. Use only these notes. "
        "Entries for other stations are background information.\n\n"
        f"Priority note for {site}: {issue}. The approved response is to {action}. "
        f"{owner} owns the response, which must be complete by {deadline}. "
        "The team must keep the station open during the repair and record a check "
        "at the start and end of every shift. This priority note overrides routine plans.\n\n"
    )
    question = (
        f"\nWrite a handover memo for {site}. Identify the fault, approved response, "
        "responsible person, and deadline. Then give a six-step action plan consistent "
        "with the notes, explaining how to maintain service and verify recovery. "
        "Distinguish recorded facts from your suggested procedures. Do not import "
        "facts from other stations."
    )
    materials = ["filters", "batteries", "lamps", "rope", "valves", "blankets"]
    inspections = ["shelving", "door seals", "drainage", "backup lights", "water gauges"]
    entries = []

    def count(text):
        return len(tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=True,
            add_generation_prompt=True, enable_thinking=False))

    index = 0
    while True:
        material = materials[(index + case) % len(materials)]
        inspection = inspections[(index * 3 + case) % len(inspections)]
        entry = (
            f"Routine station {index + 1:03d}, sector {(index + case) % 7 + 1}: "
            f"The store has {12 + index % 19} spare {material}. The morning team checked "
            f"the {inspection} and recorded normal operation. A delivery is expected "
            "after the next shift change. Staff should log the quantity received, "
            "inspect the packaging, and place damaged items on a separate shelf. "
            "The previous delivery arrived on schedule. No change to this station's "
            "routine plan was approved. These observations concern this numbered "
            "station only.\n\n"
        )
        candidate = header + "".join(entries) + entry + question
        if count(candidate) > target_tokens:
            break
        entries.append(entry)
        index += 1
    prompt = header + "".join(entries) + question
    return prompt, count(prompt), [issue, action, owner, deadline]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mtbench-source", type=Path, required=True)
    parser.add_argument("--upstream-license", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True,
                        help="local Qwen3 snapshot; used to size long prompts")
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()
    raw = args.mtbench_source.read_bytes()
    if sha(raw) != SOURCE_SHA256:
        raise ValueError("MT-Bench source does not match the pinned revision")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer), local_files_only=True)
    rows = []
    categories = set()
    source = sorted((json.loads(line) for line in raw.splitlines()), key=lambda row: row["question_id"])
    for item in source:
        category = item["category"]
        rows.append({
            "id": f"mtbench-{item['question_id']}", "suite": "mtbench", "category": category,
            "smoke": category not in categories, "prompt": item["turns"][0],
            "source": {"dataset": "MT-Bench", "revision": REVISION,
                       "question_id": item["question_id"], "turn": 1},
        })
        categories.add(category)
    assert len(rows) == 80 and len(categories) == 8
    long_lengths = {}
    for budget in (2048, 4096):
        for case in range(4):
            prompt, length, facts = long_prompt(case, budget, tokenizer)
            identity = f"long-{budget}-{case + 1}"
            rows.append({"id": identity, "suite": "long", "category": f"context-{budget}",
                         "smoke": False, "prompt": prompt, "expected_facts": facts,
                         "source": {"dataset": "iLLM synthetic field notes", "version": 1}})
            long_lengths[identity] = length
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows).encode()
    (out / "spec_decode.jsonl").write_bytes(data)
    shutil.copyfile(args.upstream_license, out / "MT_BENCH_LICENSE.txt")
    manifest = {
        "schema": "illm-spec-prompts-v1", "rows": len(rows),
        "categories": dict(Counter(f"{row['suite']}/{row['category']}" for row in rows)),
        "smoke_ids": [row["id"] for row in rows if row["smoke"]],
        "dataset_sha256": sha(data), "builder_sha256": sha(Path(__file__).read_bytes()),
        "upstream": {"revision": REVISION, "sha256": SOURCE_SHA256,
                     "url": f"{BASE}/fastchat/llm_judge/data/mt_bench/question.jsonl",
                     "license_url": f"{BASE}/LICENSE",
                     "license_sha256": sha(args.upstream_license.read_bytes())},
        "long_prompt_tokenizer": str(args.tokenizer),
        "long_prompt_tokens_with_chat_template": long_lengths,
    }
    (out / "spec_decode.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
