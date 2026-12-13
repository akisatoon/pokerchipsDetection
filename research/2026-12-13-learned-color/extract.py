"""CLI (build/pokerchip) を横の画像すべてに流し, スタックの箱と合わせ目と正解を stacks.json にまとめる.

リポジトリのルートで流す:
    .venv/bin/python research/2026-12-13-learned-color/extract.py
"""

import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))

# (環境の名前, ディレクトリ, 正解の形式). 正解なしは None.
DATASETS = [
    ("v2_single", "testimages/v2/yoko/single_color", "jsonl"),
    ("v2_far", "testimages/v2/yoko/with_far_stacks", "jsonl"),
    ("v1_multi", "testimages/v1/yoko/stack/multicolor_jpg", "txt"),
    ("train_ai", "testimages/train", "txt"),
    ("v1_single_nolabel", "testimages/v1/yoko/stack/singlecolor", None),
]


def load_answers(directory, kind):
    """画像のパス -> 正解のスタックの色の列のリスト."""
    answers = {}
    if kind == "jsonl":
        with open(os.path.join(directory, "answers.jsonl")) as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                path = os.path.join(directory, d["file_name"])
                answers[path] = [s["colors"] for s in d["stacks"]]
    elif kind == "txt":
        with open(os.path.join(directory, "answers.txt")) as f:
            for line in f:
                line = line.split("#")[0].strip()
                if not line:
                    continue
                parts = line.split()
                path = os.path.join(directory, parts[0])
                colors = parts[2:]
                assert len(colors) == int(parts[1]), line
                answers.setdefault(path, []).append(colors)
    return answers


def list_images(directory):
    d = os.path.join(directory, "images") if os.path.isdir(os.path.join(directory, "images")) else directory
    return sorted(
        os.path.join(d, n) for n in os.listdir(d) if n.lower().endswith((".jpg", ".jpeg", ".png"))
    )


def run_cli(path):
    with tempfile.TemporaryDirectory() as tmp:
        try:
            out = subprocess.run(
                ["./build/pokerchip", "--json", "--out", os.path.join(tmp, "d.png"), path],
                capture_output=True, text=True, timeout=120,
            ).stdout
        except subprocess.TimeoutExpired:
            return None
    for line in out.splitlines():
        if line.startswith("{"):
            return json.loads(line)["stacks"]
    return []


def main():
    records = []
    jobs = []
    for env, directory, kind in DATASETS:
        answers = load_answers(directory, kind) if kind else {}
        for path in list_images(directory):
            if kind and path not in answers:
                continue  # 正解のない画像 (YOLO が見つけないものなど) は使わない
            jobs.append((env, path, answers.get(path)))
    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(lambda j: run_cli(j[1]), jobs))
    for (env, path, ans), stacks in zip(jobs, results):
        records.append({"env": env, "path": path, "answers": ans, "detected": stacks})
        print(env, os.path.basename(path), "detected" if stacks else "NONE",
              [s["count"] for s in stacks or []], [len(a) for a in ans or []], file=sys.stderr)
    with open(os.path.join(HERE, "stacks.json"), "w") as f:
        json.dump(records, f)


if __name__ == "__main__":
    main()
