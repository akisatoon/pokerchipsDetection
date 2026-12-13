"""研究で共通に使う読み込みの部品. データセットの正解と, CLI (YOLO) が見つけたスタックの箱を読む."""
import csv, json, pathlib

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
DATASETS = {
    "free": "testimages/v2/single_color_free_angle",
    "yoko": "testimages/v2/yoko/single_color",
    "far": "testimages/v2/yoko/with_far_stacks",
}


def load(key):
    """データセットの各画像について (名前, 画像のパス, 正解の枚数のリスト, YOLO の箱のリスト) を返す."""
    root = REPO / DATASETS[key]
    tsv = HERE / "results" / f"baseline_{DATASETS[key].split('v2/')[1].replace('/', '_')}.tsv"
    boxes = {r["name"]: r["boxes"] for r in csv.DictReader(open(tsv), delimiter="\t")}
    out = []
    for line in open(root / "answers.jsonl"):
        a = json.loads(line)
        path = root / a["file_name"]
        b = [tuple(map(int, s.split(","))) for s in boxes[path.stem].split(";") if s]
        out.append((path.stem, path, sorted(len(s["colors"]) for s in a["stacks"]), b))
    return out
