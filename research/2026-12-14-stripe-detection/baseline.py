"""今の CLI (縦の輝度プロファイル法) の枚数を, データセットの全画像で求めて TSV にする.

使い方: python baseline.py <データセットのディレクトリ> <出力 TSV>
スタックは CLI の既定 (YOLO) で見つける. 箱のラベルは使わない.
"""
import json, pathlib, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

root = pathlib.Path(sys.argv[1]); out = sys.argv[2]
rows = [json.loads(l) for l in open(root / "answers.jsonl")]

def run(a):
    img = root / a["file_name"]; name = img.stem
    cmd = ["./build/pokerchip", "--json", "--out", f"/tmp/claude-1000/bl_{name}.png"]
    p = subprocess.run(cmd + [str(img)], capture_output=True, text=True)
    js = [l for l in p.stdout.splitlines() if l.startswith("{")]
    stacks = json.loads(js[0])["stacks"] if js else []
    truth = sorted(len(s["colors"]) for s in a["stacks"])
    pred = sorted(s["count"] or 0 for s in stacks)
    boxes = ";".join(",".join(map(str, s["box"])) for s in stacks)
    return f"{name}\t{','.join(map(str, truth))}\t{','.join(map(str, pred))}\t{boxes}"

with ThreadPoolExecutor(4) as ex:
    lines = list(ex.map(run, rows))
open(out, "w").write("name\ttruth\tpred\tboxes\n" + "\n".join(lines) + "\n")
ok = sum(l.split("\t")[1] == l.split("\t")[2] for l in lines)
print(f"{ok}/{len(lines)} = {ok / len(lines):.1%}")
