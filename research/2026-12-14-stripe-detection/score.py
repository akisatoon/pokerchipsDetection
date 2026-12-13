"""結果の TSV を角度ごとに集計する. 使い方: python score.py <TSV>..."""
import csv, sys, collections
ang = {r["name"]: r["angle"] for r in csv.DictReader((l for l in open("angles.tsv") if not l.startswith("#")), delimiter="\t")}
for f in sys.argv[1:]:
    ok, tot = collections.Counter(), collections.Counter()
    for r in csv.DictReader(open(f), delimiter="\t"):
        a = ang.get(r["name"], "-"); tot[a] += 1; ok[a] += r["truth"] == r["pred"]
    print(f"{f.split('/')[-1]:40s} " + "  ".join(f"{a}:{ok[a]}/{tot[a]}" for a in ("side", "slight", "top")) + f"  計:{sum(ok.values())}/{sum(tot.values())}")
