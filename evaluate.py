"""Recompute patch-level metrics from the archived offline experiment."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ("mobile", "resnet", "cascade")


def read_patches():
    html = (ROOT / "report.html").read_text(encoding="utf-8")
    images, _ = json.JSONDecoder().raw_decode(html.split("const P=", 1)[1])
    for image in images:
        for i, (label, m, r, _, _, area, *types) in enumerate(image["data"]):
            expected = 0 if area == 0 else (1 if area >= 16 else -1)
            if label != expected or not (0 <= m <= 1 and 0 <= r <= 1):
                raise ValueError((image["name"], i))
            review = 0.1 <= m < 0.5
            yield dict(image=image["name"], group=image["run"], row=i // 8,
                       col=i % 8, label=int(label), pixels=int(area),
                       mobile_score=m, resnet_score=r, review=int(review),
                       mobile=int(m >= .5), resnet=int(r >= .5),
                       cascade=int(m >= .5 or (review and r >= .5)))


def metrics(rows, model):
    counts = dict(tp=0, fn=0, fp=0, tn=0)
    for p in rows:
        if p["label"] == -1:
            continue
        key = ("t" if p[model] == p["label"] else "f") + ("p" if p[model] else "n")
        counts[key] += 1
    positives = counts["tp"] + counts["fn"]
    total = sum(counts.values())
    return dict(**counts, recall=counts["tp"] / positives if positives else None,
                accuracy=(counts["tp"] + counts["tn"]) / total if total else None)


def summarize(rows):
    valid = [p for p in rows if p["label"] >= 0]
    bins = {}
    for low, high in [(16, 63), (64, 255), (256, 6400)]:
        subset = [p for p in valid if low <= p["pixels"] <= high]
        bins[f"{low}-{high}"] = dict(total=len(subset),
                                     **{m: sum(p[m] for p in subset) for m in MODELS})
    return dict(evaluated=len(valid), excluded=len(rows) - len(valid),
                reviewed=sum(p["review"] for p in valid),
                shared_misses=sum(p["label"] == 1 and not (p["mobile"] or p["resnet"])
                                  for p in valid),
                models={m: metrics(valid, m) for m in MODELS}, hits_by_area=bins)


if __name__ == "__main__":
    patches = list(read_patches())
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    with (out / "patches.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(patches[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(patches)
    result = json.dumps(summarize(patches), indent=2)
    (out / "metrics.json").write_text(result + "\n", encoding="utf-8")
    print(result)
