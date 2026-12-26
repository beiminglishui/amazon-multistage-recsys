"""Regenerate figures and tables from persisted measurements only."""

from __future__ import annotations

import csv
import gzip
import json

import numpy as np
import pyarrow.parquet as pq

from .common import BANDS, ROUTES, dump


def render(out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def get(k):
        return json.loads((out / (k + ".json")).read_text(encoding="utf8"))

    data = get("evaluation")
    choice = get("selection")
    bench = get("benchmark")
    meta = get("manifest")
    audit = get("audit")
    label = (
        "Synthetic verification · hash encoder"
        if meta["synthetic"]
        else "Local data · " + meta["config"]["encoder"]
    )
    lines = ["# " + label, "", "全库评估。采样结果仅见 sampled_only.json。", ""]

    def table(name, rows):
        rows = list(rows)
        if not rows:
            return
        keys = list(dict.fromkeys(key for row in rows for key in row))
        with (out / (name + ".csv")).open("w", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        lines.extend(["## " + name, "", " | ".join(keys), " | ".join(["---"] * len(keys))])
        for row in rows:
            lines.append(
                " | ".join(
                    f"{x:.5g}" if isinstance(x, float) else str(x)
                    for x in (row.get(k) for k in keys)
                )
            )
        lines.append("")

    def figure(name):
        plt.title(label + " / " + name, fontsize=10)
        plt.tight_layout()
        for ext in (".png", ".svg"):
            plt.savefig(out / (name + ext), dpi=140)
        plt.close()
        lines.extend(["![" + name + "](" + name + ".png)", ""])

    def heat(name, matrix, axes):
        plt.figure(figsize=(6, 5))
        plt.imshow(matrix, cmap="Blues")
        plt.xticks(range(len(axes)), axes, rotation=25)
        plt.yticks(range(len(axes)), axes)
        for i, row in enumerate(matrix):
            for j, x in enumerate(row):
                plt.text(
                    j,
                    i,
                    f"{x:.3g}",
                    ha="center",
                    color="white" if x > np.max(matrix) * 0.6 else "black",
                )
        plt.colorbar()
        figure(name)

    table("audit", [dict(**audit["stats"], density=audit["density"])])
    freq = pq.ParquetFile(out / "catalog.parquet").read()["train_count"].to_numpy()[1:]
    x, y = np.unique(freq, return_counts=True)
    plt.loglog(x + 1, y, ".")
    plt.xlabel("train interactions + 1")
    plt.ylabel("products")
    figure("frequency")
    table("slices", [dict(band=k, **v) for k, v in audit["slices"].items()])
    for j, key in enumerate(["items", "targets"]):
        plt.bar(
            np.arange(4) + j * 0.4,
            [audit["slices"][k]["shares"][j] for k in BANDS],
            width=0.4,
            label=key,
        )
    plt.xticks(np.arange(4) + 0.2, BANDS)
    plt.legend()
    figure("distribution")
    m = data["metrics"]
    table("full_catalog", [dict(method=k, **v["all"]) for k, v in m.items()])
    table(
        "retrieval",
        [
            dict(
                method=k,
                recall=m[k]["all"]["Recall@300"],
                low=m[k]["slices"]["Low"]["metrics"]["Recall@300"],
                unseen=m[k]["slices"]["Unseen"]["metrics"]["Recall@300"],
                **data["summary"][k],
                unique=data["complementarity"][k]["unique"],
            )
            for k in ROUTES
        ],
    )
    for name in ("candidate_jaccard", "hit_jaccard"):
        heat(name, data[name], ROUTES)
    plt.bar(ROUTES, [data["complementarity"][k]["low_unique"] for k in ROUTES])
    figure("low_frequency_unique")
    table("text_exclusive", [dict(slice=k, **v) for k, v in data["text"].items()])
    table(
        "removal",
        [
            dict(
                method=k,
                **v["all"],
                coverage_change=v["coverage"],
                estimated_ms=v.get("estimated_delta_ms"),
            )
            for k, v in data["ablation"].items()
        ],
    )
    stages = ["fused", "rough", "fine", "rank4", "final"]
    plt.barh(stages, [m[k]["all"][f"Recall@{j}"] for k, j in zip(stages, [300, 100, 50, 20, 20])])
    plt.gca().invert_yaxis()
    figure("funnel")
    table(
        "ranking",
        [
            dict(method=k, **{j: x for j, x in m[k]["all"].items() if j.endswith("@20")})
            for k in [
                "rank0",
                "rank1",
                "rank2",
                "rank3",
                "rank4",
                "final",
                "direct",
                "coarse50",
                "rrf100",
                "rrf50",
            ]
        ],
    )
    table("retention", [dict(stage=k, **v["all"]) for k, v in data["funnel"].items()])
    table(
        "contrast_ci",
        [
            dict(contrast=k, delta=v, low=lo, high=hi)
            for k, v, lo, hi in zip(
                data["bootstrap"]["columns"],
                data["bootstrap"]["All"]["estimate"],
                *data["bootstrap"]["All"]["ci95"],
            )
        ],
    )
    table(
        "build",
        [
            dict(snapshot=p.parent.name, stage=key, ms=t)
            for p in sorted(out.glob("*/build.json"))
            for key, t in json.loads(p.read_text(encoding="utf8")).items()
            if key.endswith(("_load", "_train", "_build")) or key in ("encode", "category")
        ],
    )
    lines.extend(
        [
            f"验证集选择的单路为 {choice['best']}，重排 λ 为 {choice['lam']}。粗排删除了 {data['direct_deleted']} 个直接精排可进前 20 的目标。候选压缩率为 {data['compression']:.2%}。",
            "",
        ]
    )
    table("diversity", [dict(method=k, **v) for k, v in data["diversity"].items()])
    heat("transitions", data["transition"]["matrix"], ["1-3", "4-10", "11-20", "21-50", "miss"])
    points = choice["curve"]
    for p in points:
        p["coverage"] = p["categories"] + p["brands"]
    front = sorted(
        {
            (p["coverage"], p["ndcg"])
            for p in points
            if not any(
                q["coverage"] >= p["coverage"]
                and q["ndcg"] >= p["ndcg"]
                and (q["coverage"] > p["coverage"] or q["ndcg"] > p["ndcg"])
                for q in points
            )
        }
    )
    table("validation_curve", points)
    plt.plot(*zip(*front), color="#15746b", label="Pareto frontier")
    plt.legend()
    plt.plot([p["categories"] + p["brands"] for p in points], [p["ndcg"] for p in points], "o")
    annotations = {}
    for p in points:
        annotations.setdefault((p["coverage"], p["ndcg"]), []).append(str(p["lam"]))
    midpoint = sum(plt.xlim()) / 2
    for point, labels in annotations.items():
        right = point[0] > midpoint
        plt.annotate(
            "λ = " + ", ".join(labels),
            point,
            xytext=(-6 if right else 6, 5),
            textcoords="offset points",
            ha="right" if right else "left",
            fontsize=8,
        )
    plt.margins(y=0.12)
    plt.xlabel("categories + brands")
    plt.ylabel("NDCG@20")
    figure("validation_tradeoff")
    modes = bench["modes"]
    table(
        "latency",
        [
            dict(
                mode=k,
                qps=v["qps"],
                peak_rss=v["peak_rss_bytes"],
                peak_cuda=v["cuda_peak_bytes"],
                **{s + "_p95": z[1] for s, z in v["percentiles_ms"].items()},
            )
            for k, v in modes.items()
        ],
    )
    for stage in ("fine", "total"):
        plt.plot(
            [50, 100, 300],
            [modes[k]["percentiles_ms"][stage][1] for k in ("coarse50", "coarse100", "direct")],
            "o-",
            label=stage,
        )
    plt.ylabel("P95 ms")
    plt.xlabel("candidate cap")
    plt.legend()
    figure("latency")
    drift = []

    def describe(name, x):
        if len(x):
            drift.append(
                dict(
                    split=name,
                    n=len(x),
                    mean=float(np.mean(x)),
                    std=float(np.std(x)),
                    p05=float(np.percentile(x, 5)),
                    p95=float(np.percentile(x, 95)),
                )
            )

    for file in sorted(out.glob("W*/fine.npz")):
        with np.load(file) as z:
            describe(file.parent.name, z["x"][:, -1])
    for name in ("validation", "requests"):
        # Bounded deterministic reservoir of requests.
        reservoir = []
        rng = np.random.default_rng(1)
        with gzip.open(out / (name + ".jsonl.gz"), "rt", encoding="utf8") as f:
            for j, line in enumerate(f):
                if j >= 10000:
                    idx = rng.integers(j + 1)
                    if idx >= 10000:
                        continue
                else:
                    idx = j
                scores = json.loads(line)["din"]
                if idx == len(reservoir):
                    reservoir.append(scores)
                else:
                    reservoir[idx] = scores
        describe(name, [v for row in reservoir for v in row])
    table("din_drift", drift)
    dump(out / "drift.json", drift)
    lines.extend(
        [
            "## 结果索引",
            "",
            "逐请求记录见 requests.jsonl.gz。分档贡献、置信区间、目标流失和来源交集见 evaluation.json。构建开销见各快照 build.json。",
        ]
    )
    (out / "report.md").write_text("\n".join(lines), encoding="utf8")
