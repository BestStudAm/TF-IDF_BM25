import argparse
import csv
import os
from pathlib import Path

import numpy as np

from bm25_research.algorithms import METHODS
from bm25_research.evaluation import METRICS
from bm25_research.util import GIB, read_json, write_csv, write_json
from bm25_research.visualization import COLORS


NAMES = dict(zip(METHODS, ("TF-IDF", "Okapi BM25", "BM25+", "BM25L", "BM25-Adpt", "BM25T", "BM25F"), strict=True))
TIMES = tuple(f"{mode}_{stat}" for mode in ("search", "end_to_end")
              for stat in ("mean_ms", "median_ms", "p95_ms", "p99_ms", "qps"))
RESOURCES = ("build_s", "preprocessing_s", "model_prepare_s", "load_s", "peak_rss_bytes", "index_bytes")
ALL = (*METRICS, *TIMES, *RESOURCES)


def ndcg(path):
    with path.open(encoding="utf-8", newline="") as file:
        rows = {r["query_id"]: float(r["ndcg@10"]) for r in csv.DictReader(file)}
    return rows


def query_matrix(paths):
    records = [ndcg(p) for p in paths]
    if not records or not records[0] or any(r.keys() != records[0].keys() for r in records):
        raise ValueError("Identical query IDs required for all seed")
    return np.array([[r[q] for q in sorted(r)] for r in records])


def paired_query_ci(differences, sample_count=10000, seed=2026):
    """Resample query clusters; carry all dependent seed observations together."""
    data = np.asarray(differences, dtype=np.float64)
    if data.ndim != 2 or not data.size or not np.isfinite(data).all() or sample_count <= 0:
        raise ValueError("Expected finite seed × query differences")
    query_means = data.mean(axis=0)
    rng = np.random.default_rng(seed)
    means = []
    for offset in range(0, sample_count, 256):
        size = min(256, sample_count - offset)
        sampled = rng.integers(len(query_means), size=(size, len(query_means)))
        means.extend(query_means[sampled].mean(axis=1))
    return tuple(map(float, np.quantile(means, [.025, .975])))


def descriptive(row, key, values):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return
    row.update({f"{key}_mean": float(values.mean()), f"{key}_min": float(values.min()),
                f"{key}_max": float(values.max()), f"{key}_sd": float(values.std(ddof=1)) if len(values) > 1 else 0.})


def final_tables(run, sizes, seeds, rows):
    by = {(r["size"], r["algorithm"], r["seed"]): r for r in rows}
    averaged, comparisons, paired_seed, scaling, title = [], [], [], [], []
    arrays = {}
    for size in sizes:
        for m in METHODS:
            data = [by[size, m, seed] for seed in seeds]
            row = {"size": size, "algorithm": m, "seeds": len(seeds)}
            for k in ALL:
                descriptive(row, k, [r[k] for r in data])
            averaged.append(row)
            arrays[size, m] = query_matrix([run / f"{seed}-{size}-{m}/per_query.csv" for seed in seeds])
    for size in sizes:
        for m in METHODS:
            for base in ("tfidf", "bm25"):
                left = [by[size, m, s] for s in seeds]
                right = [by[size, base, s] for s in seeds]
                out = {"size": size, "algorithm": m, "baseline": base}
                details = [{"size": size, "algorithm": m, "baseline": base, "seed": s} for s in seeds]
                for k in ALL:
                    vals = [a[k] - b[k] for a, b in zip(left, right, strict=True)]
                    percentages = [100 * diff / b[k] if b[k] else None for diff, b in zip(vals, right, strict=True)]
                    descriptive(out, f"{k}_absolute", vals)
                    descriptive(out, f"{k}_relative_pct", [v for v in percentages if v is not None])
                    for d, absolute, relative in zip(details, vals, percentages, strict=True):
                        d.update({f"{k}_absolute": absolute, f"{k}_relative_pct": relative})
                out["ndcg_ci_low"], out["ndcg_ci_high"] = paired_query_ci(arrays[size, m] - arrays[size, base])
                comparisons.append(out)
                paired_seed.extend(details)
    for size in sizes[1:]:
        for m in METHODS:
            out = {"algorithm": m, "from_size": sizes[0], "size": size}
            d = arrays[size, m] - arrays[sizes[0], m]
            out["ndcg_ci_low"], out["ndcg_ci_high"] = paired_query_ci(d)
            for k in ALL:
                descriptive(out, f"{k}_absolute", [by[size, m, s][k] - by[sizes[0], m, s][k] for s in seeds])
            descriptive(out, "search_latency_multiplier",
                        [by[size, m, s]["search_mean_ms"] / by[sizes[0], m, s]["search_mean_ms"] for s in seeds])
            scaling.append(out)
    for size in (sizes[0], sizes[-1]):
        if not (run / "ablation/summary.json").exists():
            break
        no_title = query_matrix([run / f"ablation/{seed}-{size}/per_query.csv" for seed in seeds])
        diff = arrays[size, "bm25f"] - no_title
        lo, hi = paired_query_ci(diff)
        title.append({"size": size, "ndcg_with_title": float(arrays[size, "bm25f"].mean()),
                      "ndcg_without_title": float(no_title.mean()), "ndcg_delta": float(diff.mean()),
                      "ndcg_ci_low": lo, "ndcg_ci_high": hi})
    for filename, records in (("means_by_seed", averaged), ("baseline_comparisons", comparisons),
                              ("paired_seed_differences", paired_seed), ("scaling", scaling), ("title_ablation", title)):
        if records:
            write_csv(run / f"{filename}.csv", records)
            write_json(run / f"{filename}.json", records)
    labels = {"ndcg@10": "nDCG@10", "p@10": "Precision@10", "recall@10": "Recall@10",
              "recall@100": "Recall@100", "mrr@10": "MRR@10", "map@10": "MAP@10",
              "search_mean_ms": "Среднее поиска, мс", "search_median_ms": "Медиана поиска, мс",
              "end_to_end_mean_ms": "Среднее полного ответа, мс", "end_to_end_p95_ms": "P95 полного ответа, мс",
              "end_to_end_p99_ms": "P99 полного ответа, мс", "build_s": "Построение индекса, с",
              "model_prepare_s": "Подготовка модели, с", "peak_rss_bytes": "Пиковый RSS, байты",
              "index_bytes": "Размер на диске, байты"}
    write_csv(run / "comparison_ru.csv", [
        {"Размер, документов": r["size"], "Метод": NAMES[r["algorithm"]], "Число seed": r["seeds"],
         **{f"{label} ({ru})": r[f"{key}_{stat}"] for key, label in labels.items()
            for stat, ru in (("mean", "среднее"), ("min", "мин."), ("max", "макс."), ("sd", "SD"))}}
        for r in averaged])
    return averaged, comparisons, scaling, title


PLOTS = (
    ("ndcg@10", "nDCG@10", "ndcg", 1), ("mrr@10", "MRR@10", "mrr", 1),
    ("recall@10", "Recall@10", "recall10", 1), ("recall@100", "Recall@100", "recall100", 1),
    ("end_to_end_mean_ms", "Среднее время полного ответа, мс", "latency", 1),
    ("end_to_end_p95_ms", "P95 полного ответа, мс", "p95", 1),
    ("peak_rss_bytes", "Пиковый RSS, ГиБ", "memory", GIB),
    ("build_s", "Время построения общего индекса, с", "build", 1),
    ("index_bytes", "Общий индекс и параметры модели, МиБ", "disk", 1024**2),
    ("ndcg@10_relative_pct", "Разница nDCG@10 к TF-IDF, %", "relative_tfidf", 1),
    ("ndcg@10_relative_pct", "Разница nDCG@10 к Okapi BM25, %", "relative_bm25", 1),
)


def figures(run, averaged, comparisons, sizes):
    os.environ.setdefault("MPLCONFIGDIR", str(run / ".mpl-cache"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = run / "final_plots"
    folder.mkdir(exist_ok=True)

    def save(fig, ax, name, xlabel, ylabel):
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.legend(ncols=2)
        ax.grid(alpha=.22)
        fig.tight_layout()
        for ext in ("png", "svg"):
            fig.savefig(folder / f"{name}.{ext}", dpi=300)
        plt.close(fig)

    for key, label, name, units in PLOTS:
        fig, ax = plt.subplots(figsize=(8, 4.6))
        base = {"relative_tfidf": "tfidf", "relative_bm25": "bm25"}.get(name)
        source = averaged if base is None else [r for r in comparisons if r["baseline"] == base]
        for m in METHODS:
            group = sorted((r for r in source if r["algorithm"] == m), key=lambda r: r["size"])
            y, low, high = ([r[f"{key}_{stat}"] / units for r in group] for stat in ("mean", "min", "max"))
            ax.plot(sizes, y, "o-", label=NAMES[m], color=COLORS[m])
            ax.fill_between(sizes, low, high, color=COLORS[m], alpha=.10)
        ax.set_xscale("log")
        ax.set_xticks(sizes, [str(s // 1000) for s in sizes])
        if base:
            ax.axhline(0, color="grey", lw=.8)
        save(fig, ax, name, "Размер коллекции, тыс. документов", label)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for m in METHODS:
        group = [r for r in averaged if r["algorithm"] == m]
        x = [r["search_mean_ms_mean"] for r in group]
        y = [r["ndcg@10_mean"] for r in group]
        ax.plot(x, y, "o-", color=COLORS[m], label=NAMES[m])
        for a, b, row in zip(x, y, group, strict=True):
            ax.errorbar(a, b, xerr=[[max(0., a - row["search_mean_ms_min"])], [max(0., row["search_mean_ms_max"] - a)]],
                        yerr=[[max(0., b - row["ndcg@10_min"])], [max(0., row["ndcg@10_max"] - b)]], color=COLORS[m], alpha=.35)
    ax.set_xscale("log")
    save(fig, ax, "quality_speed", "Среднее время поиска, мс (лог. шкала)", "nDCG@10")
    return folder


def main():
    parser = argparse.ArgumentParser(description="Publish the verified full research results")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--run", type=Path)
    parser.add_argument("--export", action="store_true", help="Render optional DOCX and PDF")
    args = parser.parse_args()
    root = args.root.resolve()
    run = (args.run or root / read_json(root / "results/full/latest.json")["path"]).resolve()
    v = read_json(run / "verification.json")
    if v["status"] != "verified" or v["configs"] != 105 or v["run"] != run.name:
        raise ValueError("Must verify all 105 configurations first")
    sizes, seeds = v["sizes"], v["seeds"]
    rows = read_json(run / "summary.json")
    averaged, comparisons, scaling, title = final_tables(run, sizes, seeds, rows)
    folder = figures(run, averaged, comparisons, sizes)
    from .report import export_documents, generate

    path = generate(root, run, v, averaged, comparisons, scaling, title, folder)
    print(path, flush=True)
    if args.export:
        export_documents(path)


if __name__ == "__main__":
    main()
