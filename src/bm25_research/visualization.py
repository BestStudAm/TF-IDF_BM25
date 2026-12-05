import csv
import os
from collections import defaultdict

import numpy as np

from .algorithms import METHODS
from .evaluation import METRICS, paired_interval
from .util import GIB, read_json, write_csv, write_json


COLORS = dict(zip(METHODS, ("#555555", "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9")))
PLOTS = (
    ("ndcg@10", "nDCG@10", "ndcg"), ("mrr@10", "MRR@10", "mrr"),
    ("recall@10", "Recall@10", "recall10"), ("recall@100", "Recall@100", "recall100"),
    ("search_mean_ms", "Среднее время поиска, мс", "latency"),
    ("end_to_end_p95_ms", "P95 полного ответа, мс", "p95"),
    ("peak_rss_bytes", "Пиковый RSS, ГиБ", "memory"),
    ("build_s", "Построение общего индекса, с", "build"),
    ("index_bytes", "Индекс и параметры на диске, МиБ", "disk"),
)


def aggregate_seeds(run, rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["size"], row["algorithm"]].append(row)
    metrics = (*METRICS, "search_mean_ms", "end_to_end_p95_ms", "peak_rss_bytes", "index_bytes",
               "build_s", "model_prepare_s", "load_s")
    summary = []
    for (size, method), group in sorted(groups.items()):
        record = {"size": size, "algorithm": method, "seeds": len(group)}
        for key in metrics:
            values = [row[key] for row in group]
            record.update({f"{key}_mean": float(np.mean(values)), f"{key}_min": min(values), f"{key}_max": max(values)})
        summary.append(record)
    write_csv(run / "across_seeds.csv", summary)
    write_json(run / "across_seeds.json", summary)
    return summary


def _per_query(directory):
    with (directory / "per_query.csv").open(encoding="utf-8", newline="") as file:
        return {row["query_id"]: float(row["ndcg@10"]) for row in csv.DictReader(file)}


def compare(run, rows):
    by_key = {(r["seed"], r["size"], r["algorithm"]): r for r in rows}
    queries = {k: _per_query(run / f"{k[0]}-{k[1]}-{k[2]}") for k in by_key}
    differences = []
    for (seed, size, method), row in by_key.items():
        for baseline in ("tfidf", "bm25"):
            key = (seed, size, baseline)
            if key not in by_key:
                continue
            ref = by_key[key]
            result = {"seed": seed, "size": size, "algorithm": method, "baseline": baseline}
            for m in METRICS:
                result[f"{m}_absolute"] = row[m] - ref[m]
                result[f"{m}_relative_pct"] = 100 * (row[m] - ref[m]) / ref[m] if ref[m] else None
            lo, hi = ((0., 0.) if method == baseline else
                      paired_interval(queries[seed, size, method], queries[key]))
            differences.append(result | {"ndcg_ci_low": lo, "ndcg_ci_high": hi})
    write_csv(run / "comparisons.csv", differences)
    write_json(run / "comparisons.json", differences)
    return differences


def _figure_data(rows, key, conversion):
    values = defaultdict(list)
    for row in rows:
        val = row.get(key)
        if val is not None:
            values[row["size"]].append(val / conversion)
    x = sorted(values)
    return x, [np.mean(values[n]) for n in x], [min(values[n]) for n in x], [max(values[n]) for n in x]


def plot(run, rows, differences, chosen):
    os.environ.setdefault("MPLCONFIGDIR", str(run / ".mpl-cache"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots = run / "plots"
    plots.mkdir(exist_ok=True)

    def save(fig, ax, name, xlabel, ylabel):
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
        ax.grid(alpha=.22)
        fig.tight_layout()
        fig.savefig(plots / f"{name}.png", dpi=300)
        fig.savefig(plots / f"{name}.svg")
        plt.close(fig)

    for key, label, name in (*PLOTS, ("ndcg@10_relative_pct", "Изменение nDCG@10 к BM25, %", "relative_bm25")):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        source = rows if key in rows[0] else [r for r in differences if r["baseline"] == "bm25"]
        conversion = GIB if key == "peak_rss_bytes" else 1024**2 if key == "index_bytes" else 1
        for method in METHODS:
            x, y, lo, hi = _figure_data([r for r in source if r["algorithm"] == method], key, conversion)
            if not x:
                continue
            ax.plot(x, y, "o-", label=method, color=COLORS[method])
            if any(a != b for a, b in zip(lo, hi)):
                ax.fill_between(x, lo, hi, color=COLORS[method], alpha=.12)
        save(fig, ax, name, "Документы в коллекции", label)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for method in METHODS:
        group = [r for r in rows if r["algorithm"] == method]
        if group:
            ax.scatter([r["search_mean_ms"] for r in group], [r["ndcg@10"] for r in group],
                       color=COLORS[method], label=method, alpha=.75)
    save(fig, ax, "quality_speed", "Среднее время поиска, мс", "nDCG@10")

    fig, ax = plt.subplots(figsize=(9, 5))
    trials = [r for r in chosen["trials"] if r["stage"] == "parameters"]
    for method in METHODS:
        subset = [r for r in trials if r["algorithm"] == method]
        ax.plot(range(1, len(subset) + 1), [r["ndcg@10"] for r in subset], marker="o",
                color=COLORS[method], label=method)
    save(fig, ax, "hyperparameters", "Номер конфигурации внутри метода (chosen.json)", "nDCG@10 на train")


def report(run, rows, differences, state, chosen):
    lines = ["# Сравнение TF-IDF и модификаций BM25", "",
             f"Профиль: **{state['profile']}**. Статус: **{state['status']}** "
             f"({len(rows)}/{state['expected']} конфигураций).", ""]
    if state["profile"] != "full":
        lines += ["**Это предварительная проверка на MIRACL train, не итог исследования на dev.**", ""]
    if state["status"] != "complete":
        lines += ["**Прогон неполный. Выводы об исследовательских гипотезах не формулируются.**", ""]
    lines += ["## Условия и измерения", "",
              "Разметка сохранялась только при формировании контролируемой выборки. "
              "Неоценённые документы не считаются доказанно нерелевантными; стандартные метрики не начисляют им gain.",
              "", f"ОС: {state['environment']['os']}; CPU: {state['environment']['cpu']}; "
              f"логических ядер: {state['environment']['logical_cores']}.",
              f"Предобработка: `{chosen['preprocessing']}`; запросов настройки: {chosen['n_queries']}.",
              f"Размеры: {state['subset']['sizes']}; seed: {state['subset']['seeds']}. "
              f"Закреплено документов: {state['subset']['pinned_documents']}, "
              f"из них известных положительных: {state['subset']['pinned_positives']}.",
              "", "| Seed | Размер | Метод | nDCG@10 | MRR@10 | R@10 | R@100 | Среднее, мс | P95 полного ответа, мс |",
              "|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in sorted(rows, key=lambda x: (x["size"], x["seed"], x["algorithm"])):
        lines.append(f"| {r['seed']} | {r['size']} | {r['algorithm']} | {r['ndcg@10']:.4f} | {r['mrr@10']:.4f} | "
                     f"{r['recall@10']:.4f} | {r['recall@100']:.4f} | {r['search_mean_ms']:.3f} | {r['end_to_end_p95_ms']:.3f} |")
    if rows and state["status"] == "complete":
        lines += ["", "## Описательный анализ", ""]
        sizes = sorted({r["size"] for r in rows})
        for size in sizes:
            scored = [(m, [r for r in rows if r["size"] == size and r["algorithm"] == m]) for m in METHODS]
            means = [(m, np.mean([r["ndcg@10"] for r in group]),
                      np.mean([r["search_mean_ms"] for r in group])) for m, group in scored if group]
            best, quality, latency = max(means, key=lambda x: x[1])
            fast, _, fast_ms = min(means, key=lambda x: x[2])
            lines.append(f"- {size:,} документов: максимальное среднее nDCG@10 — {best} "
                         f"({quality:.4f}; {latency:.3f} мс). Минимальная средняя задержка — {fast} ({fast_ms:.3f} мс).")
            pareto = [m for m, q, ms in means if not any(
                oq >= q and oms <= ms and (oq > q or oms < ms) for _, oq, oms in means)]
            contrasts = [r for r in differences if r["size"] == size and r["baseline"] == "bm25" and r["algorithm"] == best]
            effect = np.mean([r["ndcg@10_absolute"] for r in contrasts])
            lines.append(f"  Парето-фронт по этим двум средним: {', '.join(pareto)}; "
                         f"средний ΔnDCG@10 лидера к Okapi: {effect:+.4f}.")
        if len(sizes) > 1:
            lines += ["", f"Изменения от {sizes[0]:,} до {sizes[-1]:,} документов (средние по seed):", "",
                      "| Метод | ΔnDCG@10 | Отношение задержек, большой / малый |",
                      "|---|---:|---:|"]
            for method in METHODS:
                first, last = ([r for r in rows if r["size"] == n and r["algorithm"] == method]
                               for n in (sizes[0], sizes[-1]))
                delta = np.mean([r["ndcg@10"] for r in last]) - np.mean([r["ndcg@10"] for r in first])
                ratio = np.mean([r["search_mean_ms"] for r in last]) / np.mean([r["search_mean_ms"] for r in first])
                lines.append(f"| {method} | {delta:+.4f} | {ratio:.2f}× |")
        lines += ["", "BM25F и Okapi различаются не только использованием заголовков. "
                  "Сравнение этих двух методов на dev не является полевой абляцией."]
        lines += ["", "Первое место по среднему не доказывает превосходства. "
                  "Парные интервалы по отдельным seed приведены в `comparisons.csv`; "
                  "затенение графиков показывает min–max между seed, не доверительный интервал.", ""]
    lines += ["## Артефакты", "", "- `summary.csv` / `summary.json`: метрики и ресурсы.",
              "- `across_seeds.csv` / `across_seeds.json`: средние, минимумы и максимумы по seed.",
              "- `comparisons.csv` / `comparisons.json`: абсолютные и относительные разницы.",
              "- `plots/`: графики PNG и SVG.", "- `*/ranking.trec`, `*/scores.csv`: рейтинги.",
              "- `status.json`, `chosen.json`: окружение, выборки и настройка.",
              "- Методология и источники: `docs/methodology.md`, `docs/algorithms.md`, `docs/references.bib`."]
    path = run / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def publish(root, profile, do_plot=True, do_report=True):
    run = root / read_json(root / "results" / profile / "latest.json")["path"]
    rows = read_json(run / "summary.json")
    state = read_json(run / "status.json")
    chosen = read_json(run / "chosen.json")
    aggregate_seeds(run, rows)
    diffs = compare(run, rows)
    if do_plot and rows:
        plot(run, rows, diffs, chosen)
    if do_report:
        return report(run, rows, diffs, state, chosen)
    return run / "plots"
