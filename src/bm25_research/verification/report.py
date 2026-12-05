import os
from pathlib import Path
import shutil
import subprocess

from bm25_research.evaluation import METRICS
from bm25_research.util import GIB, read_json
from .analysis import NAMES, PLOTS

TITLE = "Сравнение TF-IDF и модификаций BM25: влияние объёма русскоязычной коллекции на качество и скорость поиска"


def table(headers, data):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in
                     [headers, ["---"] * len(headers), *data])


def f(value, decimals=4, signed=False):
    return format(value, f"{'+' if signed else ''}.{decimals}f").replace(".", ",")


def ci(row):
    return f"[{f(row['ndcg_ci_low'], signed=True)}; {f(row['ndcg_ci_high'], signed=True)}]"


def generate(root, run, verification, averages, comparisons, scaling, title, figures):
    state, chosen = (read_json(run / name) for name in ("status.json", "chosen.json"))
    sizes, env = verification["sizes"], state["environment"]
    ref = {(r["size"], r["algorithm"], r["baseline"]): r for r in comparisons}
    out = root / "reports" / "generated"
    out.mkdir(parents=True, exist_ok=True)
    template = (root / "docs" / "report_template.md").read_text(encoding="utf-8")
    intro, limitations = template.split("<!-- РЕЗУЛЬТАТЫ -->")
    path = out / "research.md"
    lines = [f"# {TITLE}", "",
             f"Проверены **{verification['configs']}/105 конфигураций** и все **{verification['queries']} запросов dev** в каждой.", "",
             intro.strip(), "",
             f"Размеры, тыс.: {', '.join(str(s//1000) for s in sizes)}. Seed: {', '.join(map(str, verification['seeds']))}. "
             f"Сохранены все {state['subset']['pinned_documents']} размеченных документов выбранных запросов, "
             f"в том числе {state['subset']['pinned_positives']} положительных.", "",
             "## 14. Подбор гиперпараметров", "",
             f"При {chosen['tuning_size']//1000} тыс. документов и {chosen['n_queries']} запросах train "
             f"выбран профиль `{chosen['preprocessing']}` (русский Snowball). Pilot проверен на 100 отдельных запросах train. "
             "Ни один параметр не выбирался по dev.", "",
             table(["Метод", "Параметры"], [(NAMES[m], ", ".join(f"`{k}={v}`" for k, v in p.items()))
                                           for m, p in chosen["params"].items()]), "",
             "## 15. Окружение", "",
             f"{env['os']}; Intel Core i5-12400, {env['physical_cores']} физических ядер / {env['logical_cores']} потоков; "
             f"{f(env['total_ram_bytes']/GIB,2)} ГиБ ОЗУ; Python {env['python'].split()[0]}, NumPy {env['versions']['numpy']}. "
             "Поиск последовательный, BLAS/OMP ограничены одним потоком; RSS измерялся выборочно.", "",
             "## 16. Результаты", "",
             "Средние рассчитаны по трём seed. SD, минимум и максимум всех показателей приведены в CSV. "
             "Квантили — средние квантилей отдельных seed, не квантили смеси.", ""]
    for size in sizes:
        group = [r for r in averages if r["size"] == size]
        lines += [f"### {size//1000} тыс. документов", "",
                  table(["Метод", "nDCG@10", "P@10", "R@10", "R@100", "MRR@10", "MAP@10"],
                        [(NAMES[r["algorithm"]], *[f(r[f"{k}_mean"]) for k in METRICS]) for r in group]), "",
                  table(["Метод", "Поиск средн./мед., мс", "Ответ P95/P99, мс", "Индекс, с", "RSS, ГиБ", "Диск, МиБ"], [
                      (NAMES[r["algorithm"]], f"{f(r['search_mean_ms_mean'],2)} / {f(r['search_median_ms_mean'],2)}",
                       f"{f(r['end_to_end_p95_ms_mean'],2)} / {f(r['end_to_end_p99_ms_mean'],2)}",
                       f(r["build_s_mean"],2), f(r["peak_rss_bytes_mean"]/GIB,3), f(r["index_bytes_mean"]/1024**2,1))
                      for r in group
                  ]), ""]
    for _, label, name, _ in (*PLOTS, ("", "Соотношение качества и скорости поиска", "quality_speed", 1)):
        image = os.path.relpath(figures / f"{name}.png", out).replace("\\", "/")
        lines += [f"![{label}](<{image}>)", ""]
    lines += ["## 17. Анализ", "",
              "Парный percentile bootstrap: 10 000 перевыборок ID запросов. Все наблюдения одного запроса "
              "перевыбираются вместе, поэтому 3 756 пар «seed × запрос» не считаются независимыми. "
              "95% интервалы условны на трёх выборках, описательные, без поправки на множественные сравнения. "
              "Затенение — min–max по seed.", "", "### Эффект роста от 20 тыс. до 500 тыс.", "",
              table(["Метод", "ΔnDCG@10", "95% интервал", "Отношение задержек поиска"], [
                  (NAMES[r["algorithm"]], f(r["ndcg@10_absolute_mean"], signed=True), ci(r),
                   f"{f(r['search_latency_multiplier_mean'], 2)}×") for r in scaling if r["size"] == sizes[-1]
              ]), "", "### Баланс качества и скорости", ""]
    winners = {}
    for size in sizes:
        group = [r for r in averages if r["size"] == size]
        best = max(group, key=lambda r: r["ndcg@10_mean"])
        fast = min(group, key=lambda r: r["search_mean_ms_mean"])
        winners[size] = best["algorithm"]
        front = [NAMES[r["algorithm"]] for r in group if not any(
            o["ndcg@10_mean"] >= r["ndcg@10_mean"] and o["search_mean_ms_mean"] <= r["search_mean_ms_mean"]
            and (o["ndcg@10_mean"], o["search_mean_ms_mean"]) != (r["ndcg@10_mean"], r["search_mean_ms_mean"])
            for o in group)]
        delta = ref[size, best["algorithm"], "bm25"]
        lines.append(f"- **{size//1000} тыс.**: максимум nDCG@10 у {NAMES[best['algorithm']]} "
                     f"({f(best['ndcg@10_mean'])}; Δ к Okapi {f(delta['ndcg@10_absolute_mean'], signed=True)}, {ci(delta)}). "
                     f"Минимальная задержка у {NAMES[fast['algorithm']]} ({f(fast['search_mean_ms_mean'],2)} мс). "
                     f"Парето-фронт: {', '.join(front)}.")
    lines += ["", "### Базовые методы и издержки модификаций", "",
              "Положительное Δ времени означает замедление. Сравнения по всем метрикам к обеим базам "
              "сохранены в `baseline_comparisons.csv`.", "",
              table(["Размер, тыс.", "Метод", "ΔnDCG к Okapi [95%]", "Δ поиска к Okapi, %", "Подг. модели, с"], [
                  (r["size"]//1000, NAMES[r["algorithm"]], f"{f(c['ndcg@10_absolute_mean'],signed=True)} {ci(c)}",
                   f(c["search_mean_ms_relative_pct_mean"],1,True), f(r["model_prepare_s_mean"],2))
                  for r in averages if r["algorithm"] != "bm25" for c in [ref[r["size"], r["algorithm"], "bm25"]]
              ]), "", "### Вклад заголовка", ""]
    insert_at = len(lines) - 2
    cross_sizes = [str(n//1000) for n in sizes if ref[n, "bm25", "tfidf"]["ndcg_ci_low"] > 0]
    lines[insert_at:insert_at] = [
        "",
        "У Okapi сравнительно с TF-IDF парный интервал ΔnDCG@10 полностью выше нуля на размерах: "
        + (", ".join(cross_sizes) + " тыс." if cross_sizes else "ни на одном из проверенных") + ".",
        "",
        *[f"- {NAMES[m]}: интервал ΔnDCG@10 к Okapi включает ноль на размерах: "
          + (", ".join(ns) + " тыс." if ns else "ни на одном из проверенных") + "."
          for m in ("bm25plus", "bm25l", "bm25adpt", "bm25t", "bm25f")
          for ns in [[str(n//1000) for n in sizes if ref[n, m, "bm25"]["ndcg_ci_low"] <= 0 <= ref[n, m, "bm25"]["ndcg_ci_high"]]]],
        ""]
    largest, smallest = sizes[-1], sizes[0]
    big = {r["algorithm"]: r for r in averages if r["size"] == largest}
    small = {r["algorithm"]: r for r in averages if r["size"] == smallest}
    summary = table(["Метод", "nDCG@10: малый → большой", "Подг. модели, с (большой)", "R@100 (большой)"], [
        (NAMES[m], f"{f(small[m]['ndcg@10_mean'])} → {f(big[m]['ndcg@10_mean'])}",
         f(big[m]["model_prepare_s_mean"], 3), f(big[m]["recall@100_mean"]))
        for m in small
    ])
    n_negative = sum(r["ndcg_ci_high"] < 0 for r in comparisons
                     if r["baseline"] == "bm25" and r["algorithm"] not in ("bm25", "tfidf"))
    lines[lines.index("### Вклад заголовка"):lines.index("### Вклад заголовка")] = [
        "### Практическая интерпретация", "", summary, "",
        f"У TF-IDF на {smallest//1000} тыс. Δ к Okapi: "
        f"{f(ref[smallest, 'tfidf', 'bm25']['ndcg@10_absolute_mean'], signed=True)} "
        f"({ci(ref[smallest, 'tfidf', 'bm25'])}). Малые коллекции — естественная область, "
        "где стоит проверить более простую модель; этот эксперимент не доказывает её эквивалентность Okapi.",
        "",
        f"Число сравнений модификаций с Okapi, где интервал ΔnDCG@10 целиком ниже нуля: {n_negative}. "
        "Это не означает выигрыша по каждой метрике: сравните глубину выдачи, хвост задержки и стоимость подготовки.",
        "",
        f"На {largest//1000} тыс. подготовка BM25-Adpt занимала {f(big['bm25adpt']['model_prepare_s_mean'],2)} с, "
        f"BM25T — {f(big['bm25t']['model_prepare_s_mean'],2)} с, Okapi — {f(big['bm25']['model_prepare_s_mean'],3)} с. "
        "При редко меняющемся индексе эту стоимость можно распределить по запросам; "
        "при частых перестройках следует отдельно учитывать подготовку, а не только время ответа. "
        "Различие наблюдаемых средних задержек не является тестом значимости.",
        "",
        "Увеличение фона может вытеснять известные релевантные документы или менять DF и нормализацию. "
        "Обе причины правдоподобны, но не были разложены на независимые эффекты. "
        "Различия BM25L/BM25+ и Okapi включают замену IDF, поэтому эффект нельзя приписать одной δ.",
        ""]
    for r in title:
        lines.append(f"- {r['size']//1000} тыс.: BM25F с заголовком {f(r['ndcg_with_title'])}, "
                     f"без его вклада в TF {f(r['ndcg_without_title'])}; Δ {f(r['ndcg_delta'],signed=True)}, {ci(r)}.")
    lines += ["", "Дополнительная абляция не меняет DF и другие параметры; вариант без вклада заголовка не перенастроен."
              if title else "Сравнение BM25F с Okapi не изолирует влияние полей.", "",
              limitations.split("<!-- ЗАКЛЮЧЕНИЕ -->")[0].strip(), "", "## 19. Заключение", "",
              "Лидеры по среднему nDCG@10: "
              + "; ".join(f"{size//1000} тыс. — {NAMES[winners[size]]}" for size in sizes) + ".", "",
              f"На {largest//1000} тыс. документов лучший результат по качеству первых десяти позиций "
              f"дал {NAMES[winners[largest]]} (nDCG@10 = {f(big[winners[largest]]['ndcg@10_mean'])}). "
              f"Okapi BM25 получил {f(big['bm25']['ndcg@10_mean'])}, TF-IDF — {f(big['tfidf']['ndcg@10_mean'])}. "
              "Если важнее скорость, выбирайте "
              f"{NAMES[min(big, key=lambda m: big[m]['search_mean_ms_mean'])]}: у него минимальная "
              f"средняя задержка чистого поиска ({f(min(r['search_mean_ms_mean'] for r in big.values()),2)} мс).", "",
              "Эксперимент показал, что с ростом коллекции выбор ранжировщика становится важнее: "
              "качество снижается, время поиска растёт, а лучший метод для первых результатов меняется с размером. "
              "Парные интервалы и стоимость подготовки приведены в разделе анализа.", "",
              limitations.split("<!-- ЗАКЛЮЧЕНИЕ -->")[1].strip(), ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def export_documents(path, title=TITLE, html_path=None):
    import pypandoc

    pypandoc.convert_file(str(path), "docx", format="markdown", outputfile=str(path.with_suffix(".docx")),
                          extra_args=[f"--resource-path={path.parent}"])
    html = html_path or path.with_suffix(".html")
    pypandoc.convert_file(str(path), "html5", format="markdown", outputfile=str(html), extra_args=[
        "--standalone", "--embed-resources", f"--resource-path={path.parent}", "-V", "lang=ru",
        "-M", f"pagetitle={title}"])
    exe = shutil.which("msedge") or shutil.which("chrome")
    if not exe and os.name == "nt":
        exe = next((str(candidate) for candidate in (
            Path(os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)")) / "Microsoft/Edge/Application/msedge.exe",
            Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Google/Chrome/Application/chrome.exe",
        ) if candidate.is_file()), None)
    if not exe:
        print("Chromium browser not found; PDF was not written.")
        return
    pending = path.with_suffix(".pending.pdf")
    subprocess.run([exe, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--user-data-dir={path.parent / '.browser-profile'}",
                    f"--print-to-pdf={pending}", html.as_uri()], check=True, timeout=120)
    with pending.open("rb") as file:
        if file.read(5) != b"%PDF-":
            raise ValueError("Invalid generated PDF")
    pending.replace(path.with_suffix(".pdf"))
