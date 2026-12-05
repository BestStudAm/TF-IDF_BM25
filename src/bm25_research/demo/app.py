import sqlite3
from contextlib import closing
from pathlib import Path
from time import perf_counter_ns

import streamlit as st

from bm25_research.algorithms import METHODS, Ranker
from bm25_research.indexing import Index
from bm25_research.preprocessing import Preprocessor
from bm25_research.util import GIB, MemoryBudget, read_json
from bm25_research.verification.analysis import NAMES


THEORY = {
    "tfidf": ("Косинус между взвешенными векторами документов и запроса.",
              r"\operatorname{IDF}(t)=1+\ln\frac{N+1}{df_t+1},\quad s=\frac{\vec q\cdot\vec d}{\|\vec q\|_2\|\vec d\|_2}",
              "Выбор TF: сырая частота или 1+ln(TF).",
              "Простая и интерпретируемая база сравнения.", "Нет BM25-нормализации длины и отдельного веса заголовка."),
    "bm25": ("Оценка насыщается при повторениях терма; длина влияет на приведённую частоту.",
             r"\ln\frac{N-df_t+0.5}{df_t+0.5}\,S(c,k_1)", "k₁ задаёт насыщение, b — нормализацию длины.",
             "Дешёвая подготовка и устойчивый базовый метод.", "RSJ-вес очень частого терма может быть отрицательным."),
    "bm25plus": ("Нижний бонус для каждого совпавшего терма, добавленный после насыщения.",
                 r"\ln\frac{N+1}{df_t}\,[S(c,k_1)+\delta]", "k₁, b и размер добавки δ.",
                 "Слабые совпадения длинных документов не теряются.", "Излишняя добавка может переоценить одиночные совпадения."),
    "bm25l": ("Нормализованная частота сдвигается перед насыщением.",
              r"\ln\frac{N+1}{df_t+0.5}\,S(c+\delta,k_1)", "k₁, b, сдвиг δ.",
              "Смягчает штраф за длину.", "Выбор δ зависит от корпуса."),
    "bm25adpt": ("Для терма сопоставляется кривая информационного выигрыша и кривая насыщения.",
                 r"s=G_1 S(c,k_t),\quad k_t\approx\arg\min_k\sum_r[G_r/G_1-S(r,k)]^2",
                 "b; kₜ вычисляется по постингам, типовой запасной kₜ=0,001.",
                 "Адаптация для каждого терма.", "Самая дорогая подготовка в данном исследовании; у редких терминов мало порогов."),
    "bm25t": ("Индивидуальное насыщение по логарифмическому моменту приведённых частот.",
              r"\frac{k_t\ln k_t}{k_t-1}=\operatorname{mean}_{c>0}\ln(1+c),\quad s=\ln\frac{N+1}{df_t+0.5}S(c,k_t)",
              "b; при kₜ=1 левая часть равна 1.", "Оценка из корпуса без разметки.",
              "Момент редкого терма оценён по малому числу документов."),
    "bm25f": ("Заголовок и текст нормализуются раздельно, а их частоты объединяются до насыщения.",
              r"u=\sum_s \frac{w_s f_s}{1-b_s+b_s L_s/\bar L_s},\quad s=\operatorname{IDF}_{RSJ}\frac{u}{k_1+u}",
              "k₁, веса и параметры длины каждого поля.", "Заголовок даёт отдельный сигнал.",
              "Нужны осмысленные поля, а поиск по ним требует дополнительных операций."),
}


def archive(root):
    run = root / read_json(root / "results/full/latest.json")["path"]
    status = read_json(run / "status.json")
    verified = read_json(run / "verification.json")
    if status["status"] != "complete" or verified["status"] != "verified" or verified["configs"] != 105:
        raise ValueError("Требуется полная проверка результатов: запустите scripts/finalize.ps1.")
    return run, status, verified


def retrieve(root, run, status, seed, size, query, methods, limit):
    configs = {row["algorithm"]: row for row in read_json(run / "summary.json")
               if row["size"] == size and row["seed"] == seed}
    chosen = read_json(run / "chosen.json")
    preprocessor = Preprocessor(chosen["preprocessing"], cache_size=0)
    budget = MemoryBudget()
    budget.check()
    output = {}
    with Index(root / "indexes" / configs[methods[0]]["index_key"][:20]) as index:
        for method in methods:
            budget.check()
            ranker = Ranker.load(index, method, configs[method]["params"], run / f"{seed}-{size}-{method}/model.npz")
            start = perf_counter_ns()
            ranked = ranker.search(ranker.prepare_query(preprocessor(query)), limit)
            output[method] = ((perf_counter_ns() - start) / 1e6, ranked)
            del ranker
    ids = sorted({d for _, ranked in output.values() for d, _ in ranked})
    db_path = (root / status["subset_path"] / "documents.sqlite").resolve()
    with closing(sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)) as db:
        docs = {d: (a, b) for d, a, b in db.execute(
            "SELECT doc_id,title,text FROM docs WHERE doc_id IN (" + ",".join("?" for _ in ids) + ")", ids)} if ids else {}
    return output, docs


def results(run, verified):
    size = st.selectbox("Документов для итоговой таблицы", verified["sizes"], format_func=lambda n: f"{n:,}".replace(",", " "))
    rows = [r for r in read_json(run / "means_by_seed.json") if r["size"] == size]
    best = max(rows, key=lambda x: x["ndcg@10_mean"])
    fast = min(rows, key=lambda x: x["search_mean_ms_mean"])
    st.markdown(f"**По nDCG@10:** {NAMES[best['algorithm']]} ({best['ndcg@10_mean']:.4f}). "
                f"**Самый быстрый поиск по среднему:** {NAMES[fast['algorithm']]} ({fast['search_mean_ms_mean']:.2f} мс).")
    st.caption("Три seed, одни и те же 1 252 запроса dev. Среднее по seed; порядковые места не заменяют доверительные интервалы.")
    st.dataframe([{"Алгоритм": NAMES[r["algorithm"]], **{label: round(r[f"{k}_mean"], 4) for k, label in (
        ("ndcg@10", "nDCG@10"), ("mrr@10", "MRR@10"), ("p@10", "P@10"), ("recall@10", "R@10"),
        ("recall@100", "R@100"), ("map@10", "MAP@10"), ("search_mean_ms", "Поиск, мс"),
        ("end_to_end_p95_ms", "P95 ответа, мс"), ("build_s", "Индекс, с"))},
        "Пик RSS, ГиБ": round(r["peak_rss_bytes_mean"] / GIB, 3),
        "Диск, МиБ": round(r["index_bytes_mean"] / 1024**2, 1)} for r in rows], hide_index=True)
    plots = {"Качество: nDCG@10": "ndcg", "Качество: MRR@10": "mrr", "Полнота: Recall@10": "recall10",
             "Полнота: Recall@100": "recall100", "Среднее время ответа": "latency", "P95 ответа": "p95",
             "Пиковое потребление памяти": "memory", "Время построения индекса": "build",
             "Размер на диске": "disk", "Качество и скорость": "quality_speed",
             "Изменение к TF-IDF": "relative_tfidf", "Изменение к Okapi": "relative_bm25"}
    graph = st.selectbox("График", list(plots))
    st.image(str(run / "final_plots" / f"{plots[graph]}.png"), caption=graph)
    st.caption("Полосы и погрешности на графиках показывают минимум и максимум между seed.")
    title = read_json(run / "title_ablation.json")
    st.markdown("**Проверка вклада заголовка в BM25F:** " + "; ".join(
        f"{r['size'] // 1000} тыс. документов: ΔnDCG@10 {r['ndcg_delta']:+.4f}" for r in title))


def main():
    root = Path.cwd()
    st.set_page_config(page_title="Лексический поиск на MIRACL Russian", layout="wide")
    st.title("Лексический поиск на MIRACL Russian")
    page = st.sidebar.radio("Раздел", ("Поиск документов", "Сравнение алгоритмов", "Результаты исследования", "Об алгоритмах"))
    if page == "Об алгоритмах":
        name = st.selectbox("Алгоритм", METHODS, format_func=NAMES.__getitem__)
        intro, formula, params, plus, minus = THEORY[name]
        st.markdown(intro)
        st.latex(formula)
        st.caption("N — объём, df — число документов с термом, c — нормализованная TF, S(c,k)=(k+1)c/(k+c).")
        for label, text in (("Параметры", params), ("Преимущества", plus), ("Недостатки", minus)):
            st.markdown(f"**{label}:** {text}")
        st.markdown("**Отличие от Okapi:** " + (intro if name != "bm25" else "Это базовый метод сравнения."))
        return
    try:
        run, status, verified = archive(root)
        if page == "Результаты исследования":
            results(run, verified)
            return
        comparison = page == "Сравнение алгоритмов"
        with st.form("search"):
            query = st.text_input("Поисковый запрос", max_chars=500, placeholder="Например: история русского флота")
            left, right = st.columns(2)
            size = left.selectbox("Размер коллекции", verified["sizes"])
            seed = right.selectbox("Seed выборки", verified["seeds"])
            limit = left.number_input("Количество результатов", min_value=1, max_value=30, value=10)
            methods = right.multiselect("Алгоритмы", METHODS, default=["bm25", "bm25f"], format_func=NAMES.__getitem__) if comparison else [
                right.selectbox("Алгоритм", METHODS, index=1, format_func=NAMES.__getitem__)]
            submit = st.form_submit_button("Найти")
        if not submit:
            return
        if not query.strip() or not methods:
            st.warning("Введите запрос и выберите хотя бы один алгоритм.")
            return
        with st.spinner("Читаем сохранённый индекс и выполняем поиск…"):
            output, docs = retrieve(root, run, status, seed, size, query, methods, int(limit))
        st.caption("Таймер включает обработку запроса и top-k, но не чтение индекса и текстов. Это разовый замер, не бенчмарк.")
        if comparison:
            positions = {m: {doc: i for i, (doc, _) in enumerate(output[m][1], 1)} for m in methods}
            ordered = list(dict.fromkeys(d for _, ranking in output.values() for d, _ in ranking))
            st.dataframe([{"Документ": d, "Заголовок": docs.get(d, ("", ""))[0],
                           **{NAMES[m]: str(positions[m].get(d, "—")) for m in methods}} for d in ordered], hide_index=True)
            st.caption("Числа — позиции; «—» означает отсутствие в top-k. Абсолютные оценки разных методов несопоставимы.")
        for m, (ms, ranked) in output.items():
            st.subheader(f"{NAMES[m]} · {ms:.2f} мс")
            if not ranked:
                st.info("В словаре не найдено ни одного терма запроса.")
            for i, (d, score) in enumerate(ranked, 1):
                title, text = docs.get(d, ("", "Текст недоступен."))
                with st.expander(f"{i}. {title or 'Без заголовка'} · {d}"):
                    st.caption(f"Оценка внутри метода: {score:.6g}")
                    st.text(text)
    except (OSError, KeyError, ValueError, MemoryError, sqlite3.Error) as error:
        st.error(f"Не удалось открыть сохранённые результаты или индекс: {error}")
        st.info("Выполните запуск из корня проекта. Интерфейс не скачивает данные и не запускает эксперименты.")


if __name__ == "__main__":
    main()
