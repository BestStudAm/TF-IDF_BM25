# TF-IDF и варианты BM25 на MIRACL Russian

Локальный CPU-бенчмарк семи методов лексического поиска. Полный эксперимент: 5 размеров коллекции, 3 seed, 105 конфигураций и 1 252 запроса MIRACL `dev` на конфигурацию. Параметры подобраны на `train`.

## Установка и запуск

Windows, Python 3.12 x64. Команды PowerShell из корня проекта:

```powershell
.\scripts\setup.ps1
$py = ".\.venv\Scripts\python.exe"
& $py -m bm25_research doctor
& $py -m bm25_research download
& $py -m bm25_research benchmark --profile smoke --resume
& $py -m bm25_research benchmark --profile pilot --resume
& $py -m bm25_research benchmark --profile full --resume
.\scripts\finalize.ps1
```

`smoke` проверяет запуск, `pilot` подбирает параметры и оценивает ресурсы, `full` выполняет итоговые измерения. `--resume` пропускает завершённые конфигурации. `finalize.ps1` проверяет полный прогон и формирует отчёт, таблицы и графики.

Датасет, индексы и локальные артефакты не хранятся в Git. Путь к полному прогону записан в `results/full/latest.json`. В каталоге прогона находятся `comparison_ru.csv`, `baseline_comparisons.csv` и `final_plots/`. Научный отчёт создаётся в `reports/generated/research.md`.

## Локальный интерфейс

После полного прогона и финализации:

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements-demo.lock
.\scripts\demo.ps1
```

Откройте адрес, который Streamlit выведет в терминале. Интерфейс работает, пока запущен `demo.ps1`, и использует сохранённые индексы без повторного бенчмарка.

## Основные результаты

Средние по трём seed. Время — чистый поиск без предобработки запроса и загрузки индекса.

| Метод | nDCG@10, 20 тыс. | nDCG@10, 500 тыс. | Поиск на 500 тыс., мс |
|---|---:|---:|---:|
| TF-IDF | 0,5386 | 0,3065 | 17,43 |
| Okapi BM25 | 0,5492 | 0,4771 | 15,64 |
| BM25+ | 0,5567 | 0,4935 | 15,54 |
| BM25L | 0,5554 | **0,4961** | 16,46 |
| BM25-Adpt | 0,5678 | 0,4927 | 15,65 |
| BM25T | 0,5544 | 0,4918 | **15,52** |
| BM25F | **0,5781** | 0,4911 | 17,53 |

BM25F лидировал по nDCG@10 на 20–100 тыс. документов, BM25-Adpt — на 200 тыс., BM25L — на 500 тыс. На 500 тыс. BM25T показал минимальную среднюю задержку, а BM25-Adpt — наибольший Recall@100 (0,8313).

[Формулы](docs/algorithms.md) · [Методология](docs/methodology.md) · [Библиография](docs/references.bib)
