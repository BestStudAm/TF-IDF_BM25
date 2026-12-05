from pathlib import Path

import pytest


def test_streamlit_theory_and_archived_demo():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    root = Path(__file__).resolve().parents[1]
    app = (root / "src/bm25_research/demo/app.py")
    at = AppTest.from_file(str(app), default_timeout=15).run()
    at.sidebar.radio[0].set_value("Об алгоритмах").run()
    assert not at.exception
    assert len(at.selectbox[0].options) == 7
    if not (root / "results/full/latest.json").is_file():
        return
    from bm25_research.demo.app import archive
    run, _, _ = archive(root)
    if not (run / "title_ablation.json").is_file():
        return
    at.sidebar.radio[0].set_value("Результаты исследования").run()
    assert not at.exception and not at.error
    at.sidebar.radio[0].set_value("Поиск документов").run()
    at.text_input[0].set_value("история русского флота")
    at.button[0].click().run()
    assert not at.exception and not at.error
    assert len(at.expander) == 10
    at.sidebar.radio[0].set_value("Сравнение алгоритмов").run()
    at.text_input[0].set_value("история русского флота")
    at.button[0].click().run()
    assert not at.exception and not at.error
    assert len(at.expander) == 20
