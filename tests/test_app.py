from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).parent.parent / "app.py"


def run_app():
    return AppTest.from_file(APP, default_timeout=30).run()


def test_waits_for_predict():
    at = run_app()
    assert not at.exception
    assert len(at.metric) == 0
    assert "press Predict" in at.info[0].value
    assert at.number_input[0].min == 17
    assert at.number_input[0].max == 90


def test_examples():
    at = run_app()
    expected = ["58.8%", "83.5%", "28.9%"]
    for name, xgb in zip(at.selectbox[0].options, expected):
        at.selectbox[0].select(name)
        at.button[0].click().run()
        assert not at.exception
        assert at.metric[0].value == xgb


def test_capital_gain():
    at = run_app()
    at.selectbox[0].select_index(2).run()
    at.number_input[2].set_value(8000)
    at.button[0].click().run()
    assert [m.value for m in at.metric] == ["99.8%", "93.3%"]
    assert len(at.get("image")) == 1


def test_unknown_values():
    at = run_app()
    at.selectbox[0].select_index(2).run()
    for i in [4, 5, 8]:
        at.selectbox[i].select("Unknown")
    at.button[0].click().run()
    assert not at.exception
    assert [m.value for m in at.metric] == ["15.6%", "21.9%"]
    assert any("workclass = Unknown" in m.value for m in at.markdown)
