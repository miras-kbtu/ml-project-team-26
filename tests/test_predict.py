import numpy as np
import pytest
import shap

from src.data import FORM_FEATURES
from src.predict import (EXAMPLE_A, EXAMPLE_B, explain, form_options, load_models,
                         person_frame, predict, top_effects)

xgb_pipe, lr_pipe = load_models()
explainer = shap.TreeExplainer(xgb_pipe[-1])
levels, education, ranges, typical = form_options()


def logit(p):
    return np.log(p / (1 - p))


def test_person_frame_columns():
    row = person_frame(EXAMPLE_A)
    assert list(row.columns) == FORM_FEATURES
    assert row.shape == (1, 12)


def test_person_frame_unknown_is_nan():
    row = person_frame(dict(typical, workclass="Unknown"))
    assert row["workclass"].isna().all()
    assert row["sex"].iloc[0] == "Male"


def test_predict_examples():
    assert predict(xgb_pipe, person_frame(EXAMPLE_A)) == pytest.approx(0.835, abs=0.001)
    assert predict(xgb_pipe, person_frame(EXAMPLE_B)) == pytest.approx(0.289, abs=0.001)


def test_predict_capital_gain():
    row = person_frame(dict(EXAMPLE_B, **{"capital-gain": 8000}))
    assert predict(xgb_pipe, row) == pytest.approx(0.998, abs=0.001)


def test_explain_has_12_features():
    explanation = explain(xgb_pipe, explainer, person_frame(EXAMPLE_A))
    assert len(explanation.values) == 12
    assert sorted(explanation.feature_names) == sorted(FORM_FEATURES)


def test_explain_sums_to_logit():
    extreme = dict(typical, age=90, **{"hours-per-week": 99, "capital-gain": 99999})
    for person in [typical, EXAMPLE_A, EXAMPLE_B, extreme]:
        row = person_frame(person)
        explanation = explain(xgb_pipe, explainer, row)
        total = explanation.base_values + explanation.values.sum()
        assert total == pytest.approx(logit(predict(xgb_pipe, row)), abs=1e-4)


def test_form_options_unknown():
    with_unknown = [col for col, values in levels.items() if "Unknown" in values]
    assert sorted(with_unknown) == ["native-country", "occupation", "workclass"]
    assert all(levels[col][-1] == "Unknown" for col in with_unknown)


def test_form_options_education():
    assert list(education) == list(range(1, 17))
    assert education[13] == "Bachelors"


def test_top_effects():
    explanation = shap.Explanation(values=np.array([0.5, -0.2, 0.1, -0.7]),
                                   data=np.array([1, 2, 3, 4]), feature_names=["a", "b", "c", "d"])
    up, down = top_effects(explanation)
    assert [name for name, value, effect in up] == ["a", "c"]
    assert [name for name, value, effect in down] == ["d", "b"]
