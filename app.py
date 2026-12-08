"""Streamlit app: probability of income >50K for one person, with a SHAP explanation."""
import matplotlib.pyplot as plt
import numpy as np
import shap
import streamlit as st

from src.predict import (EXAMPLE_A, EXAMPLE_B, explain, form_options, load_models, person_frame, predict,
                         top_effects)

THRESHOLD = 0.5
EXAMPLES = {
    "Typical person (median numbers, most common categories)": None,
    "Example A: 40, married, Prof-school (the model is right)": EXAMPLE_A,
    "Example B: 32, married clerk (the model misses her)": EXAMPLE_B,
}

st.set_page_config(page_title="Income >50K, team 26", layout="wide")


@st.cache_resource
def get_models():
    xgb_pipe, lr_pipe = load_models()
    return xgb_pipe, lr_pipe, shap.TreeExplainer(xgb_pipe[-1])


@st.cache_data
def get_options():
    return form_options()


xgb_pipe, lr_pipe, explainer = get_models()
levels, education, ranges, typical = get_options()
edu_names = list(education.values())
edu_number = {name: num for num, name in education.items()}

st.title("Does this person earn more than 50K a year?")
st.write("The models are trained on the UCI Adult data (1994 US census). Fill in the form and press "
         "Predict. The app shows the probability from two models and explains the XGBoost prediction "
         "with SHAP.")

choice = st.selectbox("Start from", list(EXAMPLES))
start = EXAMPLES[choice] or typical


def number(label, col, step=1):
    low, high = ranges[col]
    return st.number_input(label, low, high, int(start[col]), step=step, key=f"{choice}-{col}")


def select(label, col):
    return st.selectbox(label, levels[col], index=levels[col].index(start[col]), key=f"{choice}-{col}")


with st.form("person"):
    person = {}
    left, middle, right = st.columns(3)
    with left:
        person["age"] = number("Age", "age")
        edu = st.selectbox("Education", edu_names, index=edu_names.index(education[start["education-num"]]),
                           key=f"{choice}-education")
        person["education-num"] = edu_number[edu]
        person["hours-per-week"] = number("Hours per week", "hours-per-week")
        person["capital-gain"] = number("Capital gain (USD per year)", "capital-gain", step=1000)
        person["capital-loss"] = number("Capital loss (USD per year)", "capital-loss", step=100)
    with middle:
        person["marital-status"] = select("Marital status", "marital-status")
        person["relationship"] = select("Relationship", "relationship")
        person["workclass"] = select("Work class", "workclass")
        person["occupation"] = select("Occupation", "occupation")
    with right:
        person["sex"] = select("Sex", "sex")
        person["race"] = select("Race", "race")
        person["native-country"] = select("Native country", "native-country")
        st.caption("Unknown means the value is missing. The data has missing work class, occupation and "
                   "native country, and the Pipeline treats them as a separate category.")
    submitted = st.form_submit_button("Predict", type="primary")

if not submitted:
    st.info("Choose an example or fill in the form, then press Predict.")
    st.stop()

row = person_frame(person)
p_xgb = predict(xgb_pipe, row)
p_lr = predict(lr_pipe, row)

st.header("Prediction")
col_xgb, col_lr = st.columns(2)
with col_xgb:
    st.metric("XGBoost (best model)", f"{p_xgb:.1%}")
    st.write(f"Answer at the threshold {THRESHOLD}: **{'>50K' if p_xgb >= THRESHOLD else '<=50K'}**")
with col_lr:
    st.metric("Logistic Regression (model of our research question)", f"{p_lr:.1%}")
    st.write(f"Answer at the threshold {THRESHOLD}: **{'>50K' if p_lr >= THRESHOLD else '<=50K'}**")
st.caption("Probability that the yearly income of this person is above 50K USD.")

st.header("Why? SHAP explanation of the XGBoost prediction")
explanation = explain(xgb_pipe, explainer, row)
plot_col, text_col = st.columns([3, 2])
with plot_col:
    plt.figure()
    shap.plots.waterfall(explanation, max_display=12, show=False)
    st.pyplot(plt.gcf())
    plt.close("all")
with text_col:
    base = explanation.base_values
    total = base + explanation.values.sum()
    st.write(f"The model starts at the average log-odds {base:.2f} (probability {1 / (1 + np.exp(-base)):.0%}) "
             f"and adds the effect of each feature. For this person it ends at {total:.2f} "
             f"(probability {p_xgb:.1%}).")
    up, down = top_effects(explanation)
    st.markdown("**Pushes towards >50K**")
    st.markdown("\n".join(f"- {name} = {value}: +{effect:.2f}" for name, value, effect in up) or "- nothing")
    st.markdown("**Pushes towards <=50K**")
    st.markdown("\n".join(f"- {name} = {value}: {effect:.2f}" for name, value, effect in down) or "- nothing")
    st.caption("Red bars push towards >50K, blue bars towards <=50K. The one-hot and spline columns of the "
               "Pipeline are added up, so there is one bar for each of the 12 fields of the form.")

with st.expander("About the models"):
    st.markdown(
        "- **XGBoost**: tuned with RandomizedSearchCV inside the week 2 Pipeline, the number of trees (536) "
        "was chosen once with early stopping. Test PR-AUC 0.8446. At the threshold 0.5 it finds 68% of the "
        "people with >50K (recall) and 79% of its >50K answers are right (precision).\n"
        "- **Logistic Regression**: the week 2 Pipeline with the ShapPairs step. The grid search chose "
        "k = 0 pairs and C = 30. Test PR-AUC 0.7937.\n"
        "- The models learned the income gaps by sex and race that are in the 1994 census data. "
        "The app is a course project and should not be used for decisions about real people.")
