"""MLDA CW1 - Streamlit app (Phase 11).

Six pages that expose the actual analysis from MLDA_CW1_refurbishment.ipynb:
Overview, Data Exploration, Preprocessing, Model Training, Model Evaluation and
Consumer Intention Prediction.

The app never retrains anything. It loads the frozen pipelines and result tables
that the notebook saved in outputs/, and it reuses the notebook's own code in
src/ (loading, feature engineering, metrics), so the numbers shown here are
exactly the numbers in the notebook.

Run locally:  python3 -m uv run streamlit run app.py
"""
import json
import re

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import roc_curve

from src import config
from src.data import load_codebook, load_raw
from src.features import (ALL_FEATURES, COUNTRY_LABELS, FEATURE_GROUPS, INCOME_BANDS, INCOME_COLS,
                          NOMINAL_FEATURES, NUMERIC_FEATURES, OCCUPATION_LABELS, RESIDENCE_LABELS,
                          TARGET, engineer_features)
from src.modeling import classification_metrics

st.set_page_config(page_title="Refurbished-product intentions (MLDA CW1)", layout="wide")

MODEL_NAMES = ["Dummy (majority)", "Logistic Regression", "KNN", "Decision Tree", "Random Forest", "XGBoost"]
GROUP_LABELS = {
    "demographics": "Demographics & household", "behaviour": "Current behaviour & ownership",
    "knowledge": "Knowledge", "attitudes": "Attitudes & beliefs", "barriers": "Barriers",
    "social_influence": "Social influence", "motivations": "Motivations",
    "current_refurb": "Current refurbished purchasing",
}
COUNTRIES = ["Germany", "Italy", "India", "South Africa"]
CLASS_LABELS = {1: "would consider more", 0: "would not consider"}
CAVEAT = ("Predictions estimate a **self-reported intention** from a 2024 survey. They are not forecasts of "
          "actual purchases and must not be used to make decisions about individual people.")


# ---------------------------------------------------------------- data loading (cached)
def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


@st.cache_data
def load_features():
    """Engineered features for all respondents plus their partition (no respondent ids are shown anywhere)."""
    features = engineer_features(load_raw())
    split = pd.read_csv(config.DATA_PROCESSED / "split_ids.csv")
    return features.merge(split, on="id", how="left")


@st.cache_data
def load_table(name, index_col=None):
    return pd.read_csv(config.TABLES_DIR / name, index_col=index_col)


@st.cache_data
def load_json(path):
    with open(path) as handle:
        return json.load(handle)


@st.cache_resource
def load_models():
    """The frozen pipelines exactly as saved in Phase 07."""
    return {name: joblib.load(config.MODELS_DIR / f"{slug(name)}.joblib") for name in MODEL_NAMES}


@st.cache_data
def test_probabilities():
    """Predicted probability of class 1 for every test respondent and every frozen model."""
    data = load_features()
    test = data[data["partition"] == "test"]
    models = load_models()
    proba = pd.DataFrame({name: models[name].predict_proba(test[ALL_FEATURES])[:, 1] for name in MODEL_NAMES},
                         index=test.index)
    return test[["country", TARGET]].join(proba)


@st.cache_data
def question_texts():
    dictionary = load_table("p04_feature_dictionary.csv").set_index("feature")
    return dictionary["question"].fillna("").to_dict()


@st.cache_data
def income_labels():
    """Answer labels of the four country-specific income questions, read from the official codebook."""
    codebook = load_codebook().set_index("variable")
    labels = {}
    for code, column in INCOME_COLS.items():
        values = str(codebook.loc[column, "values"])
        labels[COUNTRY_LABELS[code]] = [label.strip(" ,") for label in re.findall(r"([^\[\],]+)\[\d+\]", values)]
    return labels


METADATA = load_json(config.MODELS_DIR / "model_metadata.json")
SELECTED = METADATA["selected_model"]
THRESHOLDS = METADATA["thresholds"]


def short_question(feature, limit=150):
    text = question_texts().get(feature, "")
    text = re.sub(r"^\d+[.)]?\s*", "", text)
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "..."


# ---------------------------------------------------------------- page 1: overview
def page_overview():
    st.title("Predicting consumer intentions to purchase more refurbished products")
    st.caption("MLDA CW1 · Student 00017610 · Machine Learning and Data Analytics (6COSC017C-n)")
    st.markdown(
        "**Research question:** to what extent can psychological motivations, economic barriers, social influences "
        "and existing consumer behaviours classify consumers' willingness to purchase more refurbished products, "
        "and how reliably do these predictions generalise across countries?")

    test_metrics = load_table("p08_test_metrics.csv", index_col="model")
    selected, baseline = test_metrics.loc[SELECTED], test_metrics.loc["Dummy (majority)"]
    st.subheader(f"Selected model: {SELECTED} (independent test set, 844 respondents)")
    cols = st.columns(4)
    for col, (metric, label) in zip(cols, [("macro_f1", "Macro-F1"), ("balanced_accuracy", "Balanced accuracy"),
                                           ("roc_auc", "ROC-AUC"), ("accuracy", "Accuracy")]):
        col.metric(label, f"{selected[metric]:.3f}", f"{selected[metric] - baseline[metric]:+.3f} vs majority baseline")

    left, right = st.columns(2)
    with left:
        st.markdown("#### The data")
        st.markdown(
            "- CircoMod consumer circular-economy survey, NTNU (Bashir, Senft and Klöckner)\n"
            "- 4,216 adults in Germany, Italy, India and South Africa, collected March–April 2024\n"
            "- Zenodo record [10.5281/zenodo.18163306](https://doi.org/10.5281/zenodo.18163306), "
            "licence CC BY 4.0; data article *Data in Brief* 66, 112885\n"
            "- **Target:** *\"How much do you consider to engage in the future with ... I purchase refurbished "
            "products\"*: 1 = would consider doing it more (74.5%), 0 = would not consider doing it (25.5%)")
    with right:
        st.markdown("#### How the analysis was done")
        st.markdown(
            "1. Integrity, routing and plausibility checks on the raw file\n"
            "2. Documented decision for all 127 columns, leakage audit, 80/20 test split\n"
            "3. EDA on the development set only; deterministic cleaning to 67 features\n"
            "4. Five models tuned with 5-fold cross-validation; one-standard-error selection rule\n"
            "5. One final evaluation on the test set; leave-one-country-out robustness; interpretation")
    st.markdown("#### Uncertainty of the test result (95% bootstrap intervals)")
    st.dataframe(load_table("p08_bootstrap_ci.csv", index_col=0).round(3))
    st.info(CAVEAT)


# ---------------------------------------------------------------- page 2: data exploration
def page_exploration():
    st.title("Data exploration")
    st.caption("Aggregated views only: no individual answers or respondent ids are displayed.")
    data = load_features()

    with st.sidebar:
        st.markdown("### Filters")
        countries = st.multiselect("Countries", COUNTRIES, default=COUNTRIES)
        partition = st.radio("Respondents", ["development set (used for EDA)", "all respondents"])
    view = data[data["country"].isin(countries)]
    if partition.startswith("development"):
        view = view[view["partition"] == "development"]
    if view.empty:
        st.warning("Select at least one country.")
        return
    st.write(f"**{len(view):,} respondents** selected.")

    rate = (view.groupby("country")[TARGET].agg(["mean", "size"]).reset_index()
            .rename(columns={"mean": "share", "size": "respondents"}))
    chart = alt.Chart(rate).mark_bar().encode(
        x=alt.X("country:N", sort=COUNTRIES, title=None),
        y=alt.Y("share:Q", title="share who would consider buying more", axis=alt.Axis(format="%"),
                scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("country:N", legend=None), tooltip=["country", alt.Tooltip("share:Q", format=".1%"), "respondents"])
    st.markdown("#### Target: share who would consider purchasing refurbished products more")
    st.altair_chart(chart, width="stretch")

    st.markdown("#### Explore one feature against the target")
    group = st.selectbox("Feature group", list(FEATURE_GROUPS), format_func=GROUP_LABELS.get)
    feature = st.selectbox("Feature", FEATURE_GROUPS[group])
    st.caption(short_question(feature, 300))
    frame = view[[feature, TARGET]].dropna().copy()
    frame["target"] = frame[TARGET].map(CLASS_LABELS)
    if feature in NUMERIC_FEATURES:
        chart = alt.Chart(frame).mark_bar(opacity=0.6).encode(
            x=alt.X(f"{feature}:Q", bin=alt.Bin(maxbins=30), title=feature),
            y=alt.Y("count():Q", stack=None, title="respondents"), color=alt.Color("target:N", title="target"))
        st.altair_chart(chart, width="stretch")
        st.dataframe(frame.groupby("target")[feature].describe().round(2))
    else:
        by_level = (frame.groupby(feature)[TARGET].agg(["mean", "size"]).reset_index()
                    .rename(columns={"mean": "share", "size": "respondents"}))
        by_level[feature] = by_level[feature].astype(str)
        chart = alt.Chart(by_level).mark_bar().encode(
            x=alt.X(f"{feature}:N", title=f"{feature} (answer)", sort=None),
            y=alt.Y("share:Q", title="share would consider more", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            tooltip=[feature, alt.Tooltip("share:Q", format=".1%"), "respondents"])
        st.altair_chart(chart, width="stretch")

    st.markdown("#### Correlations within a group (Spearman)")
    corr_group = st.selectbox("Group for the correlation matrix", [g for g in FEATURE_GROUPS if len(FEATURE_GROUPS[g]) > 2],
                              index=3, format_func=GROUP_LABELS.get)
    columns = [f for f in FEATURE_GROUPS[corr_group] if f not in NOMINAL_FEATURES]
    corr = view[columns].corr(method="spearman").reset_index().melt(id_vars="index", var_name="other", value_name="rho")
    heat = alt.Chart(corr).mark_rect().encode(
        x=alt.X("other:N", sort=columns, title=None), y=alt.Y("index:N", sort=columns, title=None),
        color=alt.Color("rho:Q", scale=alt.Scale(scheme="redblue", domain=[-1, 1], reverse=True)),
        tooltip=["index", "other", alt.Tooltip("rho:Q", format=".2f")])
    st.altair_chart(heat, width="stretch")

    with st.expander("Saved EDA figures from the notebook (development set)"):
        for name, caption in [("p03_target_distribution.png", "Target distribution"),
                              ("p03_country_profiles.png", "Country profiles"),
                              ("p03_cramers_v.png", "Strongest associations with the target")]:
            st.image(str(config.FIGURES_DIR / name), caption=caption)


# ---------------------------------------------------------------- page 3: preprocessing
def page_preprocessing():
    st.title("Preprocessing")
    st.markdown("#### 1. Validation of the raw file (Phase 01)")
    st.dataframe(load_table("p01_validation_summary.csv"), hide_index=True)

    st.markdown("#### 2. A recorded decision for every one of the 127 columns (Phase 02)")
    decisions = load_table("p02_variable_decisions.csv")
    st.write(decisions["decision"].value_counts().rename("columns").to_frame().T)
    chosen = st.multiselect("Show decisions", ["use", "engineer", "exclude", "target"], default=["exclude"])
    st.dataframe(decisions[decisions["decision"].isin(chosen)], hide_index=True)

    st.markdown("#### 3. Cleaning and feature engineering (Phase 04)")
    st.markdown(
        "- Children/teenagers blank for one-person households → **0** (not asked: structural zero)\n"
        "- Impossible answers → **missing**, imputed later: % unused furniture > 100 (2), furniture lifespan > 100 years (5)\n"
        "- Lifespan beliefs → **log(1 + years)**; familiarity scales **reversed** (higher = more familiar)\n"
        "- Country versions merged: **education** (5 levels) and **income** as relative band position (0–1)\n"
        "- Repair habit (7 answers) → 0/1/2; ownership bands → two estimated item counts")
    dictionary = load_table("p04_feature_dictionary.csv")
    group = st.selectbox("Feature dictionary - group", ["all"] + list(FEATURE_GROUPS),
                         format_func=lambda g: "All 67 features" if g == "all" else GROUP_LABELS[g])
    st.dataframe(dictionary if group == "all" else dictionary[dictionary["group"] == group], hide_index=True)

    st.markdown("#### 4. The preprocessing pipeline inside every model (Phase 05)")
    preprocess = load_models()[SELECTED].named_steps["preprocess"]
    steps = pd.DataFrame([
        {"feature type": name, "input features": len(columns),
         "steps": " → ".join(type(step).__name__ for step in getattr(transformer, "steps", [(None, transformer)]) for step in [step[1]])}
        for name, transformer, columns in preprocess.transformers_ if name != "remainder"])
    st.dataframe(steps, hide_index=True)
    st.write(f"67 input features become **{len(preprocess.get_feature_names_out())} model columns** after one-hot "
             "encoding. Imputation, scaling and encoding are learned on training folds only, because they sit "
             "inside the pipeline.")
    with st.expander("Pre-specified validation protocol (saved before any model was trained)"):
        st.json(load_json(config.TABLES_DIR / "p05_protocol.json"))


# ---------------------------------------------------------------- page 4: model training
def page_training():
    st.title("Model training")
    st.markdown("#### Untuned models (5-fold cross-validation, development set)")
    initial = load_table("p06_initial_cv.csv", index_col="model")
    st.dataframe(initial[["cv_macro_f1", "cv_macro_f1_sd", "cv_balanced_accuracy", "cv_roc_auc",
                          "train_macro_f1", "overfit_gap"]].round(3))
    st.caption("A training macro-F1 of 1.000 with a much lower validation score means the model memorises its training data.")

    st.markdown("#### Hyperparameter search (Experiment A)")
    tuning = load_table("p07_tuning_results.csv", index_col="model")
    st.dataframe(tuning[["search", "combinations tried", "cv_macro_f1", "cv_macro_f1_sd", "cv_balanced_accuracy",
                         "cv_roc_auc", "train_macro_f1", "best_params"]].round(3))
    plot = tuning.reset_index()
    plot["low"], plot["high"] = plot["cv_macro_f1"] - plot["cv_macro_f1_sd"], plot["cv_macro_f1"] + plot["cv_macro_f1_sd"]
    plot["selected"] = np.where(plot["model"] == SELECTED, "selected", "other")
    bars = alt.Chart(plot).mark_bar().encode(
        y=alt.Y("model:N", sort="-x", title=None),
        x=alt.X("cv_macro_f1:Q", title="cross-validated macro-F1 (± SD)", scale=alt.Scale(domain=[0.4, 0.8])),
        color=alt.Color("selected:N", scale=alt.Scale(domain=["selected", "other"], range=["#e67e22", "#4c78a8"]), legend=None))
    error = alt.Chart(plot).mark_errorbar().encode(y=alt.Y("model:N", sort="-x"), x="low:Q", x2="high:Q")
    st.altair_chart(bars + error, width="stretch")
    best = tuning["cv_macro_f1"].idxmax()
    st.markdown(
        f"**Selection rule (fixed in advance):** highest mean macro-F1 is {best} "
        f"({tuning.loc[best, 'cv_macro_f1']:.3f}); a simpler model within one standard error is preferred. "
        f"**{SELECTED}** lies within that band and is simpler, so it is selected.")

    with st.expander("Search spaces"):
        st.json(load_json(config.TABLES_DIR / "p07_search_spaces.json"))
    model = st.selectbox("Show the best 10 combinations tried for", MODEL_NAMES[1:], index=3)
    results = load_table(f"p07_cv_results_{slug(model)}.csv")
    st.dataframe(results.sort_values("rank_test_macro_f1")[["params", "mean_test_macro_f1", "std_test_macro_f1",
                                                             "mean_test_roc_auc", "mean_train_macro_f1"]].head(10).round(3),
                 hide_index=True)

    st.markdown("#### Decision thresholds (chosen on out-of-fold development predictions)")
    st.dataframe(load_table("p07_thresholds.csv", index_col="model").round(3))

    st.markdown("#### Experiment B: what each block of predictors adds beyond demographics")
    experiment = load_table("p07_experiment_b.csv")
    design = st.radio("Design", ["ladder", "single block"], horizontal=True,
                      format_func=lambda d: "Cumulative ladder" if d == "ladder" else "Demographics + one block")
    metric = st.radio("Metric", ["cv_roc_auc", "cv_macro_f1"], horizontal=True,
                      format_func=lambda m: "ROC-AUC" if m == "cv_roc_auc" else "Macro-F1")
    part = experiment[experiment["design"] == design]
    chart = alt.Chart(part).mark_bar().encode(
        y=alt.Y("feature set:N", sort=None, title=None), x=alt.X(f"{metric}:Q", scale=alt.Scale(domain=[0.5, 0.86])),
        color="model:N", yOffset="model:N", tooltip=["feature set", "model", "features", alt.Tooltip(f"{metric}:Q", format=".3f")])
    st.altair_chart(chart, width="stretch")


# ---------------------------------------------------------------- page 5: model evaluation
def page_evaluation():
    st.title("Model evaluation (independent test set)")
    st.markdown("#### Frozen models at their pre-chosen thresholds")
    metrics = load_table("p08_test_metrics.csv", index_col="model")
    st.dataframe(metrics.drop(columns=["tn", "fp", "fn", "tp"]).round(3))

    st.markdown("#### Explore a model on the test set")
    st.caption("Changing the threshold here is for exploration only. The reported results use the threshold fixed on "
               "development data; choosing it on the test set would be leakage.")
    predictions = test_probabilities()
    left, right = st.columns([1, 2])
    with left:
        model = st.selectbox("Model", MODEL_NAMES[1:], index=MODEL_NAMES[1:].index(SELECTED))
        threshold = st.slider("Decision threshold", 0.05, 0.95, float(THRESHOLDS[model]), 0.01)
        countries = st.multiselect("Countries in the test set", COUNTRIES, default=COUNTRIES)
    subset = predictions[predictions["country"].isin(countries)]
    if subset.empty or subset[TARGET].nunique() < 2:
        st.warning("Select countries that contain both classes.")
        return
    result = classification_metrics(subset[TARGET], subset[model], threshold)
    with right:
        cols = st.columns(4)
        for col, key, label in zip(cols, ["macro_f1", "balanced_accuracy", "recall", "specificity"],
                                   ["Macro-F1", "Balanced accuracy", "Recall (class 1)", "Specificity (class 0)"]):
            col.metric(label, f"{result[key]:.3f}")
        matrix = pd.DataFrame([[result["tn"], result["fp"]], [result["fn"], result["tp"]]],
                              index=["actual: would not (0)", "actual: would consider (1)"],
                              columns=["predicted 0", "predicted 1"])
        st.markdown(f"**Confusion matrix** ({len(subset)} test respondents, ROC-AUC {result['roc_auc']:.3f})")
        st.dataframe(matrix)

    curves = []
    for name in MODEL_NAMES[1:]:
        fpr, tpr, _ = roc_curve(subset[TARGET], subset[name])
        curves.append(pd.DataFrame({"false positive rate": fpr, "true positive rate": tpr, "model": name}))
    roc = alt.Chart(pd.concat(curves)).mark_line().encode(
        x="false positive rate:Q", y="true positive rate:Q", color="model:N")
    diagonal = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[4, 4], color="grey").encode(x="x", y="y")
    st.markdown("#### ROC curves (selected countries)")
    st.altair_chart(roc + diagonal, width="stretch")

    st.markdown("#### Cross-country robustness (Experiment C: leave-one-country-out)")
    loco = load_table("p09_leave_one_country_out.csv")
    chart = alt.Chart(loco[loco["model"] != "Majority baseline"]).mark_bar().encode(
        x=alt.X("country:N", sort=COUNTRIES, title=None), y=alt.Y("roc_auc:Q", scale=alt.Scale(domain=[0.5, 0.9]), title="ROC-AUC"),
        color="setting:N", xOffset="setting:N", column=alt.Column("model:N", title=None),
        tooltip=["model", "country", "setting", alt.Tooltip("roc_auc:Q", format=".3f"), alt.Tooltip("macro_f1:Q", format=".3f")])
    st.altair_chart(chart)

    st.markdown("#### What the selected model relies on (test set)")
    left, right = st.columns(2)
    groups = load_table("p10_group_importance.csv")
    groups["group"] = groups["group"].map(GROUP_LABELS)
    left.altair_chart(alt.Chart(groups).mark_bar().encode(
        y=alt.Y("group:N", sort="-x", title=None), x=alt.X("auc_drop_mean:Q", title="drop in ROC-AUC when the group is shuffled")),
        width="stretch")
    features = load_table("p10_permutation_importance.csv").head(15)
    right.altair_chart(alt.Chart(features).mark_bar().encode(
        y=alt.Y("feature:N", sort="-x", title=None), x=alt.X("auc_drop_mean:Q", title="drop in ROC-AUC (single feature)")),
        width="stretch")
    st.caption("Importance shows what the model uses, not what causes intentions.")
    with st.expander("Calibration of the selected model"):
        st.image(str(config.FIGURES_DIR / "p08_calibration.png"), width=450)
        st.write("Points above the diagonal mean the predicted probabilities are too low: an expected side effect of "
                 "class weighting. Read the scores as a ranking, not as exact probabilities.")


# ---------------------------------------------------------------- page 6: prediction
LIKERT_AGREE = {1: "1 strongly disagree", 2: "2 disagree", 3: "3 neutral", 4: "4 agree", 5: "5 strongly agree"}
FREQUENCY = {1: "never", 2: "rarely", 3: "sometimes", 4: "always"}
INFLUENCE = {1: "not at all", 2: "slightly", 3: "moderately", 4: "very", 5: "extremely"}
IMPORTANCE = {1: "not important", 2: "slightly", 3: "moderately", 4: "very", 5: "extremely"}
FAMILIARITY = {1: "not familiar at all", 2: "not very", 3: "somewhat", 4: "familiar", 5: "very familiar"}
REPAIR_DEGREE = {1: "repair nothing", 2: "up to 30%", 3: "up to 60%", 4: "almost all"}
REPAIR_HABIT = {0: "buy a new product right away", 1: "repair only if not too old", 2: "always repair first"}
EDUCATION = {1: "no education", 2: "primary school", 3: "secondary or vocational", 4: "bachelor", 5: "master or higher"}
SPACE = {1: "up to 30 m²", 2: "31-60 m²", 3: "61-90 m²", 4: "91-120 m²", 5: "121-150 m²", 6: "151 m² or more"}


def scale_for(feature):
    if feature.startswith("26.") or feature in ("26.4present_refurb",):
        return FREQUENCY
    if feature.startswith(("38.", "39.")):
        return REPAIR_DEGREE
    if feature.startswith("61."):
        return INFLUENCE
    if feature == "28.implement":
        return IMPORTANCE
    if feature.startswith(("ce_familiarity", "know_")):
        return FAMILIARITY
    if feature.startswith("repair_habit"):
        return REPAIR_HABIT
    return LIKERT_AGREE


@st.cache_data
def typical_answers():
    """Starting values for the form: development-set median (numbers, scales) or most common answer (categories)."""
    dev = load_features()
    dev = dev[dev["partition"] == "development"]
    defaults = {}
    for feature in ALL_FEATURES:
        if feature in NOMINAL_FEATURES:
            defaults[feature] = dev[feature].mode().iloc[0]
        else:
            defaults[feature] = float(dev[feature].median())
    return defaults


def page_prediction():
    st.title("Consumer intention prediction")
    st.info(CAVEAT)
    st.write("Describe a consumer profile. Every answer starts at the typical value in the development data, so you "
             "only need to change what matters to you. The frozen models then estimate whether such a consumer "
             "would consider purchasing refurbished products more.")
    defaults = typical_answers()
    profile = dict(defaults)

    st.markdown("#### Key answers")
    c1, c2, c3 = st.columns(3)
    profile["country"] = c1.selectbox("Country", COUNTRIES, index=COUNTRIES.index(defaults["country"]))
    profile["age"] = c2.number_input("Age", 18, 90, int(defaults["age"]))
    profile["female"] = float(c3.radio("Gender", ["male", "female"], index=int(defaults["female"]), horizontal=True) == "female")
    c1, c2, c3 = st.columns(3)
    profile["26.4present_refurb"] = c1.select_slider("How often do you currently purchase refurbished products?",
                                                     options=list(FREQUENCY), value=int(defaults["26.4present_refurb"]),
                                                     format_func=FREQUENCY.get)
    profile["28.implement"] = c2.select_slider("How important is it to you to implement circular behaviours?",
                                               options=list(IMPORTANCE), value=int(defaults["28.implement"]),
                                               format_func=IMPORTANCE.get)
    profile["62.8barr_val"] = c3.select_slider("Barrier: repaired/refurbished goods have a lower value",
                                               options=list(LIKERT_AGREE), value=int(defaults["62.8barr_val"]),
                                               format_func=LIKERT_AGREE.get)

    with st.expander("Household and socio-economic details"):
        c1, c2, c3 = st.columns(3)
        profile["education"] = float(c1.selectbox("Highest education", list(EDUCATION), index=int(defaults["education"]) - 1,
                                                  format_func=EDUCATION.get))
        bands = income_labels()[profile["country"]]
        band = c2.selectbox(f"Household income after tax ({profile['country']})", range(1, len(bands) + 1),
                            index=len(bands) // 2, format_func=lambda b: bands[b - 1])
        profile["income_rel"] = (band - 1) / (INCOME_BANDS[[k for k, v in COUNTRY_LABELS.items() if v == profile["country"]][0]] - 1)
        occupations, residences = list(OCCUPATION_LABELS.values()), list(RESIDENCE_LABELS.values())
        profile["occupation"] = c3.selectbox("Occupation", occupations, index=occupations.index(defaults["occupation"]),
                                             format_func=lambda s: s.replace("_", " "))
        c1, c2, c3 = st.columns(3)
        profile["residence"] = c1.selectbox("Type of residence", residences, index=residences.index(defaults["residence"]),
                                            format_func=lambda s: s.replace("_", " "))
        profile["living_space"] = float(c2.selectbox("Living space", list(SPACE), index=int(defaults["living_space"]) - 1,
                                                     format_func=SPACE.get))
        profile["household_size"] = float(c3.number_input("People in the household", 1, 15, int(defaults["household_size"])))
        c1, c2 = st.columns(2)
        profile["kids_0_12"] = float(c1.number_input("Children aged 0-12", 0, 10, 0))
        profile["teens_13_17"] = float(c2.number_input("Teenagers aged 13-17", 0, 10, 0))
        if profile["kids_0_12"] + profile["teens_13_17"] > profile["household_size"] - 1:
            st.warning("Children plus teenagers cannot exceed the household size minus the respondent.")

    for group in ["behaviour", "knowledge", "attitudes", "barriers", "social_influence", "motivations"]:
        with st.expander(GROUP_LABELS[group]):
            columns = st.columns(2)
            for i, feature in enumerate(f for f in FEATURE_GROUPS[group] if f not in ("62.8barr_val", "28.implement")):
                col = columns[i % 2]
                label = f"{feature}: {short_question(feature, 110)}"
                if feature in ("32.elec_new", "33.furn_new", "34.elec_unused", "35.furn_unused"):
                    profile[feature] = float(col.slider(label + " (%)", 0, 100, int(defaults[feature])))
                elif feature in ("furniture_items", "electronics_items"):
                    profile[feature] = float(col.number_input(label + " (estimated count)", 0.0, 100.0, float(defaults[feature])))
                elif feature in ("years_ext_furn_log", "years_ext_elec_log"):
                    years = col.number_input(label + " (extra years)", 0, 100, int(round(np.expm1(defaults[feature]))))
                    profile[feature] = float(np.log1p(years))
                else:
                    scale = scale_for(feature)
                    start = int(round(defaults[feature]))
                    profile[feature] = float(col.select_slider(label, options=list(scale), value=start if start in scale else list(scale)[0],
                                                               format_func=scale.get, key=f"input_{feature}"))

    row = pd.DataFrame([profile])[ALL_FEATURES]
    models = load_models()
    st.markdown("#### Result")
    results = []
    for name in ["Random Forest", "Logistic Regression", "XGBoost"]:
        score = float(models[name].predict_proba(row)[:, 1][0])
        results.append({"model": name + (" (selected)" if name == SELECTED else ""), "score for class 1": round(score, 3),
                        "threshold": THRESHOLDS[name],
                        "prediction": CLASS_LABELS[int(score >= THRESHOLDS[name])]})
    main = results[0]
    if main["prediction"] == CLASS_LABELS[1]:
        st.success(f"**{SELECTED}: would consider purchasing refurbished products more** "
                   f"(score {main['score for class 1']:.2f} ≥ threshold {main['threshold']:.2f})")
    else:
        st.warning(f"**{SELECTED}: would not consider purchasing refurbished products more** "
                   f"(score {main['score for class 1']:.2f} < threshold {main['threshold']:.2f})")
    st.progress(min(max(main["score for class 1"], 0.0), 1.0))
    st.dataframe(pd.DataFrame(results), hide_index=True)
    st.caption("The score ranks profiles well (test ROC-AUC 0.83) but tends to be lower than the true probability "
               "(see calibration on the evaluation page). Errors are most common for people who rarely buy "
               "refurbished products and in South Africa.")


# ---------------------------------------------------------------- navigation
def main():
    pages = [
        st.Page(page_overview, title="Overview", url_path="overview", default=True),
        st.Page(page_exploration, title="Data Exploration", url_path="exploration"),
        st.Page(page_preprocessing, title="Preprocessing", url_path="preprocessing"),
        st.Page(page_training, title="Model Training", url_path="training"),
        st.Page(page_evaluation, title="Model Evaluation", url_path="evaluation"),
        st.Page(page_prediction, title="Consumer Intention Prediction", url_path="prediction"),
    ]
    st.navigation(pages).run()


if __name__ == "__main__":
    main()
