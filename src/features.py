"""Deterministic recoding and feature engineering for the CircoMod survey.

Every rule here is fixed by the questionnaire and the codebook; nothing is
estimated from the data. Applying it to the development and test sets
separately therefore gives exactly the same result as applying it before the
split, and it cannot leak information between them. Steps that learn from
data (imputation, scaling, encoding) live in the scikit-learn pipelines in
src/modeling.py.
"""
import numpy as np
import pandas as pd

TARGET = "27.4future_refurb"
SURVEY_YEAR = 2024  # fieldwork March-April 2024

COUNTRY_LABELS = {1: "Germany", 2: "Italy", 3: "India", 4: "South Africa"}
OCCUPATION_LABELS = {
    1: "full_time", 2: "part_time", 3: "student_trainee",
    4: "retired", 5: "unemployed_seeking", 6: "unemployed_not_seeking",
}
RESIDENCE_LABELS = {
    1: "single_storey_house", 2: "double_storey_house", 3: "single_room_apartment",
    4: "multi_room_apartment", 5: "dormitory_student", 6: "other",
}

# Country-specific questions: each respondent answered only the version for their own country.
EDUCATION_COLS = {1: "3.2educ.ger.same", 2: "4.educ.it", 3: "5.educ.ind", 4: "6.educ.saf"}  # same 5 levels
INCOME_COLS = {1: "21.income.ger", 2: "22.income.it", 3: "23.income.ind", 4: "24.income.saf"}
INCOME_BANDS = {1: 5, 2: 5, 3: 7, 4: 5}  # number of answer bands per country (codebook)

FURNITURE_COLS = ["30.1furn_sofa1", "30.2furn_sofa2", "30.3furn_sofa3", "30.4furn_sofa4",
                  "30.5furn_bed1", "30.6furn_bed2", "30.7furn_chairs", "30.8furn_tables"]
ELECTRONICS_COLS = ["31.1elec_aircon", "31.2elec_laund", "31.3elec_dishw", "31.4elec_fridge",
                    "31.5elec_comp", "31.6elec_tv", "31.7elec_phone"]
# Answer bands converted to an estimated count (band midpoints; open top bands are assumptions).
FURNITURE_BAND_COUNT = {1: 0, 2: 1.5, 3: 3.5, 4: 5.5, 5: 8.5, 6: 13, 7: 18, 8: 25}
ELECTRONICS_BAND_COUNT = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6, 8: 8}

# Five-point familiarity items coded 1 = very familiar ... 5 = not familiar at all: reversed so higher = more familiar.
REVERSED_FAMILIARITY = {
    "25.familiar": "ce_familiarity",
    "49.fam_rep_elec": "know_repair_elec",
    "50.fam_rep_furn": "know_repair_furn",
    "51.fam_rec_elec": "know_recycle_elec",
    "52.fam_rec_furn": "know_recycle_furn",
}

BARRIERS = [f"62.{i}{s}" for i, s in enumerate(
    ["barr_know", "barr_cost", "barr_rew", "barr_avail", "barr_qualnew", "barr_qualrep",
     "barr_sust", "barr_val", "barr_pres", "barr_easy", "barr_contr", "barr_job"], start=1)]
SOCIAL_INFLUENCE = ["61.1infl_fam", "61.2infl_peers", "61.3infl_int", "61.4infl_med", "61.5infl_org"]
MOTIVATIONS = [f"63.{i}{s}" for i, s in enumerate(
    ["mot_guar", "mot_instr", "mot_acc", "mot_img", "mot_resp", "mot_values",
     "mot_att", "mot_part", "mot_econ"], start=1)]

# Feature groups used in the models (Experiment B compares them).
FEATURE_GROUPS = {
    "demographics": ["country", "age", "female", "education", "income_rel", "occupation",
                     "residence", "living_space", "household_size", "kids_0_12", "teens_13_17"],
    "behaviour": ["26.1present_repair", "26.2present_reuse", "26.3present_recycle",
                  "26.5present_share", "38.present_rep_fur", "39.present_rep_elec",
                  "32.elec_new", "33.furn_new", "34.elec_unused", "35.furn_unused",
                  "repair_habit_elec", "repair_habit_furn", "furniture_items", "electronics_items"],
    "knowledge": list(REVERSED_FAMILIARITY.values()),
    "attitudes": ["28.implement", "29.priority", "36.1feel_repair", "36.2feel_refuse",
                  "36.3feel_recycle", "37.1choice_buy_sr", "37.2choice_buy_rep",
                  "37.3choice_buy_ur", "years_ext_furn_log", "years_ext_elec_log"],
    "barriers": BARRIERS,
    "social_influence": SOCIAL_INFLUENCE,
    "motivations": MOTIVATIONS,
    "current_refurb": ["26.4present_refurb"],
}
ALL_FEATURES = [f for group in FEATURE_GROUPS.values() for f in group]

# Measurement type of every model feature (decides its preprocessing).
NOMINAL_FEATURES = ["country", "occupation", "residence"]
BINARY_FEATURES = ["female"]
NUMERIC_FEATURES = ["age", "income_rel", "household_size", "kids_0_12", "teens_13_17",
                    "32.elec_new", "33.furn_new", "34.elec_unused", "35.furn_unused",
                    "furniture_items", "electronics_items", "years_ext_furn_log", "years_ext_elec_log"]
ORDINAL_FEATURES = [f for f in ALL_FEATURES
                    if f not in NOMINAL_FEATURES + BINARY_FEATURES + NUMERIC_FEATURES]


def repair_habit(code):
    """Collapse the 7 answers of Q57/Q58 into an ordered habit:
    0 = buys new right away (code 1), 1 = repairs only if the product is not too old (codes 2-4),
    2 = always repairs first (codes 5-7)."""
    return pd.cut(code, bins=[0, 1, 4, 7], labels=[0, 1, 2]).astype(float)


def engineer_features(raw):
    """Turn the original survey columns into the model-ready feature table (plus id and target)."""
    df = pd.DataFrame(index=raw.index)
    df["id"] = raw["id"]
    df["country"] = raw["country"].map(COUNTRY_LABELS)

    # Demographics and household
    df["age"] = SURVEY_YEAR - raw["1.birthday"]
    df["female"] = raw["2.gender"].astype(float)  # 0 = male, 1 = female (no "other" answers in the data)
    df["education"] = sum(raw[col].fillna(0) * (raw["country"] == c) for c, col in EDUCATION_COLS.items())
    income_band = sum(raw[col].fillna(0) * (raw["country"] == c) for c, col in INCOME_COLS.items())
    df["income_rel"] = (income_band - 1) / (raw["country"].map(INCOME_BANDS) - 1)
    df["occupation"] = raw["7.occupation"].map(OCCUPATION_LABELS)
    df["residence"] = raw["16.residence"].map(RESIDENCE_LABELS)
    df["living_space"] = raw["17.space"]
    df["household_size"] = raw["18.number_people"]
    lives_alone = raw["18.number_people"].eq(1)
    # Q19/Q20 were not asked of people living alone: the blank means zero children/teenagers.
    df["kids_0_12"] = raw["19.kids"].mask(lives_alone & raw["19.kids"].isna(), 0)
    df["teens_13_17"] = raw["20.teens"].mask(lives_alone & raw["20.teens"].isna(), 0)

    # Current behaviour and ownership
    for col in ["26.1present_repair", "26.2present_reuse", "26.3present_recycle", "26.5present_share",
                "38.present_rep_fur", "39.present_rep_elec", "32.elec_new", "33.furn_new",
                "34.elec_unused", "26.4present_refurb"]:
        df[col] = raw[col]
    # A percentage cannot exceed 100: two answers (200, 300) are impossible and set to missing.
    df["35.furn_unused"] = raw["35.furn_unused"].where(raw["35.furn_unused"] <= 100)
    df["repair_habit_elec"] = repair_habit(raw["57.beh_dam_elec"])
    df["repair_habit_furn"] = repair_habit(raw["58.beh_dam_furn"])
    df["furniture_items"] = raw[FURNITURE_COLS].apply(lambda s: s.map(FURNITURE_BAND_COUNT)).sum(axis=1)
    df["electronics_items"] = raw[ELECTRONICS_COLS].apply(lambda s: s.map(ELECTRONICS_BAND_COUNT)).sum(axis=1)

    # Knowledge (reversed so that higher = more familiar)
    for original, new in REVERSED_FAMILIARITY.items():
        df[new] = 6 - raw[original]

    # Attitudes and beliefs
    for col in ["28.implement", "29.priority", "36.1feel_repair", "36.2feel_refuse", "36.3feel_recycle",
                "37.1choice_buy_sr", "37.2choice_buy_rep", "37.3choice_buy_ur"]:
        df[col] = raw[col]
    # More than 100 extra years of furniture life is impossible (includes calendar years typed by mistake).
    furniture_years = raw["46.ad_years_furn"].where(raw["46.ad_years_furn"] <= 100)
    df["years_ext_furn_log"] = np.log1p(furniture_years)
    df["years_ext_elec_log"] = np.log1p(raw["47.ad_years_elec"])  # already capped at 35 by the data authors

    # Barriers, social influence and motivations (1-5 scales, higher = stronger)
    for col in BARRIERS + SOCIAL_INFLUENCE + MOTIVATIONS:
        df[col] = raw[col]

    df[TARGET] = raw[TARGET]
    return df
