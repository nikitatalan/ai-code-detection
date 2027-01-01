from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data-4.csv"
MODEL_PATH = ROOT / "detector_model.joblib"

# Inputs behind about 94% of the forest's feature importance.
MAIN_INPUTS = [
    "inter_key_std_ms",
    "median_inter_key_ms",
    "paste_char_ratio",
    "backspace_ratio",
    "total_keystrokes",
    "time_on_problem_min",
    "time_to_first_key_ms",
]

# The remaining model inputs: optional in the form, medians by default.
OTHER_INPUTS = [
    "pause_ratio",
    "max_continuous_type_sec",
    "comment_ratio",
    "blank_line_ratio",
    "avg_identifier_len",
    "pass_attempt_ratio",
    "run_count",
    "edit_bursts",
    "paste_events",
    "todo_count",
    "submit_minute_of_day",
]
NUMERIC_INPUTS = [*MAIN_INPUTS, *OTHER_INPUTS]

# Calculated from the raw columns, for charts and tables only.
# The saved model pipeline calculates its own ratios from the raw inputs.
ENGINEERED_FEATURES = ["relative_typing_variability", "keys_per_min"]
EXPLORE_FEATURES = [*ENGINEERED_FEATURES, *MAIN_INPUTS]

RATIO_INPUTS = {
    "paste_char_ratio", "backspace_ratio", "pause_ratio",
    "comment_ratio", "blank_line_ratio", "pass_attempt_ratio",
}
COUNT_INPUTS = {
    "total_keystrokes", "run_count", "edit_bursts",
    "paste_events", "todo_count", "submit_minute_of_day",
}
# These two are denominators in the ratio features, so they cannot be zero.
MIN_VALUES = {"median_inter_key_ms": 1.0, "time_on_problem_min": 0.1}

DISPLAY_NAMES = {
    "relative_typing_variability": "Relative typing variability",
    "keys_per_min": "Keystrokes per minute",
    "total_keystrokes": "Total keystrokes",
    "inter_key_std_ms": "Inter-key std (ms)",
    "median_inter_key_ms": "Median inter-key gap (ms)",
    "backspace_ratio": "Backspace ratio",
    "paste_char_ratio": "Paste character ratio",
    "time_on_problem_min": "Time on problem (min)",
    "time_to_first_key_ms": "Time to first key (ms)",
    "pause_ratio": "Pause ratio",
    "max_continuous_type_sec": "Longest typing stretch (s)",
    "comment_ratio": "Comment ratio",
    "blank_line_ratio": "Blank line ratio",
    "avg_identifier_len": "Average identifier length",
    "pass_attempt_ratio": "Pass/attempt ratio",
    "run_count": "Run count",
    "edit_bursts": "Edit bursts",
    "paste_events": "Paste events",
    "todo_count": "TODO count",
    "submit_minute_of_day": "Submit time (minute of day)",
}


def add_ratio_features(data: pd.DataFrame) -> pd.DataFrame:
    return data.assign(
        relative_typing_variability=data["inter_key_std_ms"] / data["median_inter_key_ms"],
        keys_per_min=data["total_keystrokes"] / data["time_on_problem_min"],
    )


@st.cache_data
def load_data() -> pd.DataFrame:
    data = pd.read_csv(DATA_PATH)
    numeric = [*NUMERIC_INPUTS, "ai_score"]
    missing = sorted({*numeric, "editor_type"} - set(data.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")

    # Drop rows without a grade instead of guessing one.
    data["ai_score"] = pd.to_numeric(data["ai_score"], errors="coerce")
    data = data.dropna(subset=["ai_score"]).copy()

    # Repair numeric fields before any filtering, charting, or prediction.
    for column in NUMERIC_INPUTS:
        values = pd.to_numeric(data[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if column in MIN_VALUES:
            values = values.where(values > 0)
        data[column] = values.fillna(values.median())
    data["backspace_ratio"] = data["backspace_ratio"].clip(0, 1)
    data["paste_char_ratio"] = data["paste_char_ratio"].clip(0, 1)
    data["ai_score"] = data["ai_score"].clip(0, 100)
    data["editor_type"] = data["editor_type"].fillna("other")
    return add_ratio_features(data)

def column_ratio(X):
    X = np.asarray(X)
    return X[:, [0]] / X[:, [1]]


def ratio_name(function_transformer, feature_names_in):
    return ["ratio"]

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container { max-width: 1180px; padding-top: 2rem; }
        [data-testid="stAppViewContainer"] { background: #ffffff; color: #172033; }
        [data-testid="stSidebar"] {
            background: #e8edf3;
            border-right: 1px solid #b8c2cf;
        }
        [data-testid="stSidebar"] * { color: #172033; }
        [data-testid="stSidebar"] h2 {
            color: #101828;
            font-size: 1.05rem;
            margin-bottom: .4rem;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label,
        [data-testid="stSidebar"] [data-baseweb="select"] > div,
        [data-testid="stSidebar"] [data-testid="stSlider"] {
            color: #172033;
        }
        [data-baseweb="select"] > div,
        [data-testid="stNumberInput"] input {
            background: #ffffff;
            color: #172033;
            border-color: #8996a6;
        }
        label, [data-testid="stCaptionContainer"] {
            color: #344054 !important;
        }
        h1, h2, h3, p { color: #172033; }
        div[data-testid="stMetric"] {
            border: 1px solid #aeb9c7; border-radius: 10px; padding: 12px;
            background: #f5f7fa;
        }
        .score-card {
            border: 2px solid #1769d1; border-radius: 10px; background: #dbeafe;
            color: #102a56; padding: 13px 16px; font-size: 1.15rem; font-weight: 700;
        }
        [data-testid="stButton"] button {
            background: #1769d1;
            color: #ffffff;
            border: 1px solid #0f4fa8;
        }
        [data-testid="stButton"] button p { color: #ffffff; }
        [data-testid="stButton"] button:hover {
            background: #0f4fa8;
            color: #ffffff;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def sidebar() -> str:
    with st.sidebar:
        st.markdown("## Navigation")
        page = st.radio("Navigation", ["Explore", "Predict"], label_visibility="collapsed")
        if page == "Explore":
            st.markdown("## Filters")
            st.session_state["min_score"] = st.slider(
                "Min score", min_value=0, max_value=100, value=0
            )
            filter_feature = st.selectbox(
                "Filter rows by feature", EXPLORE_FEATURES,
                format_func=lambda value: DISPLAY_NAMES[value],
            )
            values = load_data()[filter_feature]
            st.session_state["filter_feature"] = filter_feature
            st.session_state["filter_range"] = st.slider(
                "Feature range",
                min_value=float(values.min()),
                max_value=float(values.max()),
                value=(float(values.min()), float(values.max())),
            )
        else:
            st.markdown("## About")
            st.caption(
                "Score = average prediction of the random forest's decision trees."
            )
    return page


def explore_page(df: pd.DataFrame) -> None:
    st.title("Page 1 · Explore")
    left, right = st.columns([1.35, 1])
    with left:
        query = st.selectbox(
            "Query",
            [
                "score by paste band",
                "score by time on problem",
                "typing pattern analysis",
                "feature correlation with AI score",
                "filtered rows",
            ],
            format_func=lambda value: f"Query: {value}",
        )
    with right:
        st.write("")
        st.caption("Explore historical AI suspicion scores")

    filtered = df.copy()
    min_score = st.session_state.get("min_score", 0)
    filtered = filtered[filtered["ai_score"] >= min_score]
    filter_feature = st.session_state.get("filter_feature", EXPLORE_FEATURES[0])
    low, high = st.session_state.get(
        "filter_range", (float(df[filter_feature].min()), float(df[filter_feature].max()))
    )
    filtered = filtered[filtered[filter_feature].between(low, high)]

    if query == "score by paste band":
        filtered["paste_band"] = pd.cut(
            filtered["paste_char_ratio"],
            bins=[-np.inf, 0.05, 0.15, 0.30, np.inf],
            labels=["0–5%", "5–15%", "15–30%", "30%+"],
        )
        grouped = (
            filtered.groupby("paste_band", observed=False)["ai_score"]
            .agg(["mean", "count"])
            .rename(columns={"mean": "avg_ai_score", "count": "count"})
        )
        chart_data = grouped[["avg_ai_score"]].rename(columns={"avg_ai_score": "Average AI score"})
        table = grouped.reset_index().rename(columns={"paste_band": "band"})
        x_label = "paste band"
    elif query == "score by time on problem":
        filtered["time_band"] = pd.cut(
            filtered["time_on_problem_min"],
            bins=[-np.inf, 15, 30, 60, np.inf],
            labels=["0–15 min", "15–30 min", "30–60 min", "60+ min"],
        )
        grouped = (
            filtered.groupby("time_band", observed=False)["ai_score"]
            .agg(["mean", "count"])
            .rename(columns={"mean": "avg_ai_score", "count": "count"})
        )
        chart_data = grouped[["avg_ai_score"]].rename(columns={"avg_ai_score": "Average AI score"})
        table = grouped.reset_index().rename(columns={"time_band": "time band"})
        x_label = "time band"
    elif query == "typing pattern analysis":
        st.subheader("Typing pattern analysis")
        st.caption("Average suspicion score by behavioral telemetry bands.")
        pattern_feature = st.selectbox(
            "Typing pattern",
            [
                "relative_typing_variability",
                "keys_per_min",
                "inter_key_std_ms",
                "backspace_ratio",
                "paste_char_ratio",
                "time_to_first_key_ms",
            ],
            format_func=lambda value: DISPLAY_NAMES[value],
        )
        if filtered.empty:
            st.warning("No rows match the current filters.")
            return
        if filtered[pattern_feature].nunique() < 2:
            st.info("Not enough variation in this feature for pattern analysis.")
            return
        bands = pd.qcut(
            filtered[pattern_feature],
            q=min(4, filtered[pattern_feature].nunique()),
            duplicates="drop",
        )
        table = (
            filtered.assign(pattern_band=bands)
            .groupby("pattern_band", observed=False)["ai_score"]
            .agg(["mean", "count"])
            .rename(columns={"mean": "avg_ai_score", "count": "submissions"})
            .reset_index()
        )
        table["pattern_band"] = table["pattern_band"].astype(str)
        st.bar_chart(
            table.set_index("pattern_band")[["avg_ai_score"]],
            y_label="Average AI score",
        )
        st.dataframe(table.round(2), hide_index=True, width="stretch")
        return
    elif query == "feature correlation with AI score":
        st.subheader("Correlation between telemetry features and AI score")
        correlations = filtered[[*EXPLORE_FEATURES, "ai_score"]].corr()["ai_score"].drop("ai_score")
        correlations.index = [DISPLAY_NAMES[name] for name in correlations.index]
        st.bar_chart(correlations.rename("Pearson correlation"), y_label="Correlation")
        st.dataframe(
            correlations.rename("Pearson correlation").to_frame().round(3),
            width="stretch",
        )
        return
    else:
        st.subheader("Filtered submissions")
        st.caption(f"{len(filtered)} rows match the selected score and feature filters.")
        if filtered.empty:
            st.warning("No rows match the current filters.")
            return
        graph_feature = st.selectbox(
            "Graph feature",
            EXPLORE_FEATURES,
            format_func=lambda value: DISPLAY_NAMES[value],
        )
        graph_data = filtered[[graph_feature, "ai_score"]].rename(
            columns={graph_feature: DISPLAY_NAMES[graph_feature], "ai_score": "AI score"}
        )
        st.scatter_chart(graph_data, x=DISPLAY_NAMES[graph_feature], y="AI score")
        st.dataframe(filtered, hide_index=True, width="stretch")
        return

    st.subheader(f"Bar chart · avg ai_score by {x_label}")
    st.bar_chart(chart_data, height=230, y_label="Average AI score")
    st.subheader("Result table")
    st.caption(f"{' · '.join(table.columns)}")
    st.dataframe(table.round(2), hide_index=True, width="stretch")
    st.caption(f"{len(filtered)} repaired rows are included after filtering.")


def telemetry_input(feature: str, df: pd.DataFrame) -> float:
    default = float(df[feature].median())
    minimum = MIN_VALUES.get(feature, 0.0)
    if feature in RATIO_INPUTS:
        return st.number_input(
            DISPLAY_NAMES[feature], min_value=0.0, max_value=1.0,
            value=default, step=0.01, format="%.3f",
        )
    if feature in COUNT_INPUTS:
        return float(st.number_input(
            DISPLAY_NAMES[feature], min_value=0, value=int(default), step=1,
        ))
    return st.number_input(
        DISPLAY_NAMES[feature], min_value=minimum, value=default, step=1.0,
    )


def predict_page(df: pd.DataFrame) -> None:
    model = load_model()
    st.title("Page 2 · Predict")
    st.subheader("Telemetry inputs")
    st.caption("Enter the telemetry captured for one submission.")

    inputs = {}
    columns = st.columns(2)
    for index, feature in enumerate(MAIN_INPUTS):
        with columns[index % 2]:
            inputs[feature] = telemetry_input(feature, df)

    with st.expander("More telemetry (optional, small effect on the score)"):
        st.caption("Fields you leave unchanged use the dataset's typical value.")
        columns = st.columns(2)
        for index, feature in enumerate(OTHER_INPUTS):
            with columns[index % 2]:
                inputs[feature] = telemetry_input(feature, df)
        editors = sorted(df["editor_type"].unique())
        inputs["editor_type"] = st.selectbox(
            "Editor", editors, index=editors.index(df["editor_type"].mode()[0])
        )

    if st.button("Predict", type="primary", width="content"):
        submission = pd.DataFrame([inputs])
        prediction = float(model.predict(submission)[0])
        # Keep the inputs with the score, so an edited form never shows an old score.
        st.session_state["result"] = {
            "inputs": inputs,
            "score": int(np.clip(np.rint(prediction), 0, 100)),
            "variability": inputs["inter_key_std_ms"] / inputs["median_inter_key_ms"],
            "speed": inputs["total_keystrokes"] / inputs["time_on_problem_min"],
        }

    result = st.session_state.get("result")
    if result is None:
        return
    if result["inputs"] != inputs:
        st.info("The inputs changed. Click Predict to update the score.")
        return

    st.markdown(
        f'<div class="score-card">Suspicion score: {result["score"]}/100</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        f'Relative typing variability: {result["variability"]:.2f} '
        f'(dataset median {df["relative_typing_variability"].median():.2f}) · '
        f'Keystrokes per minute: {result["speed"]:.0f} '
        f'(dataset median {df["keys_per_min"].median():.0f})'
    )

    st.caption("This score is a reason to look closer, not proof of AI use.")


def main() -> None:
    st.set_page_config(page_title="AI code detector", page_icon="🔎", layout="wide")
    df = load_data()
    inject_styles()
    page = sidebar()
    if page == "Explore":
        explore_page(df)
    else:
        predict_page(df)


if __name__ == "__main__":
    main()
