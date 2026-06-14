from pathlib import Path
import pickle
from typing import Optional

import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "WineQT.csv"
MODEL_PATH = BASE_DIR / "wine_quality_model.pkl"


st.set_page_config(
    page_title="Wine Quality Predictor",
    page_icon=":wine_glass:",
    layout="wide",
    initial_sidebar_state="expanded",
)


FEATURE_LABELS = {
    "fixed acidity": "Fixed acidity",
    "volatile acidity": "Volatile acidity",
    "citric acid": "Citric acid",
    "residual sugar": "Residual sugar",
    "chlorides": "Chlorides",
    "free sulfur dioxide": "Free sulfur dioxide",
    "total sulfur dioxide": "Total sulfur dioxide",
    "density": "Density",
    "pH": "pH",
    "sulphates": "Sulphates",
    "alcohol": "Alcohol",
}

FEATURE_HELP = {
    "fixed acidity": "Non-volatile acids in the wine.",
    "volatile acidity": "Acetic acid level; higher values can create a vinegar-like taste.",
    "citric acid": "Adds freshness and flavor complexity.",
    "residual sugar": "Sugar remaining after fermentation.",
    "chlorides": "Salt concentration in the wine.",
    "free sulfur dioxide": "Free SO2 available for preservation.",
    "total sulfur dioxide": "Total SO2 concentration.",
    "density": "Wine density, influenced by alcohol and sugar.",
    "pH": "Acidity/alkalinity measure.",
    "sulphates": "Sulfur dioxide additives that support preservation.",
    "alcohol": "Alcohol percentage by volume.",
}


def inject_css() -> None:
    st.markdown(
        """
        <style>
            :root {
                --wine: #7b1e3a;
                --wine-dark: #4b1024;
                --ink: #1e1b1c;
                --muted: #6d6266;
                --paper: #fffaf6;
                --line: rgba(123, 30, 58, 0.16);
            }

            .stApp {
                background:
                    radial-gradient(circle at top left, rgba(123, 30, 58, 0.10), transparent 32rem),
                    linear-gradient(135deg, #fffaf6 0%, #f7f1ec 46%, #f3f5f1 100%);
                color: var(--ink);
            }

            .block-container {
                padding-top: 2.2rem;
                padding-bottom: 2rem;
                max-width: 1240px;
            }

            [data-testid="stSidebar"] {
                background: linear-gradient(180deg, #3f1223 0%, #641930 100%);
            }

            [data-testid="stSidebar"] * {
                color: #fff8f3;
            }

            .hero {
                padding: 2.2rem 2.4rem;
                border: 1px solid var(--line);
                border-radius: 8px;
                background:
                    linear-gradient(120deg, rgba(75, 16, 36, 0.95), rgba(123, 30, 58, 0.82)),
                    url("https://images.unsplash.com/photo-1510812431401-41d2bd2722f3?auto=format&fit=crop&w=1600&q=80");
                background-position: center;
                background-size: cover;
                box-shadow: 0 18px 48px rgba(77, 37, 44, 0.18);
                margin-bottom: 1.2rem;
            }

            .hero h1 {
                color: #fffaf6;
                font-size: clamp(2.1rem, 4vw, 4.4rem);
                line-height: 1;
                letter-spacing: 0;
                margin: 0 0 0.75rem;
            }

            .hero p {
                color: rgba(255, 250, 246, 0.88);
                font-size: 1.05rem;
                max-width: 760px;
                margin: 0;
            }

            .metric-card {
                border: 1px solid var(--line);
                border-radius: 8px;
                padding: 1rem 1.15rem;
                background: rgba(255, 255, 255, 0.72);
                box-shadow: 0 12px 30px rgba(77, 37, 44, 0.08);
                height: 100%;
            }

            .metric-card span {
                color: var(--muted);
                display: block;
                font-size: 0.85rem;
                margin-bottom: 0.35rem;
            }

            .metric-card strong {
                color: var(--wine-dark);
                display: block;
                font-size: 1.75rem;
                line-height: 1.1;
            }

            .prediction-panel {
                border: 1px solid var(--line);
                border-radius: 8px;
                padding: 1.25rem;
                background: rgba(255, 255, 255, 0.78);
                box-shadow: 0 16px 36px rgba(77, 37, 44, 0.10);
            }

            .quality-badge {
                display: inline-flex;
                align-items: baseline;
                gap: 0.55rem;
                color: #fffaf6;
                background: linear-gradient(135deg, #4b1024, #8f2744);
                border-radius: 8px;
                padding: 0.85rem 1.15rem;
                margin: 0.3rem 0 0.9rem;
            }

            .quality-badge strong {
                font-size: 2.2rem;
                line-height: 1;
            }

            .quality-badge span {
                color: rgba(255, 250, 246, 0.82);
                font-size: 0.95rem;
            }

            .small-note {
                color: var(--muted);
                font-size: 0.92rem;
                margin-top: 0.2rem;
            }

            div[data-testid="stMetric"] {
                background: rgba(255, 255, 255, 0.70);
                border: 1px solid var(--line);
                border-radius: 8px;
                padding: 0.85rem 1rem;
            }

            .stButton > button,
            .stDownloadButton > button {
                border-radius: 7px;
                border: 1px solid #7b1e3a;
                background: #7b1e3a;
                color: #fffaf6;
                font-weight: 700;
            }

            .stButton > button:hover,
            .stDownloadButton > button:hover {
                border-color: #4b1024;
                background: #4b1024;
                color: #fffaf6;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as file:
        return pickle.load(file)


def feature_order(model) -> list[str]:
    names = getattr(model, "feature_names_in_", None)
    if names is not None:
        return list(names)
    return [
        "fixed acidity",
        "volatile acidity",
        "citric acid",
        "residual sugar",
        "chlorides",
        "free sulfur dioxide",
        "total sulfur dioxide",
        "density",
        "pH",
        "sulphates",
        "alcohol",
    ]


def slider_step(feature: str) -> float:
    if feature in {"density", "chlorides"}:
        return 0.001
    if feature in {"free sulfur dioxide", "total sulfur dioxide"}:
        return 1.0
    if feature == "pH":
        return 0.01
    return 0.1


def format_value(feature: str) -> str:
    if feature == "density":
        return "%.5f"
    if feature == "chlorides":
        return "%.3f"
    if feature in {"free sulfur dioxide", "total sulfur dioxide"}:
        return "%.0f"
    if feature == "pH":
        return "%.2f"
    return "%.2f"


def quality_message(score: int) -> tuple[str, str]:
    if score >= 7:
        return "Premium profile", "The chemistry resembles higher-rated wines in the training data."
    if score == 6:
        return "Balanced profile", "The sample is predicted to be above the dataset midpoint."
    if score == 5:
        return "Standard profile", "The sample resembles the most common mid-quality wines."
    return "Needs refinement", "The profile is close to lower-rated wines in the training data."


def make_prediction(
    model, features: list[str], values: dict[str, float]
) -> tuple[int, Optional[pd.DataFrame]]:
    input_df = pd.DataFrame([[values[feature] for feature in features]], columns=features)
    prediction = int(model.predict(input_df)[0])

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_df)[0]
        probability_df = pd.DataFrame(
            {
                "Quality score": [str(item) for item in model.classes_],
                "Probability": probabilities,
            }
        )
        return prediction, probability_df

    return prediction, None


def render_sidebar(df: pd.DataFrame, features: list[str]) -> dict[str, float]:
    st.sidebar.markdown("## Wine Chemistry")
    st.sidebar.caption("Adjust each laboratory measurement, then review the predicted quality score.")

    values: dict[str, float] = {}
    for feature in features:
        minimum = float(df[feature].min())
        maximum = float(df[feature].max())
        median = float(df[feature].median())
        step = slider_step(feature)
        values[feature] = st.sidebar.slider(
            FEATURE_LABELS.get(feature, feature.title()),
            min_value=minimum,
            max_value=maximum,
            value=median,
            step=step,
            format=format_value(feature),
            help=FEATURE_HELP.get(feature),
        )

    return values


def render_batch_predictor(model, features: list[str]) -> None:
    st.markdown("### Batch Scoring")
    uploaded_file = st.file_uploader(
        "Upload a CSV file with the same feature columns",
        type=["csv"],
        label_visibility="collapsed",
    )

    if uploaded_file is None:
        st.info("Upload a CSV containing the 11 wine chemistry columns to score multiple samples.")
        return

    batch_df = pd.read_csv(uploaded_file)
    missing = [feature for feature in features if feature not in batch_df.columns]
    if missing:
        st.error("Missing required columns: " + ", ".join(missing))
        return

    scored_df = batch_df.copy()
    scored_df["predicted_quality"] = model.predict(batch_df[features]).astype(int)

    st.dataframe(scored_df, use_container_width=True, hide_index=True)
    st.download_button(
        "Download scored CSV",
        data=scored_df.to_csv(index=False).encode("utf-8"),
        file_name="wine_quality_predictions.csv",
        mime="text/csv",
    )


def main() -> None:
    inject_css()

    try:
        df = load_data()
        model = load_model()
    except FileNotFoundError as error:
        st.error(f"Required file not found: {error.filename}")
        st.stop()

    features = feature_order(model)
    values = render_sidebar(df, features)
    prediction, probability_df = make_prediction(model, features, values)
    label, message = quality_message(prediction)

    st.markdown(
        """
        <section class="hero">
            <h1>Wine Quality Predictor</h1>
            <p>Estimate red wine quality from physicochemical test results using your trained Random Forest model.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    metric_1, metric_2, metric_3 = st.columns(3)
    with metric_1:
        st.markdown(
            f'<div class="metric-card"><span>Dataset rows</span><strong>{len(df):,}</strong></div>',
            unsafe_allow_html=True,
        )
    with metric_2:
        st.markdown(
            f'<div class="metric-card"><span>Model features</span><strong>{len(features)}</strong></div>',
            unsafe_allow_html=True,
        )
    with metric_3:
        st.markdown(
            f'<div class="metric-card"><span>Quality classes</span><strong>{len(getattr(model, "classes_", []))}</strong></div>',
            unsafe_allow_html=True,
        )

    left_col, right_col = st.columns([1.1, 0.9], gap="large")

    with left_col:
        st.markdown("### Prediction Result")
        st.markdown(
            f"""
            <div class="prediction-panel">
                <div class="quality-badge">
                    <strong>{prediction}</strong>
                    <span>/ 10 predicted quality</span>
                </div>
                <h3>{label}</h3>
                <p class="small-note">{message}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if probability_df is not None:
            st.markdown("### Confidence by Quality Score")
            st.bar_chart(probability_df, x="Quality score", y="Probability", color="#7b1e3a")

    with right_col:
        st.markdown("### Current Sample")
        sample_df = pd.DataFrame(
            {
                "Measurement": [FEATURE_LABELS.get(feature, feature.title()) for feature in features],
                "Value": [values[feature] for feature in features],
            }
        )
        st.dataframe(sample_df, use_container_width=True, hide_index=True)

        st.markdown("### Dataset Quality Spread")
        quality_counts = (
            df["quality"]
            .value_counts()
            .sort_index()
            .rename_axis("Quality score")
            .reset_index(name="Count")
        )
        st.bar_chart(quality_counts, x="Quality score", y="Count", color="#4b1024")

    with st.expander("Score multiple wines from a CSV", expanded=False):
        render_batch_predictor(model, features)


if __name__ == "__main__":
    main()
