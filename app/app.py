
import streamlit as st
import pandas as pd
import joblib

from pathlib import Path
from datetime import datetime
from textwrap import dedent

# =====================================================
# 1. CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AquaSense | Water Intelligence",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded"
)

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
MODEL_DIR = ROOT_DIR / "models"

MODEL_PATH = MODEL_DIR / "water_potability_model.pkl"
FEATURE_PATH = MODEL_DIR / "feature_columns.pkl"
THRESHOLD_PATH = MODEL_DIR / "optimal_threshold.pkl"
DATA_PATH = ROOT_DIR / "data" / "water_potability.csv"

FEATURES = [
    "ph", "Hardness", "Solids", "Chloramines",
    "Sulfate", "Conductivity", "Organic_carbon",
    "Trihalomethanes", "Turbidity"
]

FEATURE_LABELS = {
    "ph": "pH",
    "Hardness": "Hardness",
    "Solids": "Total Dissolved Solids",
    "Chloramines": "Chloramines",
    "Sulfate": "Sulfate",
    "Conductivity": "Conductivity",
    "Organic_carbon": "Organic Carbon",
    "Trihalomethanes": "Trihalomethanes",
    "Turbidity": "Turbidity"
}

DEFAULTS = {
    "ph": 7.0,
    "Hardness": 196.9676,
    "Solids": 20927.8336,
    "Chloramines": 7.1303,
    "Sulfate": 333.0735,
    "Conductivity": 421.8850,
    "Organic_carbon": 14.2183,
    "Trihalomethanes": 66.6225,
    "Turbidity": 3.9550
}

RANGES = {
    "ph": (0.0, 14.0),
    "Hardness": (0.0, 1000.0),
    "Solids": (0.0, 100000.0),
    "Chloramines": (0.0, 50.0),
    "Sulfate": (0.0, 1000.0),
    "Conductivity": (0.0, 2000.0),
    "Organic_carbon": (0.0, 100.0),
    "Trihalomethanes": (0.0, 300.0),
    "Turbidity": (0.0, 20.0)
}

# =====================================================
# 2. LOAD MODEL
# =====================================================

@st.cache_resource
def load_model():

    required_files = [
        MODEL_PATH,
        FEATURE_PATH,
        THRESHOLD_PATH
    ]

    for file in required_files:
        if not file.exists():
            raise FileNotFoundError(
                f"Required file not found: {file}"
            )

    model = joblib.load(MODEL_PATH)
    feature_columns = joblib.load(FEATURE_PATH)
    threshold = float(joblib.load(THRESHOLD_PATH))

    if not 0 < threshold < 1:
        raise ValueError("Invalid classification threshold.")

    if set(feature_columns) != set(FEATURES):
        raise ValueError("Feature columns do not match.")

    if not hasattr(model, "predict_proba"):
        raise ValueError("Model does not support predict_proba.")

    return model, feature_columns, threshold


@st.cache_data
def load_dataset():

    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)

    return None


try:
    model, feature_columns, BEST_THRESHOLD = load_model()
    MODEL_READY = True
    MODEL_ERROR = None

except Exception as e:
    model = None
    feature_columns = FEATURES
    BEST_THRESHOLD = 0.48
    MODEL_READY = False
    MODEL_ERROR = str(e)

df = load_dataset()

# =====================================================
# 3. SESSION STATE
# =====================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None


# =====================================================
# 4. NAVIGATION CALLBACK
# =====================================================

def navigate_to_prediction():
    st.session_state.page_navigation = "Water Prediction"


# =====================================================
# 5. CUSTOM CSS - AQUA WHITE THEME
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --primary: #087F8C;
    --secondary: #14B8A6;
    --background: #F3FAFA;
    --surface: #FFFFFF;
    --text: #173B45;
    --muted: #718A91;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #F3FAFA;
    color: #173B45;
}

[data-testid="stHeader"] {
    background: rgba(243,250,250,0.95);
}

[data-testid="stSidebar"] {
    background: #E4F3F2;
    border-right: 1px solid #CDE5E2;
}

[data-testid="stSidebar"] * {
    color: #173B45;
}

.brand {
    font-size: 29px;
    font-weight: 800;
    color: #087F8C;
    margin-bottom: 0;
}

.brand-sub {
    font-size: 11px;
    letter-spacing: 2px;
    color: #718A91;
    font-weight: 700;
    margin-top: 3px;
}

.hero {
    background: linear-gradient(120deg, #087F8C, #14B8A6);
    padding: 35px;
    border-radius: 22px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 10px 30px rgba(8,127,140,0.13);
}

.hero h1 {
    color: white !important;
    font-size: 36px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #E4FFFF;
    font-size: 15px;
}

.section-title {
    color: #173B45;
    font-size: 23px;
    font-weight: 800;
    margin: 22px 0 15px 0;
}

.metric-card {
    background: white;
    border: 1px solid #D9EBE9;
    border-radius: 17px;
    padding: 22px;
    min-height: 125px;
    box-shadow: 0 4px 15px rgba(25,80,80,0.035);
}

.metric-label {
    color: #718A91;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: #087F8C;
    font-size: 29px;
    font-weight: 800;
    margin-top: 9px;
}

.metric-note {
    color: #8BA1A5;
    font-size: 12px;
    margin-top: 4px;
}

.result-good {
    background: #E2F7EF;
    border: 1px solid #A7E6C9;
    padding: 24px;
    border-radius: 17px;
    color: #087A52;
}

.result-bad {
    background: #FFF0ED;
    border: 1px solid #F6C4B9;
    padding: 24px;
    border-radius: 17px;
    color: #B44336;
}

.result-title {
    font-size: 25px;
    font-weight: 800;
}

.info-card {
    background: white;
    border: 1px solid #D9EBE9;
    padding: 23px;
    border-radius: 17px;
    margin-bottom: 15px;
}

.stButton > button {
    background: linear-gradient(90deg,#087F8C,#14B8A6);
    color: white;
    border: none;
    border-radius: 11px;
    font-weight: 700;
    min-height: 45px;
    width: 100%;
}

.stButton > button:hover {
    background: #066873;
    color: white;
    border: none;
}

.stFormSubmitButton > button {
    background: linear-gradient(90deg,#087F8C,#14B8A6);
    color: white;
    border-radius: 11px;
    font-weight: 700;
    min-height: 48px;
}

div[data-testid="stNumberInput"] input {
    background: white;
    border-radius: 9px;
    color: #173B45;
}

.stProgress > div > div > div {
    background: #14B8A6;
}

footer {
    visibility: hidden;
}

#MainMenu {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 6. COMMON FUNCTIONS
# =====================================================

def show_hero(title, subtitle):

    html = f"""
    <div class="hero">
        <h1>{title}</h1>
        <p>{subtitle}</p>
    </div>
    """

    st.markdown(html, unsafe_allow_html=True)


def metric_card(label, value, note):

    html = f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """

    st.markdown(html, unsafe_allow_html=True)


def get_model_probabilities(input_df):

    if not MODEL_READY:
        raise RuntimeError("Model is not loaded.")

    probabilities = model.predict_proba(input_df)[0]

    classifier = (
        model.named_steps["classifier"]
        if hasattr(model, "named_steps")
        else model
    )

    classes = classifier.classes_

    probability_map = {
        int(cls): float(prob)
        for cls, prob in zip(classes, probabilities)
    }

    if 0 not in probability_map or 1 not in probability_map:
        raise ValueError("Expected model classes 0 and 1.")

    potable_probability = probability_map[1]
    non_potable_probability = probability_map[0]

    # Apply optimized threshold
    prediction = (
        1 if potable_probability >= BEST_THRESHOLD else 0
    )

    return (
        prediction,
        potable_probability,
        non_potable_probability
    )


def show_disclaimer():

    st.caption(
        "⚠️ AquaSense provides experimental machine-learning "
        "predictions. These results are not laboratory certification "
        "or a guarantee of drinking-water safety. Confirm water safety "
        "through appropriate laboratory testing."
    )


# =====================================================
# 7. SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("""
    <div style="padding:15px 5px 25px 5px;">
        <div class="brand">💧 AquaSense</div>
        <div class="brand-sub">WATER INTELLIGENCE PLATFORM</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### NAVIGATION")

    page = st.radio(
        "Select Page",
        [
            "Dashboard",
            "Water Prediction",
            "Analytics",
            "Model Information",
            "Prediction History"
        ],
        key="page_navigation",
        label_visibility="collapsed"
    )

    st.divider()

    if MODEL_READY:

        st.success("● ML Model Connected")

        classifier = (
            model.named_steps["classifier"]
            if hasattr(model, "named_steps")
            else model
        )

        st.markdown("**Active Model**")
        st.caption(type(classifier).__name__)

        st.markdown("**Optimized Threshold**")
        st.caption(f"{BEST_THRESHOLD:.2f}")

    else:

        st.error("● ML Model Not Connected")
        st.caption(MODEL_ERROR)

    st.markdown("---")

    st.caption("AquaSense | VOIS AICTE Project 2026")
    st.caption("Intelligent Water Analytics")


# =====================================================
# 8. DASHBOARD
# =====================================================

if page == "Dashboard":

    show_hero(
        "Water Intelligence Dashboard",
        "Monitor, understand and predict water quality using machine learning."
    )

    total_samples = len(df) if df is not None else 0

    if df is not None and "Potability" in df.columns:

        potable_count = int((df["Potability"] == 1).sum())
        non_potable_count = int((df["Potability"] == 0).sum())

    else:

        potable_count = 0
        non_potable_count = 0

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card(
            "DATASET SAMPLES",
            f"{total_samples:,}",
            "Available water samples"
        )

    with c2:
        metric_card(
            "POTABLE SAMPLES",
            f"{potable_count:,}",
            "Labelled as potable in dataset"
        )

    with c3:
        metric_card(
            "NON-POTABLE SAMPLES",
            f"{non_potable_count:,}",
            "Labelled as non-potable in dataset"
        )

    st.markdown(
        '<div class="section-title">Platform Overview</div>',
        unsafe_allow_html=True
    )

    a, b = st.columns(2)

    with a:
        st.markdown("""
        <div class="info-card">
            <h3>🔬 Machine Learning</h3>
            <p>Predict water potability using nine
            chemical and physical measurements.</p>
        </div>
        """, unsafe_allow_html=True)

    with b:
        st.markdown("""
        <div class="info-card">
            <h3>📊 Data Analytics</h3>
            <p>Explore dataset distributions, class balance,
            and water quality characteristics.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Quick Prediction</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Go to Water Prediction to analyze a new water sample."
    )

    # FIX 1: Button now navigates to Water Prediction
    st.button(
        "Open Water Prediction →",
        key="quick_prediction_button",
        on_click=navigate_to_prediction
    )

    if st.session_state.last_result:

        last = st.session_state.last_result

        st.markdown(
            '<div class="section-title">Latest Prediction</div>',
            unsafe_allow_html=True
        )

        if last["prediction"] == 1:
            st.success("Latest result: POTABLE")
        else:
            st.error("Latest result: NON-POTABLE")

        st.write(
            f"Potable probability: "
            f"{last['potable_probability'] * 100:.2f}%"
        )


# =====================================================
# 9. WATER PREDICTION
# =====================================================

elif page == "Water Prediction":

    show_hero(
        "Water Quality Prediction",
        "Enter laboratory measurements to generate a machine learning prediction."
    )

    if not MODEL_READY:

        st.error(
            "Model could not be loaded. Check the model files."
        )

        st.stop()

    st.markdown(
        '<div class="section-title">Water Sample Parameters</div>',
        unsafe_allow_html=True
    )

    st.info(
        "Enter all nine measurements using the same units "
        "as the training dataset."
    )

    values = {}

    with st.form("water_prediction_form"):

        cols = st.columns(3)

        for i, feature in enumerate(feature_columns):

            with cols[i % 3]:

                low, high = RANGES[feature]

                values[feature] = st.number_input(
                    FEATURE_LABELS[feature],
                    min_value=float(low),
                    max_value=float(high),
                    value=float(DEFAULTS[feature]),
                    step=0.1,
                    format="%.4f",
                    help=f"Enter {FEATURE_LABELS[feature]} measurement."
                )

        st.markdown("---")

        submitted = st.form_submit_button(
            "🔍 ANALYZE WATER SAMPLE",
            use_container_width=True
        )

    if submitted:

        try:

            input_df = pd.DataFrame(
                [[values[column] for column in feature_columns]],
                columns=feature_columns
            )

            (
                prediction,
                potable_prob,
                non_potable_prob
            ) = get_model_probabilities(input_df)

            result = {
                "timestamp": datetime.now().strftime(
                    "%d-%m-%Y %H:%M:%S"
                ),
                "prediction": prediction,
                "potable_probability": potable_prob,
                "non_potable_probability": non_potable_prob,
                "threshold": BEST_THRESHOLD,
                **values
            }

            st.session_state.last_result = result
            st.session_state.history.insert(0, result)

        except Exception as e:

            st.error(f"Prediction failed: {e}")

    result = st.session_state.last_result

    if result is not None:

        st.markdown("---")

        st.markdown(
            '<div class="section-title">Analysis Result</div>',
            unsafe_allow_html=True
        )

        if result["prediction"] == 1:

            st.markdown("""
            <div class="result-good">
                <div class="result-title">
                    ✓ PREDICTION: POTABLE
                </div>
                <p>Model classified this sample as potable.</p>
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown("""
            <div class="result-bad">
                <div class="result-title">
                    ✕ PREDICTION: NON-POTABLE
                </div>
                <p>Model classified this sample as non-potable.</p>
            </div>
            """, unsafe_allow_html=True)

        st.write("")

        p1, p2 = st.columns(2)

        with p1:
            metric_card(
                "POTABLE PROBABILITY",
                f"{result['potable_probability'] * 100:.2f}%",
                "Estimated model probability"
            )

        with p2:
            metric_card(
                "NON-POTABLE PROBABILITY",
                f"{result['non_potable_probability'] * 100:.2f}%",
                "Estimated model probability"
            )

        st.markdown(
            '<div class="section-title">Probability Distribution</div>',
            unsafe_allow_html=True
        )

        probability_df = pd.DataFrame({
            "Class": ["Potable", "Non-Potable"],
            "Probability": [
                result["potable_probability"],
                result["non_potable_probability"]
            ]
        })

        st.bar_chart(
            probability_df.set_index("Class"),
            y="Probability"
        )

        st.markdown(
            '<div class="section-title">Classification Details</div>',
            unsafe_allow_html=True
        )

        d1, d2 = st.columns(2)

        with d1:
            metric_card(
                "APPLIED THRESHOLD",
                f"{result['threshold']:.2f}",
                "Optimized cross-validation threshold"
            )

        with d2:
            metric_card(
                "PREDICTED CLASS",
                "POTABLE" if result["prediction"] == 1
                else "NON-POTABLE",
                "Final threshold-based classification"
            )

        st.markdown(
            '<div class="section-title">Input Measurements</div>',
            unsafe_allow_html=True
        )

        display_values = {
            FEATURE_LABELS[f]: result[f]
            for f in feature_columns
        }

        st.dataframe(
            pd.DataFrame([display_values]),
            use_container_width=True,
            hide_index=True
        )

        show_disclaimer()


# =====================================================
# 10. ANALYTICS
# =====================================================

elif page == "Analytics":

    show_hero(
        "Water Analytics",
        "Explore the statistical characteristics of the training dataset."
    )

    if df is None:

        st.warning("Dataset file not found in the data folder.")

    else:

        st.markdown(
            '<div class="section-title">Dataset Overview</div>',
            unsafe_allow_html=True
        )

        c1, c2, c3 = st.columns(3)

        with c1:
            metric_card(
                "TOTAL RECORDS",
                f"{len(df):,}",
                "Training dataset"
            )

        with c2:
            metric_card(
                "FEATURES",
                str(len(FEATURES)),
                "Water parameters"
            )

        with c3:
            metric_card(
                "MISSING VALUES",
                f"{int(df[FEATURES].isnull().sum().sum()):,}",
                "Before model imputation"
            )

        if "Potability" in df.columns:

            st.markdown(
                '<div class="section-title">Potability Distribution</div>',
                unsafe_allow_html=True
            )

            distribution = (
                df["Potability"]
                .value_counts()
                .rename(index={
                    0: "Non-Potable",
                    1: "Potable"
                })
            )

            st.bar_chart(distribution)

        st.markdown(
            '<div class="section-title">Feature Statistics</div>',
            unsafe_allow_html=True
        )

        st.dataframe(
            df[FEATURES].describe().T,
            use_container_width=True
        )

        st.markdown(
            '<div class="section-title">Missing Values</div>',
            unsafe_allow_html=True
        )

        missing = df[FEATURES].isnull().sum()

        st.bar_chart(missing)


# =====================================================
# 11. MODEL INFORMATION
# =====================================================

elif page == "Model Information":

    show_hero(
        "Model Information",
        "Understand the machine learning engine behind AquaSense."
    )

    if MODEL_READY:

        classifier = (
            model.named_steps["classifier"]
            if hasattr(model, "named_steps")
            else model
        )

        st.markdown(
            '<div class="section-title">Active Model</div>',
            unsafe_allow_html=True
        )

        st.markdown(f"""
        <div class="info-card">
            <h2 style="color:#087F8C;">
                🌲 {type(classifier).__name__}
            </h2>
            <p>Optimized machine learning classifier</p>
            <p><b>Preprocessing:</b> SimpleImputer Pipeline</p>
            <p><b>Prediction classes:</b> 0 = Non-Potable, 1 = Potable</p>
            <p><b>Input features:</b> 9</p>
            <p><b>Classification threshold:</b> {BEST_THRESHOLD:.2f}</p>
            <p><b>Probability method:</b> predict_proba()</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(
            '<div class="section-title">Final Test Performance</div>',
            unsafe_allow_html=True
        )

        metrics = [
            ("ACCURACY", "64.48%", "Held-out test dataset"),
            ("BALANCED ACCURACY", "62.09%", "Held-out test dataset"),
            ("POTABLE PRECISION", "54.81%", "Positive class precision"),
            ("POTABLE RECALL", "51.17%", "Positive class recall"),
            ("F1 SCORE", "52.93%", "Positive class F1 score"),
            ("ROC-AUC", "0.6705", "Classification discrimination")
        ]

        for i in range(0, len(metrics), 3):

            columns = st.columns(3)

            for j, col in enumerate(columns):

                label, value, note = metrics[i + j]

                with col:
                    metric_card(label, value, note)

        st.markdown(
            '<div class="section-title">Optimized Threshold</div>',
            unsafe_allow_html=True
        )

        metric_card(
            "BEST THRESHOLD",
            f"{BEST_THRESHOLD:.2f}",
            "Selected using out-of-fold cross-validation"
        )

        st.markdown(
            '<div class="section-title">Input Features</div>',
            unsafe_allow_html=True
        )

        st.dataframe(
            pd.DataFrame({
                "Feature": feature_columns,
                "Description": [
                    FEATURE_LABELS.get(f, f)
                    for f in feature_columns
                ]
            }),
            use_container_width=True,
            hide_index=True
        )

        st.info(
            "Performance metrics are from your latest held-out "
            "test evaluation. They do not guarantee individual "
            "prediction accuracy."
        )

    else:

        st.error(MODEL_ERROR)


# =====================================================
# 12. PREDICTION HISTORY
# =====================================================

elif page == "Prediction History":

    show_hero(
        "Prediction History",
        "Review water samples analyzed during this application session."
    )

    history = st.session_state.history

    if len(history) == 0:

        st.info(
            "No predictions yet. Analyze a water sample "
            "to see your history."
        )

    else:

        st.markdown(
            '<div class="section-title">Recent Predictions</div>',
            unsafe_allow_html=True
        )

        history_df = pd.DataFrame(history)

        history_df["Result"] = history_df["prediction"].map({
            0: "NON-POTABLE",
            1: "POTABLE"
        })

        history_df["Potable Probability (%)"] = (
            history_df["potable_probability"] * 100
        ).round(2)

        history_df["Non-Potable Probability (%)"] = (
            history_df["non_potable_probability"] * 100
        ).round(2)

        st.dataframe(
            history_df[
                [
                    "timestamp",
                    "Result",
                    "Potable Probability (%)",
                    "Non-Potable Probability (%)",
                    "ph",
                    "Hardness",
                    "Solids"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )

        st.markdown(
            '<div class="section-title">History Statistics</div>',
            unsafe_allow_html=True
        )

        total_predictions = len(history_df)

        potable_predictions = int(
            (history_df["prediction"] == 1).sum()
        )

        non_potable_predictions = int(
            (history_df["prediction"] == 0).sum()
        )

        c1, c2, c3 = st.columns(3)

        with c1:
            metric_card(
                "TOTAL ANALYSES",
                str(total_predictions),
                "Current application session"
            )

        with c2:
            metric_card(
                "POTABLE",
                str(potable_predictions),
                "Predicted potable samples"
            )

        with c3:
            metric_card(
                "NON-POTABLE",
                str(non_potable_predictions),
                "Predicted non-potable samples"
            )

        if st.button("Clear Prediction History"):

            st.session_state.history = []
            st.session_state.last_result = None

            st.rerun()



# =====================================================
# 13. FOOTER - FINAL HTML FIX
# =====================================================

footer_html = """
<div style="text-align:center; padding:30px 20px; background:#FFFFFF; border:1px solid #D9EBE9; border-radius:15px; margin-top:20px;">

<div style="color:#087F8C; font-size:24px; font-weight:800;">
💧 AquaSense
</div>

<p style="color:#173B45; font-size:15px; margin:10px 0;">
Intelligent Water Analytics Platform
</p>

<p style="color:#718A91; font-size:12px;">
VOIS AICTE Project | 2026
</p>

<hr style="border:0; border-top:1px solid #D9EBE9; margin:20px auto; max-width:400px;">

<p style="color:#8BA1A5; font-size:12px;">
Predictions are experimental and do not replace
certified laboratory water testing.
</p>

</div>
"""

# Render HTML directly
st.html(footer_html)
