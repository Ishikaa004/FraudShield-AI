
import math
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="FraudShieldAI",
    page_icon="shield",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "raw" / "creditcard.csv"

API_BASE_URL = "https://fraudshield-ai-fwgm.onrender.com"

API_URL = f"{API_BASE_URL}/api/v1/predict"

NAVY = "#193452"
BLUE = "#3769A8"
GREEN = "#268568"
RED = "#CB5555"
AMBER = "#C58A32"

CHART_BG = "#FFFFFF"

# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

/* Main application */

.stApp {
    background-color: #E9EDF3;
    color: #29394D;
}

.block-container {
    max-width: 1380px;
    padding-top: 1.4rem;
    padding-bottom: 2rem;
}

/* Typography */

html, body, [class*="css"] {
    font-family: Arial, sans-serif;
}

h1 {
    font-size: 1.65rem !important;
    font-weight: 700 !important;
    color: #193452 !important;
    letter-spacing: -0.4px;
}

h2 {
    font-size: 1.35rem !important;
    font-weight: 650 !important;
    color: #193452 !important;
}

h3 {
    font-size: 1.08rem !important;
    font-weight: 650 !important;
    color: #244361 !important;
}

p, label, .stMarkdown {
    font-size: 0.89rem;
    color: #45566B;
}

small {
    font-size: 0.78rem;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background: #DFE5ED;
    border-right: 1px solid #CBD4E0;
}

[data-testid="stSidebar"] .block-container {
    padding-top: 1.5rem;
}

/* Sidebar navigation */

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    font-size: 0.91rem !important;
    font-weight: 550;
    color: #30445C;
    padding: 5px 0;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    color: #24558F;
    font-weight: 700;
}

/* Metric cards */

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #D6DEE8;
    border-radius: 8px;
    padding: 14px 16px;
    box-shadow: 0 2px 5px rgba(30, 50, 75, 0.04);
}

[data-testid="stMetricLabel"] {
    font-size: 0.78rem !important;
    color: #68798D !important;
    font-weight: 600;
}

[data-testid="stMetricValue"] {
    font-size: 1.45rem !important;
    color: #193452 !important;
    font-weight: 700;
}

/* Cards */

.panel {
    background: #FFFFFF;
    border: 1px solid #D6DEE8;
    border-radius: 9px;
    padding: 17px;
    margin-bottom: 12px;
}

.panel-title {
    color: #193452;
    font-size: 0.96rem;
    font-weight: 650;
    margin-bottom: 7px;
}

.panel-description {
    color: #718096;
    font-size: 0.79rem;
    line-height: 1.5;
}

/* Forms */

[data-testid="stForm"] {
    background: #FFFFFF;
    border: 1px solid #D6DEE8;
    border-radius: 9px;
    padding: 18px;
}

/* Inputs */

.stNumberInput label,
.stSelectbox label {
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    color: #40546C !important;
}

.stNumberInput input {
    background: #F6F8FA !important;
    color: #26394F !important;
    border: 1px solid #CFD8E3 !important;
    border-radius: 6px !important;
    font-size: 0.84rem !important;
}

.stSelectbox [data-baseweb="select"] > div {
    background: #FFFFFF;
    border: 1px solid #CFD8E3;
    border-radius: 6px;
    font-size: 0.84rem;
}

/* Buttons */

.stButton button,
.stFormSubmitButton button {
    background: #285789;
    color: #FFFFFF !important;
    border: 1px solid #285789;
    border-radius: 6px;
    font-size: 0.84rem;
    font-weight: 600;
    min-height: 38px;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    background: #193F68;
    border-color: #193F68;
}

/* Expanders */

[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 1px solid #D6DEE8;
    border-radius: 7px;
}

/* Tabs */

.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
    border-bottom: 1px solid #CDD7E2;
}

.stTabs [data-baseweb="tab"] {
    font-size: 0.84rem;
    color: #53677E;
}

/* Alerts */

[data-testid="stAlert"] {
    border-radius: 7px;
    font-size: 0.85rem;
}

/* Dividers */

hr {
    border-color: #CDD7E2 !important;
}

/* Captions */

[data-testid="stCaptionContainer"] {
    color: #78879A;
    font-size: 0.77rem;
}

/* Footer */

.footer {
    text-align: center;
    color: #7A899A;
    font-size: 0.74rem;
    padding: 16px;
    border-top: 1px solid #D2DAE4;
    margin-top: 25px;
}

/* Hide Streamlit branding */

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)

# ============================================================
# LOAD DATA
# ============================================================

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

try:
    data = load_data()

except FileNotFoundError:
    st.error(f"Dataset not found: {DATA_PATH}")
    st.stop()

# ============================================================
# MODEL EVALUATION RESULTS
# ============================================================

model_results = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Random Forest",
        "XGBoost"
    ],
    "Precision": [
        0.0530,
        0.9114,
        0.2548
    ],
    "Recall": [
        0.8737,
        0.7579,
        0.8316
    ],
    "F1 Score": [
        0.1000,
        0.8276,
        0.3901
    ],
    "ROC-AUC": [
        0.9619,
        0.9662,
        0.9751
    ],
    "PR-AUC": [
        0.6769,
        0.8040,
        0.7905
    ]
})

# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.markdown(
        "<h2 style='font-size:1.25rem !important;'>FraudShieldAI</h2>",
        unsafe_allow_html=True
    )

    st.caption("Credit Card Fraud Detection Platform")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Analytics",
            "Transaction Analysis"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.caption("SYSTEM INFORMATION")

    st.markdown("**Detection Model**")
    st.caption("XGBoost")

    st.markdown("**Anomaly Detection**")
    st.caption("Isolation Forest")

    st.markdown("**Explainability**")
    st.caption("SHAP")

# ============================================================
# COMMON DATASET STATISTICS
# ============================================================

total_transactions = len(data)

legitimate_count = int((data["Class"] == 0).sum())
fraud_count = int((data["Class"] == 1).sum())

fraud_percentage = (
    fraud_count / total_transactions * 100
    if total_transactions > 0 else 0
)

# ============================================================
# PAGE 1: OVERVIEW
# ============================================================

if page == "Overview":

    st.title("Overview")

    st.caption(
        "Fraud detection system summary and dataset statistics."
    )

    st.divider()

    # Dataset statistics

    st.subheader("Dataset Summary")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Transactions",
        f"{total_transactions:,}"
    )

    col2.metric(
        "Legitimate",
        f"{legitimate_count:,}"
    )

    col3.metric(
        "Fraudulent",
        f"{fraud_count:,}"
    )

    col4.metric(
        "Fraud Percentage",
        f"{fraud_percentage:.3f}%"
    )

    st.divider()

    # Model architecture

    st.subheader("Detection Architecture")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="panel">
            <div class="panel-title">XGBoost</div>
            <div class="panel-description">
                Supervised machine learning model used
                to classify transactions and estimate
                fraud probability.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="panel">
            <div class="panel-title">Isolation Forest</div>
            <div class="panel-description">
                Unsupervised anomaly detection model
                used to identify unusual transaction
                patterns.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="panel">
            <div class="panel-title">SHAP</div>
            <div class="panel-description">
                Explainability framework used to
                understand the contribution of
                individual features.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    # Class distribution

    st.subheader("Transaction Distribution")

    distribution = pd.DataFrame({
        "Transaction Type": [
            "Legitimate",
            "Fraud"
        ],
        "Count": [
            legitimate_count,
            fraud_count
        ]
    })

    col1, col2 = st.columns([1, 1.5])

    with col1:

        fig = px.pie(
            distribution,
            names="Transaction Type",
            values="Count",
            hole=0.65,
            color="Transaction Type",
            color_discrete_map={
                "Legitimate": GREEN,
                "Fraud": RED
            }
        )

        fig.update_layout(
            paper_bgcolor=CHART_BG,
            plot_bgcolor=CHART_BG,
            height=290,
            margin=dict(l=10, r=10, t=25, b=10),
            showlegend=True
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        st.markdown("**Dataset Information**")

        st.write(
            "The dataset contains anonymized credit card "
            "transactions with 30 input features."
        )

        st.write(
            f"- Total records: {total_transactions:,}"
        )

        st.write(
            f"- Legitimate records: {legitimate_count:,}"
        )

        st.write(
            f"- Fraud records: {fraud_count:,}"
        )

        st.write(
            f"- Input features: {len(data.columns) - 1}"
        )

        st.write(
            "- Target variable: Class"
        )

        st.info(
            "The dataset is highly imbalanced. "
            "Precision, Recall and PR-AUC are important "
            "metrics when evaluating fraud detection."
        )

# ============================================================
# PAGE 2: ANALYTICS
# ============================================================

elif page == "Analytics":

    st.title("Analytics")

    st.caption(
        "Dataset exploration and machine learning model evaluation."
    )

    st.divider()

    # --------------------------------------------------------
    # DATASET DISTRIBUTION
    # --------------------------------------------------------

    st.subheader("Dataset Analysis")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**Transaction Amount Distribution**")

        amount_data = data.copy()

        amount_data["Log Amount"] = amount_data["Amount"].apply(
            lambda value: math.log1p(max(float(value), 0))
        )

        amount_data["Transaction Type"] = (
            amount_data["Class"].map({
                0: "Legitimate",
                1: "Fraud"
            })
        )

        fig_amount = px.histogram(
            amount_data,
            x="Log Amount",
            color="Transaction Type",
            nbins=45,
            barmode="overlay",
            opacity=0.75,
            color_discrete_map={
                "Legitimate": BLUE,
                "Fraud": RED
            },
            labels={
                "Log Amount": "Log(1 + Amount)"
            }
        )

        fig_amount.update_layout(
            paper_bgcolor=CHART_BG,
            plot_bgcolor=CHART_BG,
            height=330,
            margin=dict(l=20, r=15, t=25, b=25),
            legend_title=""
        )

        st.plotly_chart(
            fig_amount,
            use_container_width=True
        )

    with col2:

        st.markdown("**Transaction Time Distribution**")

        fig_time = px.histogram(
            data,
            x="Time",
            color="Class",
            nbins=45,
            opacity=0.75,
            color_discrete_map={
                0: BLUE,
                1: RED
            },
            labels={
                "Time": "Elapsed Time (seconds)",
                "Class": "Transaction Class"
            }
        )

        fig_time.update_layout(
            paper_bgcolor=CHART_BG,
            plot_bgcolor=CHART_BG,
            height=330,
            margin=dict(l=20, r=15, t=25, b=25),
            legend_title="Class"
        )

        st.plotly_chart(
            fig_time,
            use_container_width=True
        )

    st.divider()

    # --------------------------------------------------------
    # MODEL PERFORMANCE
    # --------------------------------------------------------

    st.subheader("Model Performance Comparison")

    st.caption(
        "Recorded results from the SMOTE-based model experiments."
    )

    performance_long = model_results.melt(
        id_vars="Model",
        value_vars=[
            "Precision",
            "Recall",
            "F1 Score"
        ],
        var_name="Metric",
        value_name="Score"
    )

    fig_performance = px.bar(
        performance_long,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        color_discrete_map={
            "Precision": BLUE,
            "Recall": GREEN,
            "F1 Score": AMBER
        },
        text_auto=".3f"
    )

    fig_performance.update_layout(
        paper_bgcolor=CHART_BG,
        plot_bgcolor=CHART_BG,
        height=380,
        yaxis=dict(
            title="Score",
            range=[0, 1.05]
        ),
        margin=dict(l=20, r=20, t=30, b=25),
        legend_title=""
    )

    st.plotly_chart(
        fig_performance,
        use_container_width=True
    )

    # --------------------------------------------------------
    # AUC COMPARISON
    # --------------------------------------------------------

    st.subheader("ROC-AUC and PR-AUC")

    auc_data = model_results.melt(
        id_vars="Model",
        value_vars=[
            "ROC-AUC",
            "PR-AUC"
        ],
        var_name="Metric",
        value_name="Score"
    )

    fig_auc = px.bar(
        auc_data,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        color_discrete_map={
            "ROC-AUC": BLUE,
            "PR-AUC": GREEN
        },
        text_auto=".4f"
    )

    fig_auc.update_layout(
        paper_bgcolor=CHART_BG,
        plot_bgcolor=CHART_BG,
        height=350,
        yaxis=dict(
            title="Score",
            range=[0, 1.05]
        ),
        margin=dict(l=20, r=20, t=30, b=25),
        legend_title=""
    )

    st.plotly_chart(
        fig_auc,
        use_container_width=True
    )

    with st.expander("View exact evaluation metrics"):

        st.dataframe(
            model_results,
            use_container_width=True,
            hide_index=True
        )

    st.caption(
        "These are saved experiment results, not live retraining metrics."
    )

# ============================================================
# PAGE 3: TRANSACTION ANALYSIS
# ============================================================

elif page == "Transaction Analysis":

    st.title("Transaction Analysis")

    st.caption(
        "Evaluate individual transactions using the FraudShieldAI risk engine."
    )

    st.divider()

    # --------------------------------------------------------
    # SAMPLE SELECTION
    # --------------------------------------------------------

    legitimate_row = data[data["Class"] == 0].iloc[0]
    fraud_row = data[data["Class"] == 1].iloc[0]

    sample_choice = st.selectbox(
        "Select sample transaction",
        [
            "Legitimate transaction",
            "Fraud transaction"
        ]
    )

    if sample_choice == "Legitimate transaction":
        selected_row = legitimate_row
    else:
        selected_row = fraud_row

    st.caption(
        "Sample values come from the dataset and can be edited."
    )

    # --------------------------------------------------------
    # INPUT FORM
    # --------------------------------------------------------

    feature_columns = [
        column for column in data.columns
        if column != "Class"
    ]

    with st.form("transaction_form"):

        st.subheader("Transaction Features")

        st.caption(
            "Time and Amount are scaled automatically by the backend."
        )

        transaction = {}

        st.markdown("**Transaction Information**")

        col1, col2 = st.columns(2)

        for feature in ["Time", "Amount"]:

            if feature not in feature_columns:
                continue

            with (col1 if feature == "Time" else col2):

                transaction[feature] = st.number_input(
                    label=feature,
                    value=float(selected_row[feature]),
                    format="%.6f",
                    key=f"{sample_choice}_{feature}"
                )

        st.divider()

        st.markdown("**PCA Features**")

        pca_features = [
            feature for feature in feature_columns
            if feature not in ["Time", "Amount"]
        ]

        columns = st.columns(4)

        for index, feature in enumerate(pca_features):

            with columns[index % 4]:

                transaction[feature] = st.number_input(
                    label=feature,
                    value=float(selected_row[feature]),
                    format="%.6f",
                    key=f"{sample_choice}_{feature}"
                )

        st.divider()

        submitted = st.form_submit_button(
            "Analyze Transaction",
            type="primary",
            use_container_width=True
        )

    # --------------------------------------------------------
    # PREDICTION
    # --------------------------------------------------------

    if submitted:

        st.divider()

        with st.expander("View submitted transaction"):

            st.json(transaction)

        with st.spinner("Analyzing transaction..."):

            try:

                response = requests.post(
                    API_URL,
                    json={"transaction": transaction},
                    timeout=60
                )

                if response.status_code == 200:

                    result = response.json()

                    fraud_probability = float(
                        result["fraud_probability"]
                    )

                    fraud_probability = min(
                        max(fraud_probability, 0.0),
                        1.0
                    )

                    fraud_percentage = fraud_probability * 100

                    risk_level = result["risk_level"]
                    anomaly_result = result["anomaly_result"]
                    action = result["recommended_action"]

                    st.success(
                        "Transaction analysis completed successfully."
                    )

                    st.subheader("Prediction Summary")

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Fraud Probability",
                        f"{fraud_percentage:.4f}%"
                    )

                    col2.metric(
                        "Risk Level",
                        risk_level
                    )

                    col3.metric(
                        "Anomaly Detection",
                        anomaly_result
                    )

                    # ------------------------------------------------
                    # GAUGE
                    # ------------------------------------------------

                    st.divider()

                    st.subheader("Fraud Probability")

                    gauge_color = (
                        GREEN if fraud_probability < 0.3
                        else AMBER if fraud_probability < 0.7
                        else RED
                    )

                    fig_gauge = go.Figure(
                        go.Indicator(
                            mode="gauge+number",
                            value=fraud_percentage,
                            number={
                                "suffix": "%",
                                "font": {
                                    "size": 30,
                                    "color": NAVY
                                }
                            },
                            gauge={
                                "axis": {
                                    "range": [0, 100],
                                    "ticksuffix": "%"
                                },
                                "bar": {
                                    "color": gauge_color
                                },
                                "bgcolor": "#E9EDF3",
                                "borderwidth": 1,
                                "bordercolor": "#D6DEE8",
                                "steps": [
                                    {
                                        "range": [0, 30],
                                        "color": "#DDEFE6"
                                    },
                                    {
                                        "range": [30, 70],
                                        "color": "#F8EDDA"
                                    },
                                    {
                                        "range": [70, 100],
                                        "color": "#F5DEDE"
                                    }
                                ]
                            }
                        )
                    )

                    fig_gauge.update_layout(
                        paper_bgcolor=CHART_BG,
                        height=260,
                        margin=dict(
                            l=25,
                            r=25,
                            t=25,
                            b=15
                        )
                    )

                    st.plotly_chart(
                        fig_gauge,
                        use_container_width=True
                    )

                    # ------------------------------------------------
                    # RECOMMENDED ACTION
                    # ------------------------------------------------

                    st.divider()

                    st.subheader("Recommended Action")

                    if action == "Approve":

                        st.success(
                            "Transaction Approved"
                        )

                    elif action == "Review":

                        st.warning(
                            "Manual Review Required"
                        )

                    else:

                        st.error(
                            "Transaction Blocked"
                        )

                    # ------------------------------------------------
                    # DECISION DETAILS
                    # ------------------------------------------------

                    st.subheader("Decision Details")

                    col1, col2 = st.columns(2)

                    with col1:

                        st.markdown("**Model Prediction**")

                        st.write(result["result"])

                        st.markdown("**Prediction Label**")

                        st.write(result["prediction"])

                    with col2:

                        st.markdown("**Risk Level**")

                        st.write(risk_level)

                        st.markdown("**Anomaly Result**")

                        st.write(anomaly_result)

                    st.markdown("**Exact Fraud Probability**")

                    st.code(
                        f"{fraud_probability:.10f}"
                    )

                    # ------------------------------------------------
                    # COMPLETE API RESPONSE
                    # ------------------------------------------------

                    with st.expander("Complete API Response"):

                        st.json(result)

                else:

                    st.error(
                        f"API Error {response.status_code}: "
                        f"{response.text}"
                    )

            except requests.exceptions.ConnectionError:

                st.error(
                    "Cannot connect to the FraudShieldAI API. "
                    "Start the FastAPI server first."
                )

            except requests.exceptions.Timeout:

                st.error(
                    "The API request timed out. Please try again."
                )

            except requests.exceptions.RequestException as error:

                st.error(
                    f"Request failed: {error}"
                )

            except (KeyError, ValueError, TypeError) as error:

                st.error(
                    f"Unexpected API response: {error}"
                )

# ============================================================
# FOOTER
# ============================================================

st.markdown("""
<div class="footer">
    FraudShieldAI | Credit Card Fraud Detection
    <br>
    XGBoost · Isolation Forest · SHAP · FastAPI
</div>
""", unsafe_allow_html=True)