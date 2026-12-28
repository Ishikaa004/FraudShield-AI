
import streamlit as st
import pandas as pd
import numpy as np
import requests
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="FraudShieldAI",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# PATHS AND API CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "processed" / "analytics_sample.csv"

try:
    API_BASE_URL = st.secrets["API_BASE_URL"].rstrip("/")
except Exception:
    API_BASE_URL = "http://127.0.0.1:8000"

API_URL = f"{API_BASE_URL}/api/v1/predict"


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

    .stApp {
        background-color: #F4F6FA;
        color: #1E293B;
    }

    [data-testid="stSidebar"] {
        background-color: #172033;
    }

    [data-testid="stSidebar"] * {
        color: #E2E8F0;
    }

    .main-title {
        font-size: 27px;
        font-weight: 700;
        color: #172033;
        margin-bottom: 2px;
    }

    .subtitle {
        font-size: 13px;
        color: #64748B;
        margin-bottom: 22px;
    }

    .section-title {
        font-size: 18px;
        font-weight: 650;
        color: #1E293B;
        margin-top: 18px;
        margin-bottom: 12px;
    }

    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        padding: 15px;
        border-radius: 9px;
    }

    div[data-testid="stMetricLabel"] {
        font-size: 12px;
    }

    div[data-testid="stMetricValue"] {
        font-size: 23px;
    }

    .info-card {
        background-color: #FFFFFF;
        padding: 17px;
        border-radius: 9px;
        border: 1px solid #E2E8F0;
        margin-bottom: 12px;
    }

    .info-label {
        font-size: 12px;
        color: #64748B;
    }

    .info-value {
        font-size: 20px;
        font-weight: 650;
        color: #172033;
        margin-top: 5px;
    }

    .stButton button {
        background-color: #263D68;
        color: white;
        border: none;
        border-radius: 6px;
        padding: 8px 18px;
        font-size: 13px;
    }

    .stButton button:hover {
        background-color: #36568C;
        color: white;
    }

    h1, h2, h3 {
        color: #172033;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #E2E8F0;
        border-radius: 8px;
    }

</style>
""", unsafe_allow_html=True)


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data
def load_dataset():

    if not DATA_PATH.exists():
        return None

    return pd.read_csv(DATA_PATH)


df = load_dataset()

if df is None:
    st.error(f"Dataset not found: {DATA_PATH}")
    st.info(
        "Please create data/processed/analytics_sample.csv "
        "and push it to GitHub."
    )
    st.stop()


if "Class" not in df.columns:
    st.error("Dataset must contain a 'Class' column.")
    st.stop()


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

st.sidebar.markdown(
    """
    <div style="padding: 12px 0 22px 0;">
        <div style="font-size:21px;font-weight:700;color:#FFFFFF;">
            FraudShieldAI
        </div>
        <div style="font-size:11px;color:#94A3B8;margin-top:4px;">
            Intelligent Fraud Detection
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Analytics",
        "Transaction Analysis"
    ],
    label_visibility="visible"
)

st.sidebar.markdown("---")

st.sidebar.caption("SYSTEM INFORMATION")
st.sidebar.write("Model: XGBoost")
st.sidebar.write("Anomaly Detection: Isolation Forest")
st.sidebar.write("API: FastAPI")

st.sidebar.markdown("---")
st.sidebar.caption("FraudShieldAI | AI Risk Engine")


# ============================================================
# COMMON FUNCTIONS
# ============================================================

total_transactions = len(df)

fraud_transactions = int((df["Class"] == 1).sum())

legitimate_transactions = int((df["Class"] == 0).sum())

fraud_percentage = (
    fraud_transactions / total_transactions * 100
    if total_transactions else 0
)


def page_header(title, description):

    st.markdown(
        f'<div class="main-title">{title}</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="subtitle">{description}</div>',
        unsafe_allow_html=True
    )


def get_sample_transaction(transaction_type):

    if transaction_type == "Fraudulent":

        rows = df[df["Class"] == 1]

    else:

        rows = df[df["Class"] == 0]

    if rows.empty:
        return None

    return rows.iloc[0]


def display_prediction(result):

    prediction = result.get(
        "prediction",
        result.get("result", "Unknown")
    )

    probability = result.get(
        "fraud_probability",
        0
    )

    risk_level = result.get(
        "risk_level",
        "Unknown"
    )

    action = result.get(
        "recommended_action",
        "Not available"
    )

    anomaly = result.get(
        "anomaly_result",
        "Not available"
    )

    try:
        probability = float(probability)
    except (TypeError, ValueError):
        probability = 0.0

    st.markdown(
        '<div class="section-title">Prediction Results</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Prediction",
            str(prediction).upper()
        )

    with col2:
        st.metric(
            "Fraud Probability",
            f"{probability:.6f}"
        )

    with col3:
        st.metric(
            "Risk Level",
            str(risk_level).upper()
        )

    st.progress(
        min(max(probability, 0.0), 1.0)
    )

    col4, col5 = st.columns(2)

    with col4:
        st.markdown("**Recommended Action**")
        st.info(str(action))

    with col5:
        st.markdown("**Anomaly Detection**")
        st.info(str(anomaly))

    with st.expander("View complete API response"):
        st.json(result)


# ============================================================
# PAGE 1: OVERVIEW
# ============================================================

if page == "Overview":

    page_header(
        "Fraud Detection Overview",
        "Monitor transaction activity and fraud distribution."
    )

    # Metrics

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Total Transactions",
            f"{total_transactions:,}"
        )

    with col2:
        st.metric(
            "Legitimate Transactions",
            f"{legitimate_transactions:,}"
        )

    with col3:
        st.metric(
            "Fraudulent Transactions",
            f"{fraud_transactions:,}"
        )

    with col4:
        st.metric(
            "Fraud Percentage",
            f"{fraud_percentage:.2f}%"
        )

    st.markdown(
        '<div class="section-title">Transaction Distribution</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        distribution = pd.DataFrame({
            "Transaction Type": [
                "Legitimate",
                "Fraudulent"
            ],
            "Count": [
                legitimate_transactions,
                fraud_transactions
            ]
        })

        fig = px.pie(
            distribution,
            names="Transaction Type",
            values="Count",
            hole=0.58,
            title="Transaction Classification"
        )

        fig.update_layout(
            height=340,
            margin=dict(t=50, b=15, l=15, r=15),
            legend_title_text=""
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        fig = px.bar(
            distribution,
            x="Transaction Type",
            y="Count",
            title="Transaction Count",
            text_auto=True
        )

        fig.update_layout(
            height=340,
            margin=dict(t=50, b=15, l=15, r=15),
            xaxis_title="",
            yaxis_title="Number of Transactions"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.markdown(
        '<div class="section-title">Dataset Preview</div>',
        unsafe_allow_html=True
    )

    st.dataframe(
        df.head(10),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Dashboard statistics are calculated using the analytics sample dataset."
    )


# ============================================================
# PAGE 2: ANALYTICS
# ============================================================

elif page == "Analytics":

    page_header(
        "Transaction Analytics",
        "Explore transaction patterns and fraud characteristics."
    )

    # Amount distribution

    st.markdown(
        '<div class="section-title">Transaction Amount Distribution</div>',
        unsafe_allow_html=True
    )

    if "Amount" in df.columns:

        fig = px.histogram(
            df,
            x="Amount",
            color="Class",
            nbins=50,
            barmode="overlay",
            opacity=0.7,
            labels={
                "Class": "Transaction Class",
                "Amount": "Transaction Amount"
            },
            title="Amount Distribution by Class"
        )

        fig.update_layout(
            height=370,
            legend_title_text="Class"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # Time distribution

    st.markdown(
        '<div class="section-title">Transaction Time Analysis</div>',
        unsafe_allow_html=True
    )

    if "Time" in df.columns:

        time_df = df.copy()

        time_df["Time (Hours)"] = (
            time_df["Time"] / 3600
        )

        fig = px.histogram(
            time_df,
            x="Time (Hours)",
            color="Class",
            nbins=48,
            barmode="overlay",
            opacity=0.7,
            title="Transaction Activity Over Time"
        )

        fig.update_layout(
            height=370,
            xaxis_title="Time (Hours)",
            yaxis_title="Transaction Count",
            legend_title_text="Class"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # Amount statistics

    st.markdown(
        '<div class="section-title">Amount Statistics</div>',
        unsafe_allow_html=True
    )

    if "Amount" in df.columns:

        stats = df.groupby("Class")["Amount"].agg(
            ["count", "mean", "median", "max"]
        )

        stats.index = [
            "Legitimate" if x == 0 else "Fraudulent"
            for x in stats.index
        ]

        stats = stats.rename(columns={
            "count": "Transactions",
            "mean": "Average Amount",
            "median": "Median Amount",
            "max": "Maximum Amount"
        })

        st.dataframe(
            stats.round(2),
            use_container_width=True
        )

    # Correlation

    st.markdown(
        '<div class="section-title">Feature Correlation with Fraud</div>',
        unsafe_allow_html=True
    )

    numeric_df = df.select_dtypes(include=np.number)

    if "Class" in numeric_df.columns:

        correlations = (
            numeric_df.corr()["Class"]
            .drop("Class")
            .sort_values()
        )

        correlation_df = correlations.reset_index()

        correlation_df.columns = [
            "Feature",
            "Correlation"
        ]

        fig = px.bar(
            correlation_df,
            x="Correlation",
            y="Feature",
            orientation="h",
            title="Feature Correlation"
        )

        fig.update_layout(
            height=650,
            yaxis_title="",
            xaxis_title="Correlation with Class"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


# ============================================================
# PAGE 3: TRANSACTION ANALYSIS
# ============================================================

elif page == "Transaction Analysis":

    page_header(
        "Transaction Risk Analysis",
        "Submit transaction features to the AI-powered fraud detection engine."
    )

    st.markdown(
        '<div class="section-title">Transaction Input</div>',
        unsafe_allow_html=True
    )

    # Sample selector

    sample_type = st.selectbox(
        "Load sample transaction",
        [
            "Select a sample",
            "Legitimate",
            "Fraudulent"
        ]
    )

    sample = None

    if sample_type != "Select a sample":

        sample = get_sample_transaction(sample_type)

        if sample is not None:
            st.success(
                f"{sample_type} sample transaction loaded."
            )
        else:
            st.warning(
                f"No {sample_type.lower()} transaction found."
            )

    feature_columns = [
        col for col in df.columns
        if col != "Class"
    ]

    # Transaction form

    with st.form("transaction_form"):

        st.markdown("**Enter transaction features**")

        transaction = {}

        col1, col2, col3 = st.columns(3)

        for index, feature in enumerate(feature_columns):

            if sample is not None:

                default_value = float(sample[feature])

            else:

                default_value = 0.0

            if index % 3 == 0:
                container = col1
            elif index % 3 == 1:
                container = col2
            else:
                container = col3

            with container:

                transaction[feature] = st.number_input(
                    feature,
                    value=default_value,
                    format="%.8f",
                    key=f"feature_{feature}"
                )

        submitted = st.form_submit_button(
            "Analyze Transaction",
            use_container_width=True
        )

    # API request

    if submitted:

        st.markdown("---")

        with st.spinner(
            "Analyzing transaction using the fraud detection engine..."
        ):

            try:

                payload = {
                    "transaction": transaction
                }

                response = requests.post(
                    API_URL,
                    json=payload,
                    timeout=60
                )

                if response.status_code == 200:

                    result = response.json()

                    st.success(
                        "Transaction analysis completed."
                    )

                    display_prediction(result)

                    with st.expander(
                        "View submitted transaction features"
                    ):

                        st.dataframe(
                            pd.DataFrame(
                                transaction.items(),
                                columns=[
                                    "Feature",
                                    "Value"
                                ]
                            ),
                            use_container_width=True,
                            hide_index=True
                        )

                else:

                    st.error(
                        f"API Error: {response.status_code}"
                    )

                    st.code(response.text)

            except requests.exceptions.ConnectionError:

                st.error(
                    "Could not connect to the FraudShieldAI API. "
                    "Check that the backend is running and the API URL is correct."
                )

            except requests.exceptions.Timeout:

                st.error(
                    "The API request timed out. Please try again."
                )

            except requests.exceptions.RequestException as error:

                st.error(
                    f"Request failed: {error}"
                )

            except Exception as error:

                st.error(
                    f"Unexpected error: {error}"
                )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "FraudShieldAI | AI-Powered Credit Card Fraud Detection and Risk Assessment"
)
