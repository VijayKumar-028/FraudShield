from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# --------------------------------------------------
# 1. Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Credit Card Fraud Detector",
    page_icon="💳",
    layout="wide"
)


# --------------------------------------------------
# 2. Custom CSS
# --------------------------------------------------

st.markdown("""
<style>
    /* Page colours come from .streamlit/config.toml (dark theme) */
    .block-container {
        padding-top: 4rem;
        padding-bottom: 2rem;
    }

    .hero {
        padding: 25px;
        border-radius: 15px;
        background: linear-gradient(120deg, #172554, #1e40af);
        color: white;
        margin-bottom: 25px;
    }

    .hero h1 {
        color: white;
        margin-bottom: 5px;
    }

    .hero p {
        color: #dbeafe;
        margin-bottom: 0;
    }

    .metric-card {
        background-color: #1e293b;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #334155;
        border-left: 5px solid;
        min-height: 105px;
        margin-bottom: 8px;
    }

    .metric-label {
        color: #cbd5e1;
        font-size: 14px;
        font-weight: 600;
        margin-bottom: 12px;
    }

    .metric-value {
        color: #f8fafc;
        font-size: 30px;
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 3. Load trained ML pipeline
# --------------------------------------------------

MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "model"
    / "fraud_pipeline.joblib"
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    pipeline = load_model()

except Exception as error:
    st.error(f"Unable to load model: {error}")
    st.stop()


# --------------------------------------------------
# 4. Application header
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>💳 Credit Card Fraud Detector</h1>
    <p>
        Analyze transaction data and identify
        potentially fraudulent activity.
    </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 5. Sidebar settings
# --------------------------------------------------

st.sidebar.header("⚙️ Detection Settings")

# The form holds the slider value until the user presses Submit
with st.sidebar.form("threshold_form"):
    threshold = st.slider(
        "Fraud probability threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.01
    )

    st.form_submit_button("Submit", type="primary", width="stretch")

st.sidebar.info(
    "Transactions with a fraud probability greater "
    "than or equal to the selected threshold will be flagged."
)


# --------------------------------------------------
# 6. CSV upload
# --------------------------------------------------

st.subheader("📁 Upload Transaction Data")

st.write(
    "Upload a CSV file containing the transaction "
    "features required by the trained model."
)

uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"]
)


# --------------------------------------------------
# 7. Process uploaded CSV
# --------------------------------------------------

if uploaded_file is not None:

    try:
        data = pd.read_csv(uploaded_file)

        if data.empty:
            st.warning("The uploaded CSV is empty.")
            st.stop()

        st.success(
            f"Successfully uploaded {len(data):,} transactions."
        )

        # ------------------------------------------
        # 8. Prepare model input
        # ------------------------------------------

        features = data.drop(
            columns=["Class"],
            errors="ignore"
        )

        expected_features = getattr(
            pipeline,
            "feature_names_in_",
            None
        )

        if expected_features is not None:

            missing_features = (
                set(expected_features) - set(features.columns)
            )

            if missing_features:
                st.error(
                    "Missing required features: "
                    + ", ".join(sorted(missing_features))
                )
                st.stop()

            # Keep the same feature order used during training
            features = features[list(expected_features)]

        # ------------------------------------------
        # 9. Generate fraud predictions
        # ------------------------------------------

        fraud_class_index = list(
            pipeline.classes_
        ).index(1)

        fraud_probs = pipeline.predict_proba(
            features
        )[:, fraud_class_index]

        # ------------------------------------------
        # 10. Generate results
        # ------------------------------------------

        results = data.copy()

        results["fraud_probability"] = fraud_probs

        results["flagged"] = (
            fraud_probs >= threshold
        )

        flagged_count = int(
            results["flagged"].sum()
        )

        total_count = len(results)

        legitimate_count = (
            total_count - flagged_count
        )

        fraud_percentage = (
            flagged_count / total_count
        ) * 100

        # ------------------------------------------
        # 11. Dashboard metrics
        # ------------------------------------------

        st.divider()
        st.subheader("📊 Detection Overview")

        col1, col2, col3, col4 = st.columns(4)

        metrics = [
            (
                "Total Transactions",
                f"{total_count:,}",
                "#2563eb"
            ),
            (
                "Flagged Transactions",
                f"{flagged_count:,}",
                "#dc2626"
            ),
            (
                "Not Flagged",
                f"{legitimate_count:,}",
                "#16a34a"
            ),
            (
                "Flagged Percentage",
                f"{fraud_percentage:.2f}%",
                "#d97706"
            )
        ]

        for col, (label, value, accent) in zip(
            [col1, col2, col3, col4],
            metrics
        ):

            with col:

                st.markdown(
                    f'<div class="metric-card" style="border-left-color: {accent};">'
                    f'<div class="metric-label">{label}</div>'
                    f'<div class="metric-value">{value}</div>'
                    '</div>',
                    unsafe_allow_html=True
                )

        # ------------------------------------------
        # 12. Display transaction results
        # ------------------------------------------

        st.divider()
        st.subheader("🔍 Transaction Analysis")

        display_results = results.sort_values(
            "fraud_probability",
            ascending=False
        )

        # Sending every row to the browser is slow, especially on phones
        max_rows = 1000

        if total_count > max_rows:
            st.caption(
                f"Showing the {max_rows:,} highest-risk transactions. "
                "The download below contains all of them."
            )

        st.dataframe(
            display_results.head(max_rows),
            width="stretch",
            hide_index=True,
            column_config={

                "fraud_probability": (
                    st.column_config.ProgressColumn(
                        "Fraud Probability",
                        format="percent",
                        min_value=0,
                        max_value=1
                    )
                ),

                "flagged": (
                    st.column_config.CheckboxColumn(
                        "Flagged as Fraud"
                    )
                )
            }
        )

        # ------------------------------------------
        # 13. Download results
        # ------------------------------------------

        st.divider()
        st.subheader("📥 Export Results")

        csv_data = results.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="📥 Download Scored Transactions",
            data=csv_data,
            file_name="scored_transactions.csv",
            mime="text/csv",
            width="stretch"
        )

    except Exception as error:

        st.error(
            f"An error occurred while processing the CSV: {error}"
        )


else:

    st.info(
        "👆 Upload a transaction CSV file to begin fraud detection."
    )

    st.markdown("""
    ### How it works

    1. Upload transaction data.
    2. Select a fraud detection threshold.
    3. The trained ML pipeline generates fraud probabilities.
    4. Review potentially fraudulent transactions.
    5. Download the prediction results.
    """)
