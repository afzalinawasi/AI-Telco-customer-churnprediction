import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# ─────────────────────────────────────────────────────────────────────────────
# Page configuration and project paths
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Telco Customer Churn Classification",
    page_icon="📡",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent

BANNER_PATH = BASE_DIR / "assets" / "Telco_cust_banner.png"
PIPELINE_PATH = BASE_DIR / "artifacts" / "final_telco_churn_pipeline.pkl"
METADATA_PATH = BASE_DIR / "artifacts" / "final_telco_churn_metadata.json"
DATA_PATH = BASE_DIR / "Telco-Customer-Churn.csv"

LOCKED_THRESHOLD = 0.50

PRIMARY_BLUE = "#0B3D91"
SECONDARY_BLUE = "#1565C0"
CHURN_RED = "#D32F2F"
NAVY = "#0B1F3A"
GREY = "#6B7280"
MID_GREY = "#9CA3AF"
LIGHT_GREY = "#F3F4F6"
BORDER_GREY = "#D1D5DB"
WHITE = "#FFFFFF"
LIGHT_RED = "#FCA5A5"

RAW_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

EXPECTED_CATEGORIES = {
    "gender": ["Female", "Male"],
    "Partner": ["No", "Yes"],
    "Dependents": ["No", "Yes"],
    "PhoneService": ["No", "Yes"],
    "MultipleLines": ["No", "Yes", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "Yes", "No internet service"],
    "OnlineBackup": ["No", "Yes", "No internet service"],
    "DeviceProtection": ["No", "Yes", "No internet service"],
    "TechSupport": ["No", "Yes", "No internet service"],
    "StreamingTV": ["No", "Yes", "No internet service"],
    "StreamingMovies": ["No", "Yes", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["No", "Yes"],
    "PaymentMethod": [
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ],
}

SEGMENT_ORDER = [
    "New customer (0–12 months)",
    "Early relationship (13–24 months)",
    "Established customer (25–48 months)",
    "Long-term customer (49–72 months)",
]

TENURE_ORDER = [
    "0–12 months",
    "13–24 months",
    "25–48 months",
    "49–72 months",
]

CHARGE_ORDER = [
    "Low (≤35.50)",
    "Lower-middle (35.51–70.35)",
    "Upper-middle (70.36–89.85)",
    "High (>89.85)",
]

CONTRACT_ORDER = [
    "Month-to-month",
    "One year",
    "Two year",
]

PAYMENT_ORDER = [
    "Electronic check",
    "Mailed check",
    "Bank transfer (automatic)",
    "Credit card (automatic)",
]

FILTER_KEYS = [
    "filter_customer_segment",
    "filter_contract",
    "filter_internet_service",
    "filter_payment_method",
    "filter_senior_citizen",
    "filter_partner",
    "filter_dependents",
    "filter_paperless_billing",
    "filter_online_security",
    "filter_tech_support",
    "filter_tenure_range",
    "filter_monthly_charge_range",
]

RISK_BAND_ORDER = [
    "Lower risk (<30%)",
    "Moderate risk (30–<50%)",
    "Elevated risk (50–<70%)",
    "High risk (≥70%)",
]

RISK_BAND_COLORS = {
    "Lower risk (<30%)": PRIMARY_BLUE,
    "Moderate risk (30–<50%)": MID_GREY,
    "Elevated risk (50–<70%)": LIGHT_RED,
    "High risk (≥70%)": CHURN_RED,
}

CAMPAIGN_OBJECTIVES = [
    "High-risk customer retention",
    "Win-back and reactivation",
    "Contract conversion",
    "Automatic payment migration",
    "Support and security onboarding",
    "Early-tenure onboarding",
]

SEGMENT_DIMENSIONS = {
    "Customer lifecycle segment": "CustomerSegment",
    "Contract type": "Contract",
    "Internet service": "InternetService",
    "Payment method": "PaymentMethod",
    "Online security": "OnlineSecurity",
    "Technical support": "TechSupport",
}



# ─────────────────────────────────────────────────────────────────────────────
# Application styling
# CSS is the only custom HTML used in the application.
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(
    """
    <style>
        .stApp {
            background-color: #FFFFFF;
            color: #0B1F3A;
        }

        h1, h2, h3, h4 {
            color: #0B1F3A;
        }

        [data-testid="stTabs"] button {
            color: #0B1F3A !important;
            font-weight: 700 !important;
            font-size: 1rem !important;
        }

        [data-testid="stTabs"] button[aria-selected="true"],
        [data-testid="stTabs"] button[aria-selected="true"] p {
            color: #0B3D91 !important;
            border-bottom-color: #0B3D91 !important;
        }

        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #D1D5DB;
            border-top: 5px solid #0B3D91;
            border-radius: 12px;
            padding: 1rem 1.1rem;
            min-height: 132px;
            box-shadow: 0 4px 14px rgba(11, 31, 58, 0.07);
        }

        div[data-testid="stMetricLabel"] {
            color: #6B7280;
            font-weight: 700;
        }

        div[data-testid="stMetricValue"] {
            color: #0B3D91;
            font-weight: 800;
        }

        .stButton > button {
            background-color: #0B3D91 !important;
            border-color: #0B3D91 !important;
            color: #FFFFFF !important;
            font-weight: 800 !important;
            border-radius: 8px !important;
        }

        .stButton > button:hover,
        .stButton > button:focus,
        .stButton > button:active {
            background-color: #082E6B !important;
            border-color: #082E6B !important;
            color: #FFFFFF !important;
        }

        [data-testid="stDataFrame"] {
            border: 1px solid #D1D5DB;
            border-radius: 10px;
            overflow: hidden;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────────────────────────────────────
# Artifact and dataset loading
# ─────────────────────────────────────────────────────────────────────────────

def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(
            f"{label} was not found at: {path.relative_to(BASE_DIR)}"
        )


@st.cache_resource(show_spinner=False)
def load_pipeline(path: Path) -> Pipeline:
    require_file(path, "Model pipeline")

    try:
        pipeline = joblib.load(path)
    except Exception as exc:
        raise RuntimeError(
            "The saved pipeline could not be loaded. "
            "Recreate it from the validated notebook."
        ) from exc

    if not isinstance(pipeline, Pipeline):
        raise TypeError(
            "The saved model artifact is not a scikit-learn Pipeline."
        )

    if "preprocessor" not in pipeline.named_steps:
        raise ValueError(
            "The pipeline is missing the named step 'preprocessor'."
        )

    if "model" not in pipeline.named_steps:
        raise ValueError(
            "The pipeline is missing the named step 'model'."
        )

    if not isinstance(
        pipeline.named_steps["model"],
        LogisticRegression,
    ):
        raise TypeError(
            "The saved final classifier is not Logistic Regression."
        )

    if not hasattr(pipeline, "predict_proba"):
        raise AttributeError(
            "The saved pipeline does not support probability prediction."
        )

    return pipeline


@st.cache_data(show_spinner=False)
def load_metadata(path: Path) -> dict[str, Any]:
    require_file(path, "Model metadata")

    try:
        with path.open("r", encoding="utf-8") as metadata_file:
            metadata = json.load(metadata_file)
    except Exception as exc:
        raise RuntimeError(
            "The model metadata JSON could not be loaded."
        ) from exc

    if not isinstance(metadata, dict):
        raise TypeError(
            "The model metadata must be a JSON object."
        )

    selected_model = metadata.get("selected_model")
    probability_threshold = metadata.get("probability_threshold")

    if (
        selected_model is not None
        and selected_model != "Logistic Regression"
    ):
        raise ValueError(
            "The metadata does not identify Logistic Regression "
            "as the selected classifier."
        )

    if probability_threshold is not None:
        try:
            threshold_value = float(probability_threshold)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "The probability threshold in metadata is not numeric."
            ) from exc

        if not np.isclose(
            threshold_value,
            LOCKED_THRESHOLD,
        ):
            raise ValueError(
                "The metadata threshold does not match the locked value of 0.50."
            )

    return metadata


@st.cache_data(show_spinner=False)
def load_raw_dataset(path: Path) -> pd.DataFrame:
    require_file(path, "Raw Telco dataset")

    try:
        dataframe = pd.read_csv(path)
    except Exception as exc:
        raise RuntimeError(
            "The raw Telco dataset could not be read."
        ) from exc

    required_columns = [
        "customerID",
        "gender",
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "tenure",
        "PhoneService",
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
        "MonthlyCharges",
        "TotalCharges",
        "Churn",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            "The raw dataset is missing required columns: "
            + ", ".join(missing_columns)
        )

    if dataframe.empty:
        raise ValueError(
            "The raw Telco dataset is empty."
        )

    return dataframe


def prepare_dashboard_data(
    raw_dataframe: pd.DataFrame,
) -> pd.DataFrame:
    dataframe = raw_dataframe.copy()

    dataframe["ChurnFlag"] = dataframe["Churn"].map(
        {"No": 0, "Yes": 1}
    )

    if dataframe["ChurnFlag"].isna().any():
        raise ValueError(
            "Unexpected values were found in the Churn column."
        )

    dataframe["ChurnFlag"] = (
        dataframe["ChurnFlag"].astype("int64")
    )

    dataframe["CustomerSegment"] = pd.cut(
        dataframe["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=SEGMENT_ORDER,
        include_lowest=True,
    ).astype("string")

    dataframe["TenureBand"] = pd.cut(
        dataframe["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=TENURE_ORDER,
        include_lowest=True,
    ).astype("string")

    dataframe["MonthlyChargeBand"] = pd.cut(
        dataframe["MonthlyCharges"],
        bins=[
            -np.inf,
            35.50,
            70.35,
            89.85,
            np.inf,
        ],
        labels=CHARGE_ORDER,
        include_lowest=True,
    ).astype("string")

    dataframe["SeniorCitizenLabel"] = (
        dataframe["SeniorCitizen"].map(
            {0: "No", 1: "Yes"}
        )
    )

    if dataframe["CustomerSegment"].isna().any():
        raise ValueError(
            "Some tenure values fall outside the expected 0–72 month range."
        )

    return dataframe


# ─────────────────────────────────────────────────────────────────────────────
# Portfolio scoring, risk bands, and model explanations
# ─────────────────────────────────────────────────────────────────────────────

def prepare_portfolio_model_inputs(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    model_inputs = dataframe[RAW_FEATURES].copy()

    model_inputs["TotalCharges"] = pd.to_numeric(
        model_inputs["TotalCharges"],
        errors="coerce",
    )

    invalid_total_charges = (
        model_inputs["TotalCharges"].isna()
        & ~model_inputs["tenure"].eq(0)
    )

    if invalid_total_charges.any():
        raise ValueError(
            "TotalCharges contains non-numeric values outside the "
            "validated tenure-zero records."
        )

    model_inputs.loc[
        model_inputs["TotalCharges"].isna()
        & model_inputs["tenure"].eq(0),
        "TotalCharges",
    ] = 0.0

    model_inputs["SeniorCitizen"] = pd.to_numeric(
        model_inputs["SeniorCitizen"],
        errors="raise",
    ).astype("int64")

    model_inputs["tenure"] = pd.to_numeric(
        model_inputs["tenure"],
        errors="raise",
    ).astype("int64")

    model_inputs["MonthlyCharges"] = pd.to_numeric(
        model_inputs["MonthlyCharges"],
        errors="raise",
    ).astype("float64")

    model_inputs["TotalCharges"] = model_inputs[
        "TotalCharges"
    ].astype("float64")

    if model_inputs.isna().any().any():
        raise ValueError(
            "Portfolio scoring inputs contain missing values."
        )

    return model_inputs


def assign_risk_bands(
    probabilities: pd.Series | np.ndarray,
) -> pd.Series:
    probability_series = pd.Series(
        probabilities,
        dtype="float64",
    )

    return pd.cut(
        probability_series,
        bins=[
            -np.inf,
            0.30,
            0.50,
            0.70,
            np.inf,
        ],
        labels=RISK_BAND_ORDER,
        right=False,
    ).astype("string")


@st.cache_data(show_spinner=False)
def score_customer_portfolio(
    dataframe: pd.DataFrame,
    _pipeline: Pipeline,
) -> pd.DataFrame:
    model_inputs = prepare_portfolio_model_inputs(
        dataframe
    )

    try:
        probabilities = _pipeline.predict_proba(
            model_inputs
        )[:, 1]
    except Exception as exc:
        raise RuntimeError(
            "The saved pipeline could not score the customer portfolio."
        ) from exc

    if (
        len(probabilities) != len(dataframe)
        or not np.isfinite(probabilities).all()
    ):
        raise ValueError(
            "Portfolio scoring returned invalid probabilities."
        )

    scored_dataframe = dataframe.copy()

    scored_dataframe["ChurnProbability"] = (
        np.asarray(
            probabilities,
            dtype="float64",
        )
    )

    scored_dataframe["RiskBand"] = assign_risk_bands(
        scored_dataframe["ChurnProbability"]
    )

    scored_dataframe["PredictedClass"] = np.where(
        scored_dataframe["ChurnProbability"]
        >= LOCKED_THRESHOLD,
        "Churn",
        "No churn",
    )

    return scored_dataframe


def transformed_feature_label(
    transformed_feature_name: str,
) -> str:
    clean_name = transformed_feature_name.split(
        "__",
        1,
    )[-1]

    for raw_feature in sorted(
        RAW_FEATURES,
        key=len,
        reverse=True,
    ):
        display_name = raw_feature_display_name(
            raw_feature
        )

        if clean_name == raw_feature:
            return display_name

        prefix = f"{raw_feature}_"

        if clean_name.startswith(prefix):
            category = clean_name[len(prefix):]
            return f"{display_name}: {category}"

    return clean_name.replace("_", " ")


def calculate_local_model_contributions(
    pipeline: Pipeline,
    input_dataframe: pd.DataFrame,
) -> pd.DataFrame:
    preprocessor = pipeline.named_steps[
        "preprocessor"
    ]
    model = pipeline.named_steps["model"]

    transformed_values = preprocessor.transform(
        input_dataframe
    )

    if hasattr(transformed_values, "toarray"):
        transformed_values = (
            transformed_values.toarray()
        )

    transformed_array = np.asarray(
        transformed_values,
        dtype="float64",
    )

    feature_names = np.asarray(
        preprocessor.get_feature_names_out(),
        dtype=str,
    )

    coefficients = np.asarray(
        model.coef_,
        dtype="float64",
    ).reshape(-1)

    if (
        transformed_array.shape != (
            1,
            len(coefficients),
        )
        or len(feature_names)
        != len(coefficients)
    ):
        raise ValueError(
            "The transformed customer inputs do not align "
            "with the fitted Logistic Regression coefficients."
        )

    contributions = (
        transformed_array[0]
        * coefficients
    )

    contribution_table = pd.DataFrame(
        {
            "Signal": [
                transformed_feature_label(name)
                for name in feature_names
            ],
            "Contribution": contributions,
        }
    )

    contribution_table["AbsoluteContribution"] = (
        contribution_table["Contribution"].abs()
    )

    contribution_table = contribution_table.loc[
        contribution_table["AbsoluteContribution"]
        > 1e-12
    ].copy()

    return contribution_table


def build_prediction_summary(
    input_dataframe: pd.DataFrame,
    churn_probability: float,
    retention_probability: float,
    predicted_label: str,
    recommendations: list[str],
) -> pd.DataFrame:
    summary = input_dataframe.copy()

    summary["PredictedClass"] = predicted_label
    summary["ChurnProbability"] = churn_probability
    summary["RetentionProbability"] = (
        retention_probability
    )
    summary["RiskBand"] = risk_label(
        churn_probability
    )
    summary["ProbabilityThreshold"] = (
        LOCKED_THRESHOLD
    )
    summary["RecommendedActions"] = " | ".join(
        recommendations
    )

    return summary

# ─────────────────────────────────────────────────────────────────────────────
# Fitted category extraction and prediction inputs
# ─────────────────────────────────────────────────────────────────────────────

def extract_encoder_categories(
    pipeline: Pipeline,
) -> dict[str, list[str]]:
    preprocessor = pipeline.named_steps["preprocessor"]
    category_map: dict[str, list[str]] = {}

    if not hasattr(preprocessor, "transformers_"):
        return category_map

    for transformer_name, transformer, columns in (
        preprocessor.transformers_
    ):
        if (
            transformer_name == "remainder"
            or transformer == "drop"
        ):
            continue

        encoder = None

        if isinstance(transformer, OneHotEncoder):
            encoder = transformer

        elif isinstance(transformer, Pipeline):
            for _, step in transformer.steps:
                if isinstance(step, OneHotEncoder):
                    encoder = step
                    break

        if (
            encoder is None
            or not hasattr(encoder, "categories_")
        ):
            continue

        column_names = list(columns)

        if len(column_names) != len(
            encoder.categories_
        ):
            raise ValueError(
                "The fitted encoder categories do not match "
                "their input columns."
            )

        for column_name, categories in zip(
            column_names,
            encoder.categories_,
        ):
            category_map[str(column_name)] = [
                str(category)
                for category in categories.tolist()
            ]

    return category_map


def get_category_options(
    category_map: dict[str, list[str]],
    feature: str,
) -> list[str]:
    fitted_options = category_map.get(feature)

    if fitted_options:
        return fitted_options

    fallback_options = EXPECTED_CATEGORIES.get(feature)

    if fallback_options is None:
        raise ValueError(
            f"No category options are available for {feature}."
        )

    return fallback_options


def selectbox_value(
    label: str,
    options: list[str],
    preferred_value: str,
    key: str,
    help_text: str,
    disabled: bool = False,
) -> str:
    if not options:
        raise ValueError(
            f"No selectable values are available for {label}."
        )

    default_index = (
        options.index(preferred_value)
        if preferred_value in options
        else 0
    )

    return st.selectbox(
        label,
        options=options,
        index=default_index,
        key=key,
        help=help_text,
        disabled=disabled,
    )


def build_customer_input(
    category_map: dict[str, list[str]],
) -> pd.DataFrame:
    st.subheader("Customer details")
    st.caption(
        "Enter the customer's current profile, account, "
        "service, and billing information."
    )

    with st.container(border=True):
        st.markdown("### Customer profile")
        column_1, column_2, column_3, column_4 = st.columns(4)

        with column_1:
            gender = selectbox_value(
                "Gender",
                get_category_options(
                    category_map,
                    "gender",
                ),
                "Female",
                "prediction_gender",
                "Customer gender recorded in the account.",
            )

        with column_2:
            senior_citizen = st.selectbox(
                "Senior citizen",
                options=[0, 1],
                index=0,
                format_func=lambda value: (
                    "No" if value == 0 else "Yes"
                ),
                key="prediction_senior_citizen",
                help="Stored as 0 for No and 1 for Yes.",
            )

        with column_3:
            partner = selectbox_value(
                "Partner",
                get_category_options(
                    category_map,
                    "Partner",
                ),
                "No",
                "prediction_partner",
                "Whether the customer has a partner.",
            )

        with column_4:
            dependents = selectbox_value(
                "Dependents",
                get_category_options(
                    category_map,
                    "Dependents",
                ),
                "No",
                "prediction_dependents",
                "Whether the customer has dependents.",
            )

    with st.container(border=True):
        st.markdown("### Account and contract")
        column_1, column_2, column_3, column_4 = st.columns(4)

        with column_1:
            tenure = st.number_input(
                "Tenure in months",
                min_value=0,
                max_value=72,
                value=12,
                step=1,
                key="prediction_tenure",
            )

        with column_2:
            contract = selectbox_value(
                "Contract",
                get_category_options(
                    category_map,
                    "Contract",
                ),
                "Month-to-month",
                "prediction_contract",
                "Current contract term.",
            )

        with column_3:
            paperless_billing = selectbox_value(
                "Paperless billing",
                get_category_options(
                    category_map,
                    "PaperlessBilling",
                ),
                "Yes",
                "prediction_paperless_billing",
                "Whether paperless billing is enabled.",
            )

        with column_4:
            payment_method = selectbox_value(
                "Payment method",
                get_category_options(
                    category_map,
                    "PaymentMethod",
                ),
                "Electronic check",
                "prediction_payment_method",
                "Current payment method.",
            )

    with st.container(border=True):
        st.markdown("### Phone and internet services")
        column_1, column_2, column_3 = st.columns(3)

        with column_1:
            phone_service = selectbox_value(
                "Phone service",
                get_category_options(
                    category_map,
                    "PhoneService",
                ),
                "Yes",
                "prediction_phone_service",
                "Whether phone service is active.",
            )

        multiple_line_options = get_category_options(
            category_map,
            "MultipleLines",
        )

        if (
            phone_service == "No"
            and "No phone service" in multiple_line_options
        ):
            multiple_line_options = ["No phone service"]
            multiple_lines_disabled = True
        else:
            multiple_line_options = [
                value
                for value in multiple_line_options
                if value != "No phone service"
            ]
            multiple_lines_disabled = False

        with column_2:
            multiple_lines = selectbox_value(
                "Multiple lines",
                multiple_line_options,
                "No",
                "prediction_multiple_lines",
                "Whether multiple phone lines are active.",
                disabled=multiple_lines_disabled,
            )

        with column_3:
            internet_service = selectbox_value(
                "Internet service",
                get_category_options(
                    category_map,
                    "InternetService",
                ),
                "Fiber optic",
                "prediction_internet_service",
                "Current internet-service type.",
            )

        service_features = [
            ("OnlineSecurity", "Online security"),
            ("OnlineBackup", "Online backup"),
            ("DeviceProtection", "Device protection"),
            ("TechSupport", "Technical support"),
            ("StreamingTV", "Streaming TV"),
            ("StreamingMovies", "Streaming movies"),
        ]

        service_values: dict[str, str] = {}
        service_columns = st.columns(3)

        for index, (feature, label) in enumerate(
            service_features
        ):
            options = get_category_options(
                category_map,
                feature,
            )

            if (
                internet_service == "No"
                and "No internet service" in options
            ):
                options = ["No internet service"]
                service_disabled = True
            else:
                options = [
                    value
                    for value in options
                    if value != "No internet service"
                ]
                service_disabled = False

            with service_columns[index % 3]:
                service_values[feature] = selectbox_value(
                    label,
                    options,
                    "No",
                    f"prediction_{feature}",
                    f"Whether {label.lower()} is active.",
                    disabled=service_disabled,
                )

    with st.container(border=True):
        st.markdown("### Billing and charges")
        column_1, column_2 = st.columns(2)

        with column_1:
            monthly_charges = st.number_input(
                "Monthly charges",
                min_value=0.0,
                value=70.0,
                step=0.05,
                format="%.2f",
                key="prediction_monthly_charges",
            )

        with column_2:
            total_charges = st.number_input(
                "Total charges",
                min_value=0.0,
                value=840.0,
                step=0.05,
                format="%.2f",
                key="prediction_total_charges",
                help=(
                    "Cumulative charges remain a separate input "
                    "and are not calculated automatically."
                ),
            )

    input_record = {
        "gender": gender,
        "SeniorCitizen": int(senior_citizen),
        "Partner": partner,
        "Dependents": dependents,
        "tenure": int(tenure),
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": service_values["OnlineSecurity"],
        "OnlineBackup": service_values["OnlineBackup"],
        "DeviceProtection": service_values["DeviceProtection"],
        "TechSupport": service_values["TechSupport"],
        "StreamingTV": service_values["StreamingTV"],
        "StreamingMovies": service_values["StreamingMovies"],
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": float(monthly_charges),
        "TotalCharges": float(total_charges),
    }

    input_dataframe = pd.DataFrame(
        [input_record],
        columns=RAW_FEATURES,
    )

    input_dataframe["SeniorCitizen"] = (
        input_dataframe["SeniorCitizen"].astype("int64")
    )
    input_dataframe["tenure"] = (
        input_dataframe["tenure"].astype("int64")
    )
    input_dataframe["MonthlyCharges"] = (
        input_dataframe["MonthlyCharges"].astype("float64")
    )
    input_dataframe["TotalCharges"] = (
        input_dataframe["TotalCharges"].astype("float64")
    )

    return input_dataframe


def predict_customer(
    pipeline: Pipeline,
    input_dataframe: pd.DataFrame,
) -> tuple[int, float, float]:
    if input_dataframe.columns.tolist() != RAW_FEATURES:
        raise ValueError(
            "The prediction input columns do not match the trained pipeline."
        )

    if input_dataframe.shape != (1, len(RAW_FEATURES)):
        raise ValueError(
            "Prediction requires exactly one customer record."
        )

    if input_dataframe.isna().any().any():
        raise ValueError(
            "The prediction input contains a missing value."
        )

    try:
        probabilities = pipeline.predict_proba(
            input_dataframe
        )
    except Exception as exc:
        raise RuntimeError(
            "Prediction failed because the entered values "
            "are incompatible with the saved pipeline."
        ) from exc

    if probabilities.shape != (1, 2):
        raise ValueError(
            "The model returned an unexpected probability array."
        )

    churn_probability = float(probabilities[0, 1])

    if not np.isfinite(churn_probability):
        raise ValueError(
            "The model returned an invalid churn probability."
        )

    predicted_class = int(
        churn_probability >= LOCKED_THRESHOLD
    )
    retention_probability = 1.0 - churn_probability

    return (
        predicted_class,
        churn_probability,
        retention_probability,
    )


def risk_label(
    churn_probability: float,
) -> str:
    if churn_probability < 0.30:
        return "Lower churn risk"

    if churn_probability < 0.50:
        return "Moderate churn risk"

    if churn_probability < 0.70:
        return "Elevated churn risk"

    return "High churn risk"


def build_retention_recommendations(
    input_dataframe: pd.DataFrame,
    churn_probability: float,
) -> list[str]:
    customer = input_dataframe.iloc[0]
    recommendations: list[tuple[int, str]] = []

    if churn_probability >= 0.70:
        recommendations.append(
            (
                100,
                "Prioritise this customer for prompt human "
                "review and retention outreach.",
            )
        )

    if customer["Contract"] == "Month-to-month":
        recommendations.append(
            (
                90,
                "Offer a value-based incentive to move to "
                "a one-year or two-year contract.",
            )
        )

    if int(customer["tenure"]) <= 10:
        recommendations.append(
            (
                85,
                "Provide early-life onboarding, a service "
                "check-in, and proactive support.",
            )
        )

    if customer["TechSupport"] == "No":
        recommendations.append(
            (
                80,
                "Offer technical-support onboarding or "
                "a limited support trial.",
            )
        )

    if customer["OnlineSecurity"] == "No":
        recommendations.append(
            (
                75,
                "Offer an online-security bundle or trial "
                "relevant to the customer's service plan.",
            )
        )

    if customer["PaymentMethod"] == "Electronic check":
        recommendations.append(
            (
                70,
                "Explain available automatic payment options "
                "and support migration when suitable.",
            )
        )

    if (
        customer["InternetService"] == "Fiber optic"
        and float(customer["MonthlyCharges"]) >= 79.65
    ):
        recommendations.append(
            (
                65,
                "Review fibre-optic pricing, service quality, "
                "and perceived value before offering a generic discount.",
            )
        )

    if churn_probability < LOCKED_THRESHOLD:
        recommendations.append(
            (
                20,
                "Use regular engagement and service-quality "
                "monitoring rather than an aggressive offer.",
            )
        )

    ordered_recommendations = [
        recommendation
        for _, recommendation in sorted(
            recommendations,
            key=lambda item: item[0],
            reverse=True,
        )
    ]

    return list(
        dict.fromkeys(ordered_recommendations)
    )[:4]


def render_prediction_tab(
    pipeline: Pipeline,
    category_map: dict[str, list[str]],
) -> None:
    st.info(
        (
            "How this tab works: The sidebar Campaign filters do not affect "
            "this individual customer prediction or the Scenario analysis. "
            "Those filters apply only to the Churn dashboard, Campaign "
            "targeting, and Raw data tabs. Enter one customer's details below. "
            "Scenario analysis then compares that same customer with selected "
            "account or service changes while keeping all other inputs unchanged."
        ),
        icon="ℹ️",
    )

    input_dataframe = build_customer_input(
        category_map
    )

    st.subheader("Input preview")
    st.caption(
        "The preview shows the exact 19 raw predictor "
        "columns sent to the saved pipeline."
    )

    st.dataframe(
        input_dataframe,
        width="stretch",
        hide_index=True,
    )

    predict_clicked = st.button(
        "Predict churn",
        width="stretch",
        type="primary",
        key="predict_customer_churn",
    )

    if predict_clicked:
        try:
            (
                predicted_class,
                churn_probability,
                retention_probability,
            ) = predict_customer(
                pipeline,
                input_dataframe,
            )
        except Exception as exc:
            st.error(
                f"Prediction could not be completed: {exc}"
            )
            return

        st.session_state[
            "last_prediction_input"
        ] = input_dataframe.to_dict(
            orient="records"
        )[0]

        st.session_state[
            "last_prediction_result"
        ] = {
            "predicted_class": predicted_class,
            "churn_probability": (
                churn_probability
            ),
            "retention_probability": (
                retention_probability
            ),
        }

        st.session_state[
            "prediction_version"
        ] = (
            st.session_state.get(
                "prediction_version",
                0,
            )
            + 1
        )

    stored_input = st.session_state.get(
        "last_prediction_input"
    )
    stored_result = st.session_state.get(
        "last_prediction_result"
    )

    if (
        stored_input is None
        or stored_result is None
    ):
        return

    current_input_record = input_dataframe.to_dict(
        orient="records"
    )[0]

    if current_input_record != stored_input:
        st.info(
            "The customer inputs have changed. "
            "Select Predict churn to refresh the result.",
            icon="ℹ️",
        )
        return

    predicted_class = int(
        stored_result["predicted_class"]
    )
    churn_probability = float(
        stored_result["churn_probability"]
    )
    retention_probability = float(
        stored_result["retention_probability"]
    )

    predicted_label = (
        "Churn"
        if predicted_class == 1
        else "No churn"
    )

    with st.container(border=True):
        if predicted_class == 1:
            st.error(
                f"Predicted class: {predicted_label}"
            )
        else:
            st.info(
                f"Predicted class: {predicted_label}"
            )

        probability_column_1, probability_column_2 = (
            st.columns(2)
        )

        probability_column_1.metric(
            "Churn probability",
            f"{churn_probability * 100:.2f}%",
        )

        probability_column_2.metric(
            "Retention probability",
            f"{retention_probability * 100:.2f}%",
        )

        st.write(
            f"**Locked probability threshold:** "
            f"{LOCKED_THRESHOLD:.2f}"
        )

        st.write(
            f"**Risk interpretation:** "
            f"{risk_label(churn_probability)}"
        )

        st.caption(
            "The Churn/No churn result is determined "
            "using the locked 0.50 threshold."
        )

    st.subheader(
        "Recommended retention actions"
    )

    recommendations = (
        build_retention_recommendations(
            input_dataframe,
            churn_probability,
        )
    )

    for index, recommendation in enumerate(
        recommendations,
        start=1,
    ):
        with st.container(border=True):
            st.write(
                f"**{index}. {recommendation}**"
            )

    st.caption(
        "Recommendations use the entered customer "
        "characteristics and validated associations. "
        "They do not guarantee retention."
    )

    st.subheader(
        "Customer-specific risk signals"
    )

    st.info(
        (
            "How to interpret these signals: Each contribution is calculated "
            "from the customer's transformed feature value and the corresponding "
            "fitted Logistic Regression coefficient. The displayed values are "
            "contributions to the model's log-odds score—not percentages, "
            "probability changes, or percentage-point changes. Positive values "
            "push the model towards a higher churn estimate, while negative values "
            "push it towards a lower churn estimate. These are model associations, "
            "not evidence that a customer characteristic causes churn."
        ),
        icon="ℹ️",
    )

    try:
        contribution_table = (
            calculate_local_model_contributions(
                pipeline,
                input_dataframe,
            )
        )
    except Exception as exc:
        st.warning(
            "Customer-specific model signals could "
            f"not be displayed: {exc}"
        )
    else:
        higher_risk_signals = (
            contribution_table.loc[
                contribution_table[
                    "Contribution"
                ]
                > 0
            ]
            .nlargest(
                5,
                "Contribution",
            )
            [
                [
                    "Signal",
                    "Contribution",
                ]
            ]
            .copy()
        )

        lower_risk_signals = (
            contribution_table.loc[
                contribution_table[
                    "Contribution"
                ]
                < 0
            ]
            .nsmallest(
                5,
                "Contribution",
            )
            [
                [
                    "Signal",
                    "Contribution",
                ]
            ]
            .copy()
        )

        signal_column_1, signal_column_2 = (
            st.columns(2)
        )

        with signal_column_1:
            st.markdown(
                "#### Signals associated with higher risk"
            )

            if higher_risk_signals.empty:
                st.caption(
                    "No positive active contribution "
                    "was available for this input."
                )
            else:
                higher_display = (
                    higher_risk_signals.copy()
                )
                higher_display[
                    "Contribution"
                ] = higher_display[
                    "Contribution"
                ].round(4)

                st.dataframe(
                    higher_display,
                    width="stretch",
                    hide_index=True,
                )

        with signal_column_2:
            st.markdown(
                "#### Signals associated with lower risk"
            )

            if lower_risk_signals.empty:
                st.caption(
                    "No negative active contribution "
                    "was available for this input."
                )
            else:
                lower_display = (
                    lower_risk_signals.copy()
                )
                lower_display[
                    "Contribution"
                ] = lower_display[
                    "Contribution"
                ].round(4)

                st.dataframe(
                    lower_display,
                    width="stretch",
                    hide_index=True,
                )

    st.subheader(
        "Scenario analysis"
    )

    st.caption(
        "Test selected account or service changes and "
        "compare the model-estimated probability. "
        "This is not a causal forecast and does not "
        "change the locked classification threshold."
    )

    st.info(
        (
            "How to interpret the result: Change one or more scenario fields, "
            "then click Run scenario. The current churn probability represents "
            "the customer details entered above, while the scenario churn "
            "probability represents the same customer after only the selected "
            "scenario fields are changed. A negative estimated change means "
            "the model estimates lower churn risk; a positive change means "
            "higher churn risk. The change is shown in percentage points. "
            "For example, a reduction from 61.35% to 46.00% equals "
            "-15.35 percentage points, not a 15.35% relative reduction. "
            "The locked 0.50 classification threshold remains unchanged."
        ),
        icon="ℹ️",
    )

    prediction_version = int(
        st.session_state.get(
            "prediction_version",
            0,
        )
    )

    scenario_contract_options = (
        get_category_options(
            category_map,
            "Contract",
        )
    )

    scenario_payment_options = (
        get_category_options(
            category_map,
            "PaymentMethod",
        )
    )

    if (
        input_dataframe.at[
            0,
            "InternetService",
        ]
        == "No"
    ):
        scenario_security_options = [
            "No internet service"
        ]
        scenario_support_options = [
            "No internet service"
        ]
    else:
        scenario_security_options = [
            value
            for value in get_category_options(
                category_map,
                "OnlineSecurity",
            )
            if value != "No internet service"
        ]

        scenario_support_options = [
            value
            for value in get_category_options(
                category_map,
                "TechSupport",
            )
            if value != "No internet service"
        ]

    with st.form(
        key=(
            "scenario_analysis_form_"
            f"{prediction_version}"
        )
    ):
        scenario_column_1, scenario_column_2 = (
            st.columns(2)
        )

        with scenario_column_1:
            scenario_contract = st.selectbox(
                "Scenario contract",
                options=scenario_contract_options,
                index=scenario_contract_options.index(
                    input_dataframe.at[
                        0,
                        "Contract",
                    ]
                ),
            )

            scenario_online_security = (
                st.selectbox(
                    "Scenario online security",
                    options=(
                        scenario_security_options
                    ),
                    index=(
                        scenario_security_options.index(
                            input_dataframe.at[
                                0,
                                "OnlineSecurity",
                            ]
                        )
                    ),
                )
            )

        with scenario_column_2:
            scenario_payment_method = (
                st.selectbox(
                    "Scenario payment method",
                    options=(
                        scenario_payment_options
                    ),
                    index=(
                        scenario_payment_options.index(
                            input_dataframe.at[
                                0,
                                "PaymentMethod",
                            ]
                        )
                    ),
                )
            )

            scenario_tech_support = (
                st.selectbox(
                    "Scenario technical support",
                    options=(
                        scenario_support_options
                    ),
                    index=(
                        scenario_support_options.index(
                            input_dataframe.at[
                                0,
                                "TechSupport",
                            ]
                        )
                    ),
                )
            )

        scenario_submitted = (
            st.form_submit_button(
                "Run scenario",
                type="primary",
                width="stretch",
            )
        )

    if scenario_submitted:
        scenario_dataframe = (
            input_dataframe.copy()
        )

        scenario_dataframe.loc[
            0,
            "Contract",
        ] = scenario_contract

        scenario_dataframe.loc[
            0,
            "PaymentMethod",
        ] = scenario_payment_method

        scenario_dataframe.loc[
            0,
            "OnlineSecurity",
        ] = scenario_online_security

        scenario_dataframe.loc[
            0,
            "TechSupport",
        ] = scenario_tech_support

        try:
            (
                scenario_class,
                scenario_probability,
                scenario_retention_probability,
            ) = predict_customer(
                pipeline,
                scenario_dataframe,
            )
        except Exception as exc:
            st.error(
                f"Scenario analysis could not be completed: {exc}"
            )
        else:
            probability_change = (
                scenario_probability
                - churn_probability
            )

            scenario_metric_1, scenario_metric_2, scenario_metric_3 = (
                st.columns(3)
            )

            scenario_metric_1.metric(
                "Current churn probability",
                f"{churn_probability * 100:.2f}%",
            )

            scenario_metric_2.metric(
                "Scenario churn probability",
                f"{scenario_probability * 100:.2f}%",
            )

            scenario_metric_3.metric(
                "Estimated change",
                (
                    f"{probability_change * 100:+.2f} "
                    "percentage points"
                ),
            )

            scenario_comparison = pd.DataFrame(
                {
                    "Measure": [
                        "Predicted class",
                        "Risk interpretation",
                        "Contract",
                        "Payment method",
                        "Online security",
                        "Technical support",
                    ],
                    "Current": [
                        predicted_label,
                        risk_label(
                            churn_probability
                        ),
                        input_dataframe.at[
                            0,
                            "Contract",
                        ],
                        input_dataframe.at[
                            0,
                            "PaymentMethod",
                        ],
                        input_dataframe.at[
                            0,
                            "OnlineSecurity",
                        ],
                        input_dataframe.at[
                            0,
                            "TechSupport",
                        ],
                    ],
                    "Scenario": [
                        (
                            "Churn"
                            if scenario_class == 1
                            else "No churn"
                        ),
                        risk_label(
                            scenario_probability
                        ),
                        scenario_contract,
                        scenario_payment_method,
                        scenario_online_security,
                        scenario_tech_support,
                    ],
                }
            )

            st.dataframe(
                scenario_comparison,
                width="stretch",
                hide_index=True,
            )

            st.caption(
                "The scenario changes only the selected "
                "fields. All other customer inputs remain "
                "unchanged. The estimated difference is a "
                "model response, not evidence that the "
                "intervention will cause that outcome."
            )

            scenario_download = (
                scenario_comparison.copy()
            )
            scenario_download[
                "CurrentChurnProbability"
            ] = churn_probability
            scenario_download[
                "ScenarioChurnProbability"
            ] = scenario_probability
            scenario_download[
                "ProbabilityPointChange"
            ] = probability_change

            st.download_button(
                "Download scenario comparison",
                data=scenario_download.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name=(
                    "customer_churn_scenario.csv"
                ),
                mime="text/csv",
                width="stretch",
                key=(
                    "download_scenario_"
                    f"{prediction_version}"
                ),
            )

    prediction_summary = (
        build_prediction_summary(
            input_dataframe,
            churn_probability,
            retention_probability,
            predicted_label,
            recommendations,
        )
    )

    st.download_button(
        "Download prediction summary",
        data=prediction_summary.to_csv(
            index=False
        ).encode("utf-8"),
        file_name=(
            "telco_customer_prediction_summary.csv"
        ),
        mime="text/csv",
        width="stretch",
        key=(
            "download_prediction_summary_"
            f"{prediction_version}"
        ),
    )

# ─────────────────────────────────────────────────────────────────────────────
# Interactive campaign filters
# ─────────────────────────────────────────────────────────────────────────────

def reset_campaign_filters() -> None:
    for key in FILTER_KEYS:
        st.session_state.pop(key, None)


def ordered_values(
    series: pd.Series,
    preferred_order: list[str] | None = None,
) -> list[str]:
    available_values = [
        str(value)
        for value in series.dropna().unique().tolist()
    ]

    if preferred_order is None:
        return sorted(available_values)

    ordered = [
        value
        for value in preferred_order
        if value in available_values
    ]

    remaining = sorted(
        value
        for value in available_values
        if value not in ordered
    )

    return ordered + remaining


def render_campaign_filters(
    dataframe: pd.DataFrame,
) -> dict[str, Any]:
    st.sidebar.markdown(
        "## Campaign filters"
    )

    st.sidebar.caption(
        "These filters update the Churn dashboard, "
        "Campaign targeting, and Raw data tabs."
    )

    st.sidebar.button(
        "Reset filters",
        on_click=reset_campaign_filters,
        width="stretch",
        key="reset_all_campaign_filters",
    )

    filters: dict[str, Any] = {
        "CustomerSegment": st.sidebar.multiselect(
            "Customer segment",
            options=ordered_values(
                dataframe["CustomerSegment"],
                SEGMENT_ORDER,
            ),
            key="filter_customer_segment",
        ),
        "Contract": st.sidebar.multiselect(
            "Contract",
            options=ordered_values(
                dataframe["Contract"],
                CONTRACT_ORDER,
            ),
            key="filter_contract",
        ),
        "InternetService": st.sidebar.multiselect(
            "Internet service",
            options=ordered_values(
                dataframe["InternetService"]
            ),
            key="filter_internet_service",
        ),
        "PaymentMethod": st.sidebar.multiselect(
            "Payment method",
            options=ordered_values(
                dataframe["PaymentMethod"],
                PAYMENT_ORDER,
            ),
            key="filter_payment_method",
        ),
    }

    with st.sidebar.expander(
        "More filters",
        expanded=False,
    ):
        filters["SeniorCitizenLabel"] = st.multiselect(
            "Senior citizen",
            options=["No", "Yes"],
            key="filter_senior_citizen",
        )

        filters["Partner"] = st.multiselect(
            "Partner",
            options=["No", "Yes"],
            key="filter_partner",
        )

        filters["Dependents"] = st.multiselect(
            "Dependents",
            options=["No", "Yes"],
            key="filter_dependents",
        )

        filters["PaperlessBilling"] = st.multiselect(
            "Paperless billing",
            options=["No", "Yes"],
            key="filter_paperless_billing",
        )

        filters["OnlineSecurity"] = st.multiselect(
            "Online security",
            options=ordered_values(
                dataframe["OnlineSecurity"]
            ),
            key="filter_online_security",
        )

        filters["TechSupport"] = st.multiselect(
            "Technical support",
            options=ordered_values(
                dataframe["TechSupport"]
            ),
            key="filter_tech_support",
        )

        minimum_tenure = int(
            dataframe["tenure"].min()
        )
        maximum_tenure = int(
            dataframe["tenure"].max()
        )

        filters["tenure_range"] = st.slider(
            "Tenure range in months",
            min_value=minimum_tenure,
            max_value=maximum_tenure,
            value=(
                minimum_tenure,
                maximum_tenure,
            ),
            step=1,
            key="filter_tenure_range",
        )

        minimum_charge = float(
            dataframe["MonthlyCharges"].min()
        )
        maximum_charge = float(
            dataframe["MonthlyCharges"].max()
        )

        filters["charges_range"] = st.slider(
            "Monthly charges range",
            min_value=minimum_charge,
            max_value=maximum_charge,
            value=(
                minimum_charge,
                maximum_charge,
            ),
            step=0.50,
            format="%.2f",
            key="filter_monthly_charge_range",
        )

    return filters


def apply_campaign_filters(
    dataframe: pd.DataFrame,
    filters: dict[str, Any],
) -> pd.DataFrame:
    filtered_dataframe = dataframe.copy()

    categorical_columns = [
        "CustomerSegment",
        "Contract",
        "InternetService",
        "PaymentMethod",
        "SeniorCitizenLabel",
        "Partner",
        "Dependents",
        "PaperlessBilling",
        "OnlineSecurity",
        "TechSupport",
    ]

    for column in categorical_columns:
        selected_values = filters.get(column)

        if selected_values:
            filtered_dataframe = (
                filtered_dataframe.loc[
                    filtered_dataframe[column].isin(
                        selected_values
                    )
                ]
            )

    tenure_minimum, tenure_maximum = (
        filters["tenure_range"]
    )
    charge_minimum, charge_maximum = (
        filters["charges_range"]
    )

    filtered_dataframe = (
        filtered_dataframe.loc[
            filtered_dataframe["tenure"].between(
                tenure_minimum,
                tenure_maximum,
            )
            & filtered_dataframe[
                "MonthlyCharges"
            ].between(
                charge_minimum,
                charge_maximum,
            )
        ]
    )

    return filtered_dataframe.copy()


# ─────────────────────────────────────────────────────────────────────────────
# Churn KPI calculations
# ─────────────────────────────────────────────────────────────────────────────

def calculate_rate_table(
    dataframe: pd.DataFrame,
    group_column: str,
    preferred_order: list[str] | None = None,
) -> pd.DataFrame:
    table = (
        dataframe.groupby(
            group_column,
            observed=True,
        )
        .agg(
            Customers=("ChurnFlag", "size"),
            Churned=("ChurnFlag", "sum"),
        )
        .reset_index()
    )

    table["ChurnRate"] = (
        100
        * table["Churned"]
        / table["Customers"]
    )

    if preferred_order is not None:
        table[group_column] = pd.Categorical(
            table[group_column],
            categories=preferred_order,
            ordered=True,
        )

        table = table.sort_values(
            group_column
        )

    return table.reset_index(drop=True)


def display_churn_kpis(
    dataframe: pd.DataFrame,
) -> None:
    selected_customers = len(dataframe)
    selected_churners = int(
        dataframe["ChurnFlag"].sum()
    )
    selected_churn_rate = (
        100
        * selected_churners
        / selected_customers
    )

    payment_rates = calculate_rate_table(
        dataframe,
        "PaymentMethod",
        PAYMENT_ORDER,
    )

    highest_risk_segment = (
        payment_rates.sort_values(
            [
                "ChurnRate",
                "Customers",
            ],
            ascending=[False, False],
        )
        .iloc[0]
    )

    kpi_1, kpi_2, kpi_3 = st.columns(3)

    kpi_1.metric(
        "Overall churn rate",
        f"{selected_churn_rate:.2f}%",
        help=(
            "Churn rate within the current campaign filters."
        ),
    )

    kpi_2.metric(
        "Customers churned",
        f"{selected_churners:,}",
        help=(
            f"{selected_churners:,} of "
            f"{selected_customers:,} selected customers."
        ),
    )

    kpi_3.metric(
        "Highest-churn payment method",
        f"{highest_risk_segment['ChurnRate']:.2f}%",
        help=(
            f"{highest_risk_segment['PaymentMethod']} · "
            f"n={int(highest_risk_segment['Customers']):,}"
        ),
    )

    caption_1, caption_2, caption_3 = st.columns(3)

    caption_1.caption(
        "Churn rate within the current campaign filters."
    )

    caption_2.caption(
        f"{selected_churners:,} of "
        f"{selected_customers:,} selected customers."
    )

    caption_3.caption(
        f"{highest_risk_segment['PaymentMethod']} · "
        f"n={int(highest_risk_segment['Customers']):,}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Shared chart helpers
# ─────────────────────────────────────────────────────────────────────────────

def display_management_action(
    text: str,
) -> None:
    st.info(
        f"Management action: {text}",
        icon="💼",
    )


def render_churn_rate_bar_chart(
    table: pd.DataFrame,
    category_column: str,
    title: str,
    selected_churn_rate: float,
) -> None:
    chart_data = table.sort_values(
        "ChurnRate",
        ascending=True,
    ).copy()

    chart_data["RiskLevel"] = np.where(
        chart_data["ChurnRate"]
        >= selected_churn_rate,
        "Above selected churn rate",
        "Below selected churn rate",
    )

    figure = px.bar(
        chart_data,
        x="ChurnRate",
        y=category_column,
        orientation="h",
        text="ChurnRate",
        color="RiskLevel",
        color_discrete_map={
            "Above selected churn rate": CHURN_RED,
            "Below selected churn rate": PRIMARY_BLUE,
        },
        hover_data={
            "Customers": True,
            "Churned": True,
            "RiskLevel": False,
        },
        title=title,
    )

    figure.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside",
    )

    figure.add_vline(
        x=selected_churn_rate,
        line_dash="dash",
        line_color=GREY,
    )

    figure.update_layout(
        showlegend=False,
        paper_bgcolor=WHITE,
        plot_bgcolor=WHITE,
        font_color=NAVY,
        xaxis_title="Churn rate (%)",
        yaxis_title=None,
        margin={
            "l": 20,
            "r": 65,
            "t": 55,
            "b": 20,
        },
    )

    figure.update_xaxes(
        gridcolor=BORDER_GREY,
        zerolinecolor=BORDER_GREY,
    )

    st.plotly_chart(
        figure,
        width="stretch",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Chart 1 — Churn rate by contract type
# ─────────────────────────────────────────────────────────────────────────────

def render_contract_churn_chart(
    dataframe: pd.DataFrame,
) -> None:
    selected_churn_rate = (
        100
        * dataframe["ChurnFlag"].mean()
    )

    contract_rates = calculate_rate_table(
        dataframe,
        "Contract",
        CONTRACT_ORDER,
    )

    render_churn_rate_bar_chart(
        contract_rates,
        "Contract",
        "Churn rate by contract type",
        selected_churn_rate,
    )

    highest_group = contract_rates.loc[
        contract_rates["ChurnRate"].idxmax()
    ]
    lowest_group = contract_rates.loc[
        contract_rates["ChurnRate"].idxmin()
    ]

    display_management_action(
        f'Prioritise {highest_group["Contract"]} '
        f'customers for contract-conversion campaigns. '
        f'Their churn rate is '
        f'{highest_group["ChurnRate"]:.2f}% versus '
        f'{lowest_group["ChurnRate"]:.2f}% for '
        f'{lowest_group["Contract"]} customers.'
    )


# ─────────────────────────────────────────────────────────────────────────────
# Chart 2 — Churn risk by tenure and monthly-charge band
# ─────────────────────────────────────────────────────────────────────────────

def render_tenure_charge_heatmap(
    dataframe: pd.DataFrame,
) -> None:
    table = (
        dataframe.groupby(
            [
                "TenureBand",
                "MonthlyChargeBand",
            ],
            observed=True,
        )
        .agg(
            Customers=("ChurnFlag", "size"),
            Churned=("ChurnFlag", "sum"),
        )
        .reset_index()
    )

    table["ChurnRate"] = (
        100
        * table["Churned"]
        / table["Customers"]
    )

    rate_matrix = (
        table.pivot(
            index="TenureBand",
            columns="MonthlyChargeBand",
            values="ChurnRate",
        )
        .reindex(
            index=TENURE_ORDER,
            columns=CHARGE_ORDER,
        )
    )

    count_matrix = (
        table.pivot(
            index="TenureBand",
            columns="MonthlyChargeBand",
            values="Customers",
        )
        .reindex(
            index=TENURE_ORDER,
            columns=CHARGE_ORDER,
        )
    )

    text_matrix = (
        rate_matrix.copy().astype(object)
    )

    for tenure_band in TENURE_ORDER:
        for charge_band in CHARGE_ORDER:
            churn_rate = rate_matrix.loc[
                tenure_band,
                charge_band,
            ]
            customer_count = count_matrix.loc[
                tenure_band,
                charge_band,
            ]

            if pd.isna(churn_rate):
                text_matrix.loc[
                    tenure_band,
                    charge_band,
                ] = ""
            else:
                text_matrix.loc[
                    tenure_band,
                    charge_band,
                ] = (
                    f"{churn_rate:.1f}%"
                    f"<br>n={int(customer_count):,}"
                )

    figure = go.Figure(
        data=go.Heatmap(
            z=rate_matrix.values,
            x=CHARGE_ORDER,
            y=TENURE_ORDER,
            text=text_matrix.values,
            texttemplate="%{text}",
            colorscale=[
                [0.00, WHITE],
                [0.50, LIGHT_RED],
                [1.00, CHURN_RED],
            ],
            colorbar={
                "title": "Churn rate (%)"
            },
            hoverongaps=False,
        )
    )

    figure.update_layout(
        title=(
            "Churn risk by tenure and "
            "monthly-charge band"
        ),
        paper_bgcolor=WHITE,
        plot_bgcolor=WHITE,
        font_color=NAVY,
        xaxis_title="Monthly-charge band",
        yaxis_title="Tenure band",
        margin={
            "l": 20,
            "r": 20,
            "t": 55,
            "b": 20,
        },
    )

    st.plotly_chart(
        figure,
        width="stretch",
    )

    highest_group = table.loc[
        table["ChurnRate"].idxmax()
    ]

    display_management_action(
        f'Prioritise the '
        f'{highest_group["TenureBand"]} and '
        f'{highest_group["MonthlyChargeBand"]} group. '
        f'It has the highest visible churn rate '
        f'({highest_group["ChurnRate"]:.2f}%) under '
        f'the current filters.'
    )


# ─────────────────────────────────────────────────────────────────────────────
# Chart 3 — Churn rate by payment method
# ─────────────────────────────────────────────────────────────────────────────

def render_payment_churn_chart(
    dataframe: pd.DataFrame,
) -> None:
    selected_churn_rate = (
        100
        * dataframe["ChurnFlag"].mean()
    )

    payment_rates = calculate_rate_table(
        dataframe,
        "PaymentMethod",
        PAYMENT_ORDER,
    )

    render_churn_rate_bar_chart(
        payment_rates,
        "PaymentMethod",
        "Churn rate by payment method",
        selected_churn_rate,
    )

    highest_group = payment_rates.loc[
        payment_rates["ChurnRate"].idxmax()
    ]

    display_management_action(
        f'Target {highest_group["PaymentMethod"]} '
        f'customers with payment-migration communication. '
        f'Their churn rate is '
        f'{highest_group["ChurnRate"]:.2f}% within '
        f'the current filters.'
    )


# ─────────────────────────────────────────────────────────────────────────────
# Chart 4 — Churn rate across service-support cohorts
# ─────────────────────────────────────────────────────────────────────────────

def build_service_cohort_table(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    cohort_definitions = [
        (
            "Fibre optic",
            dataframe["InternetService"].eq(
                "Fiber optic"
            ),
        ),
        (
            "DSL",
            dataframe["InternetService"].eq(
                "DSL"
            ),
        ),
        (
            "No online security",
            dataframe["OnlineSecurity"].eq(
                "No"
            ),
        ),
        (
            "Has online security",
            dataframe["OnlineSecurity"].eq(
                "Yes"
            ),
        ),
        (
            "No technical support",
            dataframe["TechSupport"].eq(
                "No"
            ),
        ),
        (
            "Has technical support",
            dataframe["TechSupport"].eq(
                "Yes"
            ),
        ),
    ]

    cohort_records = []

    for cohort_name, cohort_mask in cohort_definitions:
        cohort = dataframe.loc[cohort_mask]

        if cohort.empty:
            continue

        cohort_records.append(
            {
                "Cohort": cohort_name,
                "Customers": len(cohort),
                "Churned": int(
                    cohort["ChurnFlag"].sum()
                ),
                "ChurnRate": (
                    100
                    * cohort["ChurnFlag"].mean()
                ),
            }
        )

    return pd.DataFrame(
        cohort_records
    )


def render_service_support_chart(
    dataframe: pd.DataFrame,
) -> None:
    service_rates = build_service_cohort_table(
        dataframe
    )

    if service_rates.empty:
        st.warning(
            "No service-support cohorts remain after filtering."
        )
        return

    selected_churn_rate = (
        100
        * dataframe["ChurnFlag"].mean()
    )

    render_churn_rate_bar_chart(
        service_rates,
        "Cohort",
        "Churn rate across service-support cohorts",
        selected_churn_rate,
    )

    highest_group = service_rates.loc[
        service_rates["ChurnRate"].idxmax()
    ]

    display_management_action(
        f'Review {highest_group["Cohort"].lower()} '
        f'customers first. Their churn rate is '
        f'{highest_group["ChurnRate"]:.2f}%. Use '
        f'service-quality reviews, support onboarding, '
        f'or relevant bundles rather than blanket discounts.'
    )


# ─────────────────────────────────────────────────────────────────────────────
# Chart 5 — Top customer characteristics influencing churn risk
# ─────────────────────────────────────────────────────────────────────────────

def map_transformed_to_raw_feature(
    transformed_feature_name: str,
) -> str:
    clean_name = transformed_feature_name.split(
        "__",
        1,
    )[-1]

    for raw_feature in sorted(
        RAW_FEATURES,
        key=len,
        reverse=True,
    ):
        if (
            clean_name == raw_feature
            or clean_name.startswith(
                f"{raw_feature}_"
            )
        ):
            return raw_feature

    return clean_name


def raw_feature_display_name(
    raw_feature: str,
) -> str:
    labels = {
        "gender": "Gender",
        "SeniorCitizen": "Senior citizen",
        "Partner": "Partner",
        "Dependents": "Dependents",
        "tenure": "Tenure",
        "PhoneService": "Phone service",
        "MultipleLines": "Multiple lines",
        "InternetService": "Internet service",
        "OnlineSecurity": "Online security",
        "OnlineBackup": "Online backup",
        "DeviceProtection": "Device protection",
        "TechSupport": "Technical support",
        "StreamingTV": "Streaming TV",
        "StreamingMovies": "Streaming movies",
        "Contract": "Contract",
        "PaperlessBilling": "Paperless billing",
        "PaymentMethod": "Payment method",
        "MonthlyCharges": "Monthly charges",
        "TotalCharges": "Total charges",
    }

    return labels.get(
        raw_feature,
        raw_feature.replace("_", " "),
    )


def build_raw_feature_importance(
    pipeline: Pipeline,
) -> pd.DataFrame:
    preprocessor = pipeline.named_steps[
        "preprocessor"
    ]
    model = pipeline.named_steps["model"]

    if not hasattr(
        preprocessor,
        "get_feature_names_out",
    ):
        raise ValueError(
            "The fitted preprocessor cannot provide "
            "transformed feature names."
        )

    transformed_feature_names = np.asarray(
        preprocessor.get_feature_names_out(),
        dtype=str,
    )
    coefficients = np.asarray(
        model.coef_
    ).reshape(-1)

    if (
        len(transformed_feature_names)
        != len(coefficients)
    ):
        raise ValueError(
            "The transformed feature names do not "
            "align with the fitted coefficients."
        )

    importance_table = pd.DataFrame(
        {
            "TransformedFeature": (
                transformed_feature_names
            ),
            "Coefficient": coefficients,
        }
    )

    importance_table["RawFeature"] = (
        importance_table[
            "TransformedFeature"
        ].map(
            map_transformed_to_raw_feature
        )
    )

    importance_table[
        "AbsoluteCoefficient"
    ] = (
        importance_table["Coefficient"].abs()
    )

    raw_importance = (
        importance_table.groupby(
            "RawFeature",
            as_index=False,
        )
        .agg(
            Importance=(
                "AbsoluteCoefficient",
                "sum",
            )
        )
    )

    raw_importance["Characteristic"] = (
        raw_importance["RawFeature"].map(
            raw_feature_display_name
        )
    )

    return raw_importance


def render_churn_driver_chart(
    pipeline: Pipeline,
) -> None:
    try:
        feature_importance = (
            build_raw_feature_importance(
                pipeline
            )
        )
    except Exception as exc:
        st.warning(
            "The churn-driver chart could not be displayed: "
            f"{exc}"
        )
        return

    top_features = (
        feature_importance.nlargest(
            10,
            "Importance",
        )
        .sort_values(
            "Importance",
            ascending=True,
        )
        .copy()
    )

    top_features["InfluenceGroup"] = np.where(
        top_features["Importance"]
        >= top_features["Importance"].median(),
        "Higher relative influence",
        "Lower relative influence",
    )

    figure = px.bar(
        top_features,
        x="Importance",
        y="Characteristic",
        orientation="h",
        color="InfluenceGroup",
        color_discrete_map={
            "Higher relative influence": CHURN_RED,
            "Lower relative influence": PRIMARY_BLUE,
        },
        title=(
            "Top customer characteristics "
            "influencing churn risk"
        ),
    )

    figure.update_layout(
        showlegend=False,
        paper_bgcolor=WHITE,
        plot_bgcolor=WHITE,
        font_color=NAVY,
        xaxis_title=(
            "Relative influence "
            "(aggregated absolute coefficient)"
        ),
        yaxis_title=None,
        margin={
            "l": 20,
            "r": 20,
            "t": 55,
            "b": 20,
        },
    )

    figure.update_xaxes(
        gridcolor=BORDER_GREY,
        zerolinecolor=BORDER_GREY,
    )

    st.plotly_chart(
        figure,
        width="stretch",
    )


    st.caption(
        "Colour indicates influence magnitude only: red represents higher "
        "relative influence and blue represents lower relative influence. "
        "The colours do not indicate whether a characteristic increases or "
        "decreases churn risk."
    )

    display_management_action(
        "Use the highest-ranked customer characteristics "
        "to prioritise campaign analysis and customer review. "
        "These are global model associations, not proof that "
        "a characteristic causes churn. This chart does not "
        "change when dashboard filters are applied."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Risk-band analysis, segment deep dive, and management summary
# ─────────────────────────────────────────────────────────────────────────────

def build_risk_band_summary(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    summary = (
        dataframe.groupby(
            "RiskBand",
            observed=True,
        )
        .agg(
            Customers=("customerID", "size"),
            ObservedChurners=(
                "ChurnFlag",
                "sum",
            ),
            AveragePredictedRisk=(
                "ChurnProbability",
                "mean",
            ),
            PredictedChurnCustomers=(
                "PredictedClass",
                lambda values: int(
                    values.eq("Churn").sum()
                ),
            ),
        )
        .reset_index()
    )

    summary = (
        summary.set_index("RiskBand")
        .reindex(RISK_BAND_ORDER)
        .fillna(0)
        .reset_index()
    )

    summary["Customers"] = (
        summary["Customers"].astype("int64")
    )
    summary["ObservedChurners"] = (
        summary[
            "ObservedChurners"
        ].astype("int64")
    )
    summary[
        "PredictedChurnCustomers"
    ] = summary[
        "PredictedChurnCustomers"
    ].astype("int64")

    total_customers = int(
        summary["Customers"].sum()
    )

    summary["CustomerShare"] = np.where(
        total_customers > 0,
        (
            100
            * summary["Customers"]
            / total_customers
        ),
        0.0,
    )

    summary["ObservedChurnRate"] = np.where(
        summary["Customers"] > 0,
        (
            100
            * summary["ObservedChurners"]
            / summary["Customers"]
        ),
        0.0,
    )

    summary["AveragePredictedRisk"] = (
        100
        * summary["AveragePredictedRisk"]
    )

    return summary


def render_risk_band_analysis(
    dataframe: pd.DataFrame,
) -> None:
    st.subheader(
        "Selected customer risk bands"
    )

    st.caption(
        "Risk bands are communication groups built "
        "from predicted probabilities. They do not "
        "replace the locked 0.50 classification threshold."
    )

    st.info(
    (
        "How this information is derived and used: Every customer remaining "
        "after the sidebar filters is scored by the saved Logistic Regression "
        "pipeline. Customers are then grouped by predicted churn probability: "
        "Lower risk below 30%, Moderate risk from 30% to below 50%, Elevated "
        "risk from 50% to below 70%, and High risk at 70% or above. Use these "
        "bands to estimate how many selected customers may need routine "
        "monitoring, retention review, or priority outreach. The observed churn "
        "rate shows what happened historically within each band, while average "
        "predicted risk shows the model's average probability estimate. The "
        "locked 0.50 threshold still determines the final Churn or No churn "
        "classification."
    ),
    icon="ℹ️",
    )

    summary = build_risk_band_summary(
        dataframe
    )

    risk_columns = st.columns(4)

    for column, risk_band in zip(
        risk_columns,
        RISK_BAND_ORDER,
    ):
        row = summary.loc[
            summary["RiskBand"].eq(
                risk_band
            )
        ].iloc[0]

        column.metric(
            risk_band,
            f"{int(row['Customers']):,}",
            help=(
                f"{row['CustomerShare']:.2f}% of the "
                "selected customer population."
            ),
        )

    chart_data = summary.copy()

    figure = px.bar(
        chart_data,
        x="RiskBand",
        y="Customers",
        text="Customers",
        color="RiskBand",
        color_discrete_map=RISK_BAND_COLORS,
        title=(
            "Selected customers by predicted risk band"
        ),
        category_orders={
            "RiskBand": RISK_BAND_ORDER
        },
    )

    figure.update_traces(
        texttemplate="%{text:,}",
        textposition="outside",
    )

    figure.update_layout(
        showlegend=False,
        paper_bgcolor=WHITE,
        plot_bgcolor=WHITE,
        font_color=NAVY,
        xaxis_title=None,
        yaxis_title="Customer count",
        margin={
            "l": 20,
            "r": 20,
            "t": 55,
            "b": 20,
        },
    )

    figure.update_yaxes(
        gridcolor=BORDER_GREY,
        zerolinecolor=BORDER_GREY,
    )

    st.plotly_chart(
        figure,
        width="stretch",
    )

    display_summary = summary[
        [
            "RiskBand",
            "Customers",
            "CustomerShare",
            "ObservedChurners",
            "ObservedChurnRate",
            "AveragePredictedRisk",
            "PredictedChurnCustomers",
        ]
    ].copy()

    display_summary.columns = [
        "Risk band",
        "Customers",
        "Customer share (%)",
        "Observed churners",
        "Observed churn rate (%)",
        "Average predicted risk (%)",
        "Predicted churn customers",
    ]

    for percentage_column in [
        "Customer share (%)",
        "Observed churn rate (%)",
        "Average predicted risk (%)",
    ]:
        display_summary[
            percentage_column
        ] = display_summary[
            percentage_column
        ].round(2)

    st.dataframe(
        display_summary,
        width="stretch",
        hide_index=True,
    )

    st.download_button(
        "Download risk-band summary",
        data=display_summary.to_csv(
            index=False
        ).encode("utf-8"),
        file_name=(
            "telco_risk_band_summary.csv"
        ),
        mime="text/csv",
        width="stretch",
        key="download_risk_band_summary",
    )


def build_segment_summary(
    dataframe: pd.DataFrame,
    segment_column: str,
) -> pd.DataFrame:
    summary = (
        dataframe.groupby(
            segment_column,
            observed=True,
        )
        .agg(
            Customers=("customerID", "size"),
            ObservedChurners=(
                "ChurnFlag",
                "sum",
            ),
            AveragePredictedRisk=(
                "ChurnProbability",
                "mean",
            ),
            ElevatedHighRiskCustomers=(
                "RiskBand",
                lambda values: int(
                    values.isin(
                        [
                            "Elevated risk (50–<70%)",
                            "High risk (≥70%)",
                        ]
                    ).sum()
                ),
            ),
        )
        .reset_index()
    )

    summary["ObservedChurnRate"] = (
        100
        * summary["ObservedChurners"]
        / summary["Customers"]
    )

    summary["AveragePredictedRisk"] = (
        100
        * summary["AveragePredictedRisk"]
    )

    summary["ElevatedHighRiskShare"] = (
        100
        * summary[
            "ElevatedHighRiskCustomers"
        ]
        / summary["Customers"]
    )

    return summary.sort_values(
        [
            "AveragePredictedRisk",
            "Customers",
        ],
        ascending=[False, False],
    ).reset_index(drop=True)


def render_segment_deep_dive(
    dataframe: pd.DataFrame,
) -> None:
    st.subheader(
        "Customer-segment deep dive"
    )

    st.caption(
        "Choose an existing dataset dimension to "
        "compare observed churn and predicted risk "
        "across actionable customer groups."
    )

    dimension_label = st.selectbox(
        "Segment dimension",
        options=list(
            SEGMENT_DIMENSIONS.keys()
        ),
        key="segment_deep_dive_dimension",
    )

    segment_column = SEGMENT_DIMENSIONS[
        dimension_label
    ]

    segment_summary = build_segment_summary(
        dataframe,
        segment_column,
    )

    display_summary = (
        segment_summary.copy()
    )

    display_summary.columns = [
        dimension_label,
        "Customers",
        "Observed churners",
        "Average predicted risk (%)",
        "Elevated + high-risk customers",
        "Observed churn rate (%)",
        "Elevated + high-risk share (%)",
    ]

    for percentage_column in [
        "Average predicted risk (%)",
        "Observed churn rate (%)",
        "Elevated + high-risk share (%)",
    ]:
        display_summary[
            percentage_column
        ] = display_summary[
            percentage_column
        ].round(2)

    st.dataframe(
        display_summary,
        width="stretch",
        hide_index=True,
    )

    st.download_button(
        "Download segment deep-dive table",
        data=display_summary.to_csv(
            index=False
        ).encode("utf-8"),
        file_name=(
            "telco_segment_deep_dive.csv"
        ),
        mime="text/csv",
        width="stretch",
        key="download_segment_deep_dive",
    )


def highest_rate_group(
    dataframe: pd.DataFrame,
    column: str,
) -> pd.Series:
    group_table = calculate_rate_table(
        dataframe,
        column,
    )

    return group_table.loc[
        group_table["ChurnRate"].idxmax()
    ]


def build_management_summary(
    dataframe: pd.DataFrame,
) -> str:
    selected_customers = len(dataframe)
    selected_churners = int(
        dataframe["ChurnFlag"].sum()
    )
    observed_churn_rate = (
        100
        * selected_churners
        / selected_customers
    )
    average_predicted_risk = (
        100
        * dataframe[
            "ChurnProbability"
        ].mean()
    )

    risk_summary = build_risk_band_summary(
        dataframe
    )

    high_risk_customers = int(
        risk_summary.loc[
            risk_summary["RiskBand"].eq(
                "High risk (≥70%)"
            ),
            "Customers",
        ].iloc[0]
    )

    elevated_high_customers = int(
        risk_summary.loc[
            risk_summary["RiskBand"].isin(
                [
                    "Elevated risk (50–<70%)",
                    "High risk (≥70%)",
                ]
            ),
            "Customers",
        ].sum()
    )

    highest_contract = highest_rate_group(
        dataframe,
        "Contract",
    )
    highest_payment = highest_rate_group(
        dataframe,
        "PaymentMethod",
    )
    highest_lifecycle = highest_rate_group(
        dataframe,
        "CustomerSegment",
    )

    lines = [
        "TELCO RETENTION CAMPAIGN BRIEF",
        "",
        "Selected population",
        f"- Customers: {selected_customers:,}",
        f"- Observed churners: {selected_churners:,}",
        (
            "- Observed churn rate: "
            f"{observed_churn_rate:.2f}%"
        ),
        (
            "- Average predicted churn risk: "
            f"{average_predicted_risk:.2f}%"
        ),
        (
            "- Elevated + high-risk customers: "
            f"{elevated_high_customers:,}"
        ),
        (
            "- High-risk customers: "
            f"{high_risk_customers:,}"
        ),
        "",
        "Highest observed churn groups",
        (
            f"- Contract: {highest_contract['Contract']} "
            f"({highest_contract['ChurnRate']:.2f}%, "
            f"n={int(highest_contract['Customers']):,})"
        ),
        (
            f"- Payment method: "
            f"{highest_payment['PaymentMethod']} "
            f"({highest_payment['ChurnRate']:.2f}%, "
            f"n={int(highest_payment['Customers']):,})"
        ),
        (
            f"- Lifecycle segment: "
            f"{highest_lifecycle['CustomerSegment']} "
            f"({highest_lifecycle['ChurnRate']:.2f}%, "
            f"n={int(highest_lifecycle['Customers']):,})"
        ),
        "",
        "Recommended management focus",
        (
            "- Prioritise elevated- and high-risk "
            "customers for human review."
        ),
        (
            "- Use the campaign-targeting tab to create "
            "objective-specific customer lists."
        ),
        (
            "- Treat scenario and model outputs as "
            "decision support, not causal evidence."
        ),
    ]

    return "\n".join(lines)

# ─────────────────────────────────────────────────────────────────────────────
# Churn dashboard tab
# ─────────────────────────────────────────────────────────────────────────────

def render_churn_dashboard_tab(
    pipeline: Pipeline,
    filtered_dataframe: pd.DataFrame,
) -> None:
    st.info(
        "The three churn KPIs and first four retention charts "
        "update with the campaign filters. The fifth chart "
        "shows global churn drivers.",
        icon="ℹ️",
    )

    if filtered_dataframe.empty:
        st.warning(
            "No customers match the selected filters."
        )
        return

    selected_churners = int(
        filtered_dataframe["ChurnFlag"].sum()
    )

    st.info(
        f"Selected campaign population: "
        f"{len(filtered_dataframe):,} customers · "
        f"{selected_churners:,} churners",
        icon="👥",
    )

    display_churn_kpis(
        filtered_dataframe
    )

    management_summary = (
        build_management_summary(
            filtered_dataframe
        )
    )

    st.download_button(
        "Download management summary",
        data=management_summary.encode(
            "utf-8"
        ),
        file_name=(
            "telco_retention_campaign_brief.txt"
        ),
        mime="text/plain",
        width="stretch",
        key="download_management_summary",
    )

    st.subheader(
        "Churn and retention insights"
    )

    chart_column_1, chart_column_2 = (
        st.columns(2)
    )

    with chart_column_1:
        render_contract_churn_chart(
            filtered_dataframe
        )

    with chart_column_2:
        render_payment_churn_chart(
            filtered_dataframe
        )

    st.divider()

    render_tenure_charge_heatmap(
        filtered_dataframe
    )

    st.divider()

    render_service_support_chart(
        filtered_dataframe
    )

    st.divider()

    render_churn_driver_chart(
        pipeline
    )

    st.caption(
        "Filtered churn rates describe the selected "
        "historical customer cohort. Review the displayed "
        "customer counts before launching a campaign."
    )

    st.divider()

    render_risk_band_analysis(
        filtered_dataframe
    )

    st.divider()

    render_segment_deep_dive(
        filtered_dataframe
    )

# ─────────────────────────────────────────────────────────────────────────────
# Campaign targeting tab
# ─────────────────────────────────────────────────────────────────────────────

def apply_campaign_objective(
    dataframe: pd.DataFrame,
    objective: str,
) -> pd.DataFrame:
    current_customer_mask = dataframe["Churn"].eq("No")
    churned_customer_mask = dataframe["Churn"].eq("Yes")

    if objective == "High-risk customer retention":
        return dataframe.loc[
            current_customer_mask
        ].copy()

    if objective == "Win-back and reactivation":
        return dataframe.loc[
            churned_customer_mask
        ].copy()

    if objective == "Contract conversion":
        return dataframe.loc[
            current_customer_mask
            & dataframe["Contract"].eq(
                "Month-to-month"
            )
        ].copy()

    if objective == "Automatic payment migration":
        return dataframe.loc[
            current_customer_mask
            & dataframe["PaymentMethod"].isin(
                [
                    "Electronic check",
                    "Mailed check",
                ]
            )
        ].copy()

    if objective == "Support and security onboarding":
        return dataframe.loc[
            current_customer_mask
            & ~dataframe["InternetService"].eq("No")
            & (
                dataframe["TechSupport"].eq("No")
                | dataframe["OnlineSecurity"].eq("No")
            )
        ].copy()

    if objective == "Early-tenure onboarding":
        return dataframe.loc[
            current_customer_mask
            & dataframe["tenure"].le(12)
        ].copy()

    raise ValueError(
        f"Unsupported campaign objective: {objective}"
    )


def campaign_objective_description(
    objective: str,
) -> str:
    descriptions = {
        "High-risk customer retention": (
            "Prioritise current customers who have not "
            "historically churned and have the highest "
            "model-estimated churn probability."
        ),
        "Win-back and reactivation": (
            "Prioritise customers recorded as historically "
            "churned for service-recovery, feedback, "
            "reactivation, or return-incentive campaigns. "
            "The displayed model score is not a prediction "
            "of win-back success."
        ),
        "Contract conversion": (
            "Prioritise current month-to-month customers "
            "for value-based longer-contract offers."
        ),
        "Automatic payment migration": (
            "Prioritise current customers using "
            "non-automatic payment methods for "
            "payment-migration outreach."
        ),
        "Support and security onboarding": (
            "Prioritise current internet customers without "
            "technical support or online security."
        ),
        "Early-tenure onboarding": (
            "Prioritise current customers in their first "
            "12 months for proactive onboarding."
        ),
    }

    return descriptions[objective]


def campaign_action_for_objective(
    objective: str,
) -> str:
    actions = {
        "High-risk customer retention": (
            "Priority retention outreach and human review"
        ),
        "Win-back and reactivation": (
            "Use service-recovery, feedback, reactivation, "
            "or return-incentive outreach"
        ),
        "Contract conversion": (
            "Offer a value-based one-year or "
            "two-year contract option"
        ),
        "Automatic payment migration": (
            "Explain automatic payment options "
            "and support migration"
        ),
        "Support and security onboarding": (
            "Offer relevant support and security onboarding"
        ),
        "Early-tenure onboarding": (
            "Provide early-life onboarding and "
            "a proactive service check-in"
        ),
    }

    return actions[objective]


def customer_risk_flags(
    customer: pd.Series,
) -> str:
    flags = []

    if customer["Contract"] == "Month-to-month":
        flags.append("Month-to-month contract")

    if customer["PaymentMethod"] == "Electronic check":
        flags.append("Electronic check")

    if int(customer["tenure"]) <= 12:
        flags.append("Early tenure")

    if customer["InternetService"] == "Fiber optic":
        flags.append("Fibre optic")

    if customer["OnlineSecurity"] == "No":
        flags.append("No online security")

    if customer["TechSupport"] == "No":
        flags.append("No technical support")

    if customer["MonthlyChargeBand"] == "High (>89.85)":
        flags.append("High monthly-charge band")

    if not flags:
        return "No listed campaign flag"

    return " | ".join(flags)


def build_campaign_target_list(
    dataframe: pd.DataFrame,
    objective: str,
    selected_risk_bands: list[str],
    target_count: int,
) -> pd.DataFrame:
    eligible = apply_campaign_objective(
        dataframe,
        objective,
    )

    if selected_risk_bands:
        eligible = eligible.loc[
            eligible["RiskBand"].isin(
                selected_risk_bands
            )
        ].copy()

    eligible = eligible.sort_values(
        [
            "ChurnProbability",
            "tenure",
        ],
        ascending=[False, True],
    )

    target_list = eligible.head(
        int(target_count)
    ).copy()

    target_list["CampaignRank"] = np.arange(
        1,
        len(target_list) + 1,
    )

    target_list["CustomerStatus"] = np.where(
        target_list["Churn"].eq("Yes"),
        "Historically churned",
        "Current customer",
    )

    target_list["MainRiskFlags"] = (
        target_list.apply(
            customer_risk_flags,
            axis=1,
        )
    )

    target_list["RecommendedAction"] = (
        campaign_action_for_objective(
            objective
        )
    )

    target_list["ChurnProbabilityPct"] = (
        100
        * target_list["ChurnProbability"]
    )

    selected_columns = [
        "CampaignRank",
        "customerID",
        "CustomerStatus",
        "ChurnProbabilityPct",
        "RiskBand",
        "CustomerSegment",
        "tenure",
        "Contract",
        "InternetService",
        "PaymentMethod",
        "OnlineSecurity",
        "TechSupport",
        "MonthlyCharges",
        "MainRiskFlags",
        "RecommendedAction",
    ]

    return target_list[
        selected_columns
    ].reset_index(drop=True)


def render_campaign_targeting_tab(
    filtered_dataframe: pd.DataFrame,
) -> None:
    st.subheader(
        "Retention and win-back campaign workspace"
    )

    st.caption(
        "Build an objective-specific list for current-customer "
        "retention or historically churned-customer win-back "
        "using the saved model scores and active sidebar filters. "
        "Campaign rules do not alter the locked model threshold."
    )

    if filtered_dataframe.empty:
        st.warning(
            "No customers match the current sidebar filters."
        )
        return

    control_column_1, control_column_2 = (
        st.columns(2)
    )

    with control_column_1:
        objective = st.selectbox(
            "Campaign objective",
            options=CAMPAIGN_OBJECTIVES,
            key="campaign_targeting_objective",
        )

    file_slug = (
        objective.lower()
        .replace(" ", "_")
        .replace("-", "_")
    )

    risk_band_label = (
        "Historical churn-score bands"
        if objective == "Win-back and reactivation"
        else "Target risk bands"
    )

    risk_band_help = (
        "For win-back campaigns, these bands describe the "
        "saved model's historical churn score. They do not "
        "estimate the probability of successful reactivation."
        if objective == "Win-back and reactivation"
        else (
            "Select the model-estimated churn-risk bands "
            "to include in the current-customer campaign."
        )
    )

    with control_column_2:
        selected_risk_bands = st.multiselect(
            risk_band_label,
            options=RISK_BAND_ORDER,
            default=[
                "Elevated risk (50–<70%)",
                "High risk (≥70%)",
            ],
            key=(
                "campaign_targeting_risk_bands_"
                f"{file_slug}"
            ),
            help=risk_band_help,
        )

    st.info(
        campaign_objective_description(
            objective
        ),
        icon="🎯",
    )

    eligible_dataframe = (
        apply_campaign_objective(
            filtered_dataframe,
            objective,
        )
    )

    if selected_risk_bands:
        eligible_dataframe = (
            eligible_dataframe.loc[
                eligible_dataframe[
                    "RiskBand"
                ].isin(
                    selected_risk_bands
                )
            ]
        )

    eligible_count = len(
        eligible_dataframe
    )

    if eligible_count == 0:
        st.warning(
            "No customers are eligible for this campaign "
            "objective and score-band combination."
        )
        return

    default_target_count = min(
        100,
        eligible_count,
    )

    campaign_size_key = (
        "campaign_targeting_size_"
        f"{file_slug}"
    )

    stored_target_count = int(
        st.session_state.get(
            campaign_size_key,
            default_target_count,
        )
    )

    if stored_target_count > eligible_count:
        st.session_state[
            campaign_size_key
        ] = eligible_count

    elif stored_target_count < 1:
        st.session_state[
            campaign_size_key
        ] = 1

    target_count = st.number_input(
        "Maximum target-list size",
        min_value=1,
        max_value=eligible_count,
        value=default_target_count,
        step=1,
        key=campaign_size_key,
    )

    target_list = build_campaign_target_list(
        filtered_dataframe,
        objective,
        selected_risk_bands,
        int(target_count),
    )

    average_target_score = (
        target_list[
            "ChurnProbabilityPct"
        ].mean()
    )

    campaign_kpi_1, campaign_kpi_2, campaign_kpi_3 = (
        st.columns(3)
    )

    campaign_kpi_1.metric(
        "Eligible customers",
        f"{eligible_count:,}",
    )

    campaign_kpi_2.metric(
        "Selected targets",
        f"{len(target_list):,}",
    )

    average_score_label = (
        "Average model churn score"
        if objective == "Win-back and reactivation"
        else "Average predicted risk"
    )

    average_score_help = (
        "For win-back targets, this is the saved model's "
        "estimated historical churn probability. It is not "
        "a prediction of reactivation or win-back success."
        if objective == "Win-back and reactivation"
        else (
            "Average saved-model churn probability among "
            "the selected current customers."
        )
    )

    campaign_kpi_3.metric(
        average_score_label,
        f"{average_target_score:.2f}%",
        help=average_score_help,
    )

    display_target_list = (
        target_list.copy()
    )

    display_target_list[
        "ChurnProbabilityPct"
    ] = display_target_list[
        "ChurnProbabilityPct"
    ].round(2)

    probability_column_label = (
        "Historical churn score (%)"
        if objective == "Win-back and reactivation"
        else "Churn probability (%)"
    )

    band_column_label = (
        "Historical score band"
        if objective == "Win-back and reactivation"
        else "Risk band"
    )

    display_target_list = (
        display_target_list.rename(
            columns={
                "CampaignRank": "Rank",
                "customerID": "Customer ID",
                "CustomerStatus": "Customer status",
                "ChurnProbabilityPct": (
                    probability_column_label
                ),
                "RiskBand": band_column_label,
                "CustomerSegment": (
                    "Customer segment"
                ),
                "tenure": "Tenure",
                "Contract": "Contract",
                "InternetService": (
                    "Internet service"
                ),
                "PaymentMethod": (
                    "Payment method"
                ),
                "OnlineSecurity": (
                    "Online security"
                ),
                "TechSupport": (
                    "Technical support"
                ),
                "MonthlyCharges": (
                    "Monthly charges"
                ),
                "MainRiskFlags": (
                    "Main risk flags"
                ),
                "RecommendedAction": (
                    "Recommended action"
                ),
            }
        )
    )

    st.dataframe(
        display_target_list,
        width="stretch",
        hide_index=True,
    )

    st.download_button(
        "Download campaign target list",
        data=display_target_list.to_csv(
            index=False
        ).encode("utf-8"),
        file_name=(
            f"telco_{file_slug}_targets.csv"
        ),
        mime="text/csv",
        width="stretch",
        key=(
            "download_campaign_target_list_"
            f"{file_slug}"
        ),
    )

    if objective == "Win-back and reactivation":
        st.caption(
            "This list contains customers recorded as "
            "Churn = Yes. They are ranked by the saved model's "
            "estimated historical churn probability. This score "
            "is not a prediction of reactivation success."
        )
    else:
        st.caption(
            "This list contains current customers recorded as "
            "Churn = No. They are ranked by model-estimated "
            "churn probability within the selected campaign "
            "objective and risk bands."
        )
  

# ─────────────────────────────────────────────────────────────────────────────
# Raw data tab
# ─────────────────────────────────────────────────────────────────────────────

def render_raw_data_tab(
    raw_dataframe: pd.DataFrame,
    filtered_dataframe: pd.DataFrame,
) -> None:
    st.subheader(
        "Raw customer data"
    )

    st.caption(
        "The shared campaign filters are applied to this table. "
        "Only original raw dataset columns are displayed."
    )

    if filtered_dataframe.empty:
        st.warning(
            "No customer records match the selected filters."
        )
        return

    search_text = st.text_input(
        "Search customer ID",
        placeholder="Enter all or part of a customer ID",
        key="raw_customer_id_search",
    ).strip()

    original_columns = (
        raw_dataframe.columns.tolist()
    )

    displayed_dataframe = (
        filtered_dataframe[
            original_columns
        ].copy()
    )

    if search_text:
        displayed_dataframe = (
            displayed_dataframe.loc[
                displayed_dataframe[
                    "customerID"
                ]
                .astype(str)
                .str.contains(
                    search_text,
                    case=False,
                    na=False,
                )
            ]
        )

    displayed_churners = int(
        displayed_dataframe["Churn"]
        .eq("Yes")
        .sum()
    )

    displayed_churn_rate = (
        100
        * displayed_churners
        / len(displayed_dataframe)
        if len(displayed_dataframe) > 0
        else 0.0
    )

    metric_1, metric_2, metric_3 = st.columns(3)

    metric_1.metric(
        "Displayed customers",
        f"{len(displayed_dataframe):,}",
    )

    metric_2.metric(
        "Displayed churners",
        f"{displayed_churners:,}",
    )

    metric_3.metric(
        "Displayed churn rate",
        f"{displayed_churn_rate:.2f}%",
    )

    st.dataframe(
        displayed_dataframe,
        width="stretch",
        hide_index=True,
    )

    st.download_button(
        "Download filtered customer list",
        data=(
            displayed_dataframe
            .to_csv(index=False)
            .encode("utf-8")
        ),
        file_name="filtered_telco_customers.csv",
        mime="text/csv",
        width="stretch",
        key="download_filtered_customer_list",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main application
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    try:
        require_file(
            BANNER_PATH,
            "Banner image",
        )

        pipeline = load_pipeline(
            PIPELINE_PATH
        )

        load_metadata(
            METADATA_PATH
        )

        raw_dataframe = load_raw_dataset(
            DATA_PATH
        )

        dashboard_dataframe = (
            prepare_dashboard_data(
                raw_dataframe
            )
        )

        scored_dataframe = (
            score_customer_portfolio(
                dashboard_dataframe,
                pipeline,
            )
        )

        category_map = (
            extract_encoder_categories(
                pipeline
            )
        )

    except Exception as exc:
        st.error(str(exc))
        st.stop()

    campaign_filters = (
        render_campaign_filters(
            scored_dataframe
        )
    )

    filtered_dataframe = (
        apply_campaign_filters(
            scored_dataframe,
            campaign_filters,
        )
    )

    st.image(
        str(BANNER_PATH),
        width="stretch",
    )

    st.title(
        "Telco Customer Churn Classification"
    )

    st.caption(
        "Customer-level churn prediction, portfolio risk "
        "analysis, and interactive retention and win-back "
     "campaign targeting."
    )

    (
        prediction_tab,
        churn_dashboard_tab,
        campaign_targeting_tab,
        raw_data_tab,
    ) = st.tabs(
        [
            "Customer prediction",
            "Churn dashboard",
            "Campaign targeting",
            "Raw data",
        ]
    )

    with prediction_tab:
        render_prediction_tab(
            pipeline,
            category_map,
        )

    with churn_dashboard_tab:
        render_churn_dashboard_tab(
            pipeline,
            filtered_dataframe,
        )

    with campaign_targeting_tab:
        render_campaign_targeting_tab(
            filtered_dataframe
        )

    with raw_data_tab:
        render_raw_data_tab(
            raw_dataframe,
            filtered_dataframe,
        )

    st.divider()

    with st.expander(
        "Model and application information",
        expanded=False,
    ):
        info_col_1, info_col_2, info_col_3, info_col_4 = st.columns(4)

        with info_col_1.container(
         border=True,
        ):
            st.write("Selected model")
            st.markdown("### Logistic Regression")

        info_col_2.metric(
            "5-fold CV accuracy",
            "80.56%",
        )

        info_col_3.metric(
            "ROC-AUC",
            "84.50%",
        )

        info_col_4.metric(
            "Classification threshold",
            "0.50",
        )

        st.write(
            "**Additional validated performance:** "
            "Balanced accuracy: 72.52% · "
            "Precision: 65.88% · "
            "Recall: 55.37% · "
            "F1-score: 60.16%"
        )

        st.caption(
            "The selected Logistic Regression model achieved the highest mean "
            "five-fold cross-validation accuracy among the eight compared "
            "classification models. The displayed accuracy is a cross-validation "
            "estimate, not an independent test-set result."
        )

        st.caption(
            "The final saved pipeline was refitted on all 7,043 customer records "
            "using 19 raw predictors, which were transformed into 45 modelling "
            "features through the saved preprocessing pipeline."
        )

        st.info(
            (
                "Predictions, customer risk bands, customer-specific signals, and "
                "scenario results are model estimates based on the supplied "
                "historical telecom dataset. Scenario results are sensitivity "
                "comparisons and should not be interpreted as causal forecasts or "
                "guaranteed retention outcomes."
            ),
            icon="ℹ️",
        )


if __name__ == "__main__":
    main()
