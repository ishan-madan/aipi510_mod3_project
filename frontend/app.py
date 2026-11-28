"""Streamlit front end for the Adult Income classifier API."""

import os

import requests
import streamlit as st

SLIDER_FEATURES = {"age", "education_num", "hours_per_week"}
TIMEOUT = 30  # seconds; allows for Cloud Run cold starts


def get_api_url() -> str:
    if os.environ.get("API_URL"):
        return os.environ["API_URL"].rstrip("/")
    try:
        return st.secrets["API_URL"].rstrip("/")
    except Exception:  # no secrets file or key configured
        return "http://localhost:8080"


@st.cache_data(ttl=300, show_spinner="Loading model metadata...")
def fetch_metadata(api_url: str) -> dict:
    r = requests.get(f"{api_url}/metadata", timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def pretty(name: str) -> str:
    return name.replace("_", " ").capitalize()


st.set_page_config(page_title="Income Predictor", page_icon=":bar_chart:", layout="centered")
st.title("Adult Income Predictor")
st.caption("Predicts whether annual income exceeds $50K using a model trained on the 1994 US Census (UCI Adult).")

api_url = get_api_url()

try:
    meta = fetch_metadata(api_url)
except requests.RequestException as e:
    st.error(f"Could not reach the model API at `{api_url}`.\n\n{e}")
    st.stop()

with st.sidebar:
    st.header("Model")
    st.write(f"**Type:** {pretty(meta['model_type'])}")
    st.write(f"**API:** `{api_url}`")
    if meta.get("test_metrics"):
        st.subheader("Test-set performance")
        for name, value in meta["test_metrics"].items():
            st.metric(pretty(name.removeprefix("test_")), f"{value:.3f}")
    st.divider()
    st.caption(
        "For educational use only. Trained on 1994 census data that reflects historical "
        "inequities; predictions must not be used for real decisions about people."
    )

with st.form("features"):
    col1, col2 = st.columns(2)
    payload = {}

    with col1:
        st.subheader("Numeric")
        for name, spec in meta["numeric"].items():
            if name in SLIDER_FEATURES:
                payload[name] = st.slider(pretty(name), spec["min"], spec["max"], spec["default"])
            else:
                payload[name] = st.number_input(
                    pretty(name), min_value=spec["min"], max_value=spec["max"], value=spec["default"], step=100
                )

    with col2:
        st.subheader("Categorical")
        for name, spec in meta["categorical"].items():
            options = spec["options"]
            payload[name] = st.selectbox(pretty(name), options, index=options.index(spec["default"]))

    submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

if submitted:
    try:
        with st.spinner("Calling the model API..."):
            r = requests.post(f"{api_url}/predict", json=payload, timeout=TIMEOUT)
    except requests.RequestException as e:
        st.error(f"Request failed: {e}")
        st.stop()

    if r.status_code != 200:
        st.error(f"API returned {r.status_code}")
        st.json(r.json() if r.headers.get("content-type", "").startswith("application/json") else r.text)
        st.stop()

    result = r.json()
    probability = result["probability"]
    st.divider()
    left, right = st.columns(2)
    left.metric("Prediction", f"Income {result['label']}")
    right.metric("Probability of >$50K", f"{probability:.1%}")
    st.progress(probability)
    if result["prediction"] == 1:
        st.success("The model predicts this profile earns **more than $50K** per year.")
    else:
        st.info("The model predicts this profile earns **$50K or less** per year.")

    with st.expander("Request sent to the API"):
        st.json(payload)
