import joblib
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------------
# Page setup
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Salary Predictor",
    page_icon="💼",
    layout="wide",
)

# Change these to personalise the app
AUTHOR_NAME = "Your Name"
LINKEDIN_URL = "https://www.linkedin.com/in/your-profile"
GITHUB_URL = "https://github.com/your-username"
CURRENCY = ""  # e.g. "$" or "₹" - use whatever your training data was in

# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Manrope:wght@400;500;600;700&display=swap');

    :root {
        --ink: #12263A;
        --ink-soft: #5B6B7B;
        --paper: #F5F7FA;
        --card: #FFFFFF;
        --line: #E1E7EE;
        --teal: #0E9F8E;
        --teal-dark: #0A7A6D;
        --mint: #7FE3D0;
    }

    html, body, [class*="css"], .stApp {
        font-family: 'Manrope', sans-serif;
        color: var(--ink);
    }
    .stApp { background: var(--paper); }

    /* hide default chrome */
    #MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
    .block-container { padding-top: 2.5rem; padding-bottom: 2rem; max-width: 1100px; }

    /* hero */
    .hero h1 {
        font-family: 'Fraunces', serif;
        font-weight: 700;
        font-size: 3rem;
        line-height: 1.1;
        letter-spacing: -0.02em;
        margin: 0 0 0.6rem 0;
        color: var(--ink);
    }
    .hero p {
        font-size: 1.05rem;
        color: var(--ink-soft);
        max-width: 560px;
        margin: 0 0 1.2rem 0;
    }
    .chips span {
        display: inline-block;
        background: #E3F4F1;
        color: var(--teal-dark);
        font-size: 0.8rem;
        font-weight: 600;
        padding: 0.3rem 0.75rem;
        border-radius: 999px;
        margin: 0 0.4rem 0.4rem 0;
    }

    /* form card (the left column) */
    div[data-testid="stColumn"]:first-child > div[data-testid="stVerticalBlock"] {
        background: var(--card);
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 1.6rem 1.6rem 1.2rem 1.6rem;
        box-shadow: 0 1px 2px rgba(18, 38, 58, 0.04);
    }

    label, .stNumberInput label, .stSelectbox label {
        font-weight: 600 !important;
        color: var(--ink) !important;
        font-size: 0.9rem !important;
    }
    div[data-baseweb="input"], div[data-baseweb="select"] > div {
        border-radius: 8px !important;
        border-color: var(--line) !important;
        background: #FBFCFD !important;
    }
    div[data-baseweb="input"]:focus-within, div[data-baseweb="select"] > div:focus-within {
        border-color: var(--teal) !important;
        box-shadow: 0 0 0 3px rgba(14, 159, 142, 0.18) !important;
    }

    /* button */
    div.stButton > button {
        width: 100%;
        background: var(--teal);
        color: #fff;
        font-weight: 700;
        font-size: 1rem;
        border: none;
        border-radius: 10px;
        padding: 0.8rem 1rem;
        margin-top: 0.6rem;
        transition: background 0.15s ease, transform 0.1s ease;
    }
    div.stButton > button:hover { background: var(--teal-dark); color: #fff; }
    div.stButton > button:active { transform: scale(0.99); }
    div.stButton > button:focus-visible { outline: 3px solid var(--mint); outline-offset: 2px; }

    /* result panel - the one bold element */
    .result {
        background: var(--ink);
        color: #fff;
        border-radius: 14px;
        padding: 2rem 1.8rem;
        min-height: 330px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    .result .small { color: #9FB3C8; font-size: 0.9rem; font-weight: 500; margin-bottom: 0.4rem; }
    .result .amount {
        font-family: 'Fraunces', serif;
        font-weight: 700;
        font-size: 3.4rem;
        letter-spacing: -0.02em;
        line-height: 1.05;
        color: var(--mint);
        word-break: break-word;
    }
    .result .period { color: #9FB3C8; font-size: 0.9rem; margin-top: 0.3rem; }
    .result .empty-title { font-family: 'Fraunces', serif; font-size: 1.6rem; font-weight: 600; margin-bottom: 0.5rem; }
    .result .empty-text { color: #9FB3C8; line-height: 1.55; }
    .summary {
        margin-top: 1.5rem;
        padding-top: 1.1rem;
        border-top: 1px solid rgba(255, 255, 255, 0.14);
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.8rem 1.2rem;
    }
    .summary div span { display: block; font-size: 0.75rem; color: #9FB3C8; }
    .summary div b { font-size: 0.95rem; font-weight: 600; }

    /* footer */
    .foot { margin-top: 2rem; color: var(--ink-soft); font-size: 0.85rem; }
    .foot a { color: var(--teal-dark); font-weight: 600; text-decoration: none; margin-right: 1rem; }
    .foot a:hover { text-decoration: underline; }

    @media (max-width: 700px) {
        .hero h1 { font-size: 2.2rem; }
        .result .amount { font-size: 2.6rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Load model artifacts (cached so they load once)
# ----------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    scaler = joblib.load("scaler.pkl")
    model = joblib.load("salary_model.pkl")
    feature_cols = joblib.load("feature_columns.pkl")
    return scaler, model, feature_cols


scaler, model, feature_cols = load_artifacts()

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>What should this role pay?</h1>
        <p>Enter a candidate's profile and a machine learning model trained on
        real salary data estimates their annual pay.</p>
        <div class="chips">
            <span>Machine learning</span>
            <span>Built with scikit-learn</span>
            <span>Live in Streamlit</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.write("")

# ----------------------------------------------------------------------------
# Inputs (left) and result (right)
# ----------------------------------------------------------------------------
edu_map = {
    "High School": 0,
    "Bachelor's": 1,
    "Master's": 2,
    "PhD": 3,
}
job_col_map = {
    "Junior / Entry": "Job_Level_Junior/Entry",
    "Mid": "Job_Level_Mid",
    "Senior / Manager": "Job_Level_Senior/Manager",
}

left, right = st.columns([1.05, 1], gap="large")

with left:
    c1, c2 = st.columns(2)
    with c1:
        age = st.number_input("Age", min_value=18, max_value=70, value=28)
    with c2:
        exp = st.number_input(
            "Years of experience", min_value=0.0, max_value=45.0, value=3.0, step=0.5
        )

    edu_label = st.selectbox("Education level", list(edu_map.keys()), index=1)
    c3, c4 = st.columns(2)
    with c3:
        gender = st.selectbox("Gender", ["Female", "Male"])
    with c4:
        job_level = st.selectbox("Job level", list(job_col_map.keys()))

    predict = st.button("Estimate salary")

# Build 1-row DataFrame matching exact training columns
input_df = pd.DataFrame(0.0, index=[0], columns=feature_cols)

if "Age" in input_df.columns:
    input_df["Age"] = age
if "Years of Experience" in input_df.columns:
    input_df["Years of Experience"] = exp
if "Education Level" in input_df.columns:
    input_df["Education Level"] = edu_map[edu_label]
if "Gender_Male" in input_df.columns and gender == "Male":
    input_df["Gender_Male"] = 1.0

selected_job_col = job_col_map[job_level]
if selected_job_col in input_df.columns:
    input_df[selected_job_col] = 1.0

if predict:
    input_scaled = scaler.transform(input_df)
    pred = model.predict(input_scaled)[0]
    st.session_state["result"] = {
        "pred": float(pred),
        "age": age,
        "exp": exp,
        "edu": edu_label,
        "gender": gender,
        "job": job_level,
    }

with right:
    res = st.session_state.get("result")
    if res is None:
        st.markdown(
            """
            <div class="result">
                <div class="empty-title">Your estimate appears here</div>
                <div class="empty-text">Fill in the profile on the left, then
                select <b>Estimate salary</b>.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="result">
                <div class="small">Estimated annual salary</div>
                <div class="amount">{CURRENCY}{res['pred']:,.0f}</div>
                <div class="period">per year, based on the profile entered</div>
                <div class="summary">
                    <div><span>Age</span><b>{res['age']}</b></div>
                    <div><span>Experience</span><b>{res['exp']:g} years</b></div>
                    <div><span>Education</span><b>{res['edu']}</b></div>
                    <div><span>Job level</span><b>{res['job']}</b></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ----------------------------------------------------------------------------
# Footer
# ----------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="foot">
        <a href="{LINKEDIN_URL}" target="_blank">LinkedIn</a>
        <a href="{GITHUB_URL}" target="_blank">GitHub</a>
        Built by {AUTHOR_NAME}. Estimates come from a statistical model and are not offers.
    </div>
    """,
    unsafe_allow_html=True,
)
