
import streamlit as st
import pandas as pd
import joblib

# ----------------------------------
# PAGE CONFIGURATION
# ----------------------------------

st.set_page_config(
    page_title="Titanic AI | Survival Predictor",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded"
)

FEATURES = ["pclass", "sex", "age", "fare"]

# ----------------------------------
# CUSTOM CSS
# ----------------------------------

st.markdown("""
<style>

/* Main background */
.stApp {
    background: radial-gradient(circle at top right, #162944 0%, #0b1628 48%, #07101d 100%);
    color: #f1f5f9;
}

/* Main content */
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1250px;
}

/* Hide default Streamlit header */
header[data-testid="stHeader"] {
    background: transparent;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b1728 0%, #08111f 100%);
    border-right: 1px solid #26374e;
}

section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    padding-top: 1.5rem;
}

/* Top navigation pills */
a[data-testid="stPageLink-NavLink"] {
    background: #122238;
    border: 1px solid #2b405c;
    border-radius: 10px;
    padding: 0.45rem 0.9rem;
    transition: all 0.2s ease;
}

a[data-testid="stPageLink-NavLink"]:hover {
    border-color: #e6bd72;
    background: #182c48;
}

.brand-header {
    padding: 0.25rem 0 0.5rem;
}

.brand-title {
    font-size: 1.25rem;
    font-weight: 800;
    letter-spacing: 0.06em;
    color: #f8fafc;
    margin: 0;
}

.brand-sub {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.18em;
    color: #e6bd72;
    text-transform: uppercase;
    margin-top: 2px;
}

/* Headings */
h1, h2, h3 {
    color: #f8fafc !important;
}

/* Normal text */
p, label, span {
    color: #cbd5e1;
}

/* Hero section */
.hero {
    background: linear-gradient(
        125deg,
        #182d4a 0%,
        #102038 100%
    );
    padding: 32px;
    border-radius: 18px;
    border: 1px solid #354c69;
    margin-bottom: 24px;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.28);
}

.hero-title {
    font-size: 36px;
    font-weight: 800;
    color: #ffffff;
    margin: 6px 0 10px;
}

.hero-subtitle {
    font-size: 15px;
    color: #b8c7d9;
    line-height: 1.65;
}

/* Small label */
.eyebrow {
    color: #e6bd72;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 3px;
    text-transform: uppercase;
}

/* Cards */
div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #152740, #101f34);
    border: 1px solid #2d425e;
    border-radius: 14px;
    padding: 18px;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.22);
}

/* Input containers */
div[data-testid="stForm"] {
    background: #14243a;
    border: 1px solid #2d4059;
    border-radius: 16px;
    padding: 20px;
}

/* Buttons */
.stButton > button,
div[data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(
        90deg,
        #d5a84f,
        #f0cb7c
    );
    color: #101b2c !important;
    border: none;
    border-radius: 10px;
    font-weight: 800;
    min-height: 48px;
    width: 100%;
    transition: 0.25s ease;
}

.stButton > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover {
    background: #ffe0a0;
    transform: translateY(-2px);
}

.stButton > button p,
.stButton > button span,
div[data-testid="stFormSubmitButton"] > button p,
div[data-testid="stFormSubmitButton"] > button span {
    color: #101b2c !important;
    font-weight: 800;
}

/* Result card */
.result-card {
    background: linear-gradient(
        135deg,
        #182e48,
        #102039
    );
    border: 1px solid #52657e;
    border-radius: 18px;
    padding: 28px;
    margin-top: 16px;
    margin-bottom: 18px;
    text-align: center;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.25);
}

.result-card.survived {
    border-color: #34d399;
    box-shadow: 0 10px 28px rgba(16, 185, 129, 0.14);
}

.result-card.not-survived {
    border-color: #f87171;
    box-shadow: 0 10px 28px rgba(248, 113, 113, 0.14);
}

.result-label {
    color: #e6bd72;
    font-size: 13px;
    letter-spacing: 2px;
    font-weight: 700;
}

.result-value {
    font-size: 32px;
    font-weight: 800;
    color: white;
    margin: 12px 0;
}

.result-note {
    color: #bdc9d8;
    font-size: 14px;
}

/* Footer */
.footer {
    text-align: center;
    color: #8292a7;
    font-size: 12px;
    padding: 25px 0 5px;
    border-top: 1px solid #26374e;
    margin-top: 40px;
}

</style>
""", unsafe_allow_html=True)


# ----------------------------------
# LOAD MACHINE LEARNING MODEL
# ----------------------------------

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


@st.cache_resource
def load_features():
    return joblib.load("features.joblib")


try:
    model = load_model()
    saved_features = load_features()

    if saved_features != FEATURES:
        st.error("Model feature order mismatch.")
        st.stop()

except FileNotFoundError:
    st.error("Model files not found. Please check your project folder.")
    st.stop()

except Exception as error:
    st.error(f"Unable to load model: {error}")
    st.stop()


# ----------------------------------
# SIDEBAR
# ----------------------------------

with st.sidebar:

    st.markdown("""
    <div class="brand-header">
        <div class="brand-title">🚢 TITANIC AI</div>
        <div class="brand-sub">Survival Intelligence</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### Passenger Details")

    with st.form("passenger_form"):

        pclass = st.selectbox(
            "Passenger Class",
            [1, 2, 3],
            format_func=lambda x: {
                1: "1st Class",
                2: "2nd Class",
                3: "3rd Class"
            }[x]
        )

        sex = st.radio(
            "Gender",
            ["Female", "Male"],
            horizontal=True
        )

        age = st.slider(
            "Passenger Age",
            min_value=1,
            max_value=80,
            value=30
        )

        fare = st.slider(
            "Ticket Fare",
            min_value=0,
            max_value=500,
            value=30
        )

        submitted = st.form_submit_button(
            "✦ PREDICT SURVIVAL"
        )

    st.divider()

    st.markdown("### About the Model")

    st.info(
        "Decision Tree Classifier\n\n"
        "Dataset: Titanic\n\n"
        "Features: 4\n\n"
        "Task: Binary Classification"
    )


# ----------------------------------
# PAGE NAVIGATION
# ----------------------------------

nav_label, predictor_link, performance_link, _ = st.columns([0.9, 1.1, 1.4, 2.6], vertical_alignment="center")

with nav_label:
    st.caption("NAVIGATION")

with predictor_link:
    st.page_link("app.py", label="Predictor", icon="🚢")

with performance_link:
    st.page_link(
        "pages/2_Model_Performance.py",
        label="Model Performance",
        icon="📊"
    )


# ----------------------------------
# MAIN HERO SECTION
# ----------------------------------

st.markdown("""
<div class="hero">
<div class="eyebrow">MACHINE LEARNING • PREDICTION SYSTEM</div>
<div class="hero-title">Titanic Survival Predictor</div>
<div class="hero-subtitle">
Explore historical passenger information and discover
what your trained Machine Learning model predicts
about passenger survival.
</div>
</div>
""", unsafe_allow_html=True)


# ----------------------------------
# DASHBOARD METRICS
# ----------------------------------

st.markdown("### Model Overview")

c1, c2, c3 = st.columns(3)

with c1:
    st.metric(
        "Algorithm",
        "Decision Tree"
    )

with c2:
    st.metric(
        "Input Features",
        "04"
    )

with c3:
    st.metric(
        "Classification",
        "Binary"
    )


# ----------------------------------
# PASSENGER INPUT SUMMARY
# ----------------------------------

st.markdown("### Passenger Information")

a, b, c, d = st.columns(4)

with a:
    st.metric("Class", f"{pclass} Class")

with b:
    st.metric("Gender", sex)

with c:
    st.metric("Age", f"{age} Years")

with d:
    st.metric("Fare", f"{fare:.2f}")


# ----------------------------------
# PREDICTION
# ----------------------------------

if submitted:

    sex_value = 1 if sex == "Female" else 0

    input_data = pd.DataFrame(
        [[pclass, sex_value, age, fare]],
        columns=FEATURES
    )

    try:

        prediction = model.predict(input_data)[0]

        classes = list(model.classes_)

        survival_index = classes.index(1)

        probability = model.predict_proba(
            input_data
        )[0][survival_index]

        st.markdown("---")

        st.markdown("## ✦ Prediction Analysis")

        if prediction == 1:

            result = "Passenger Survived"
            emoji = "⚓"
            note = "The model predicts a survival outcome."
            status_class = "survived"

        else:

            result = "Passenger Did Not Survive"
            emoji = "🌊"
            note = "The model predicts a non-survival outcome."
            status_class = "not-survived"

        
        st.markdown(
        f"""<div class="result-card {status_class}">
        <div class="result-label">MACHINE LEARNING RESULT</div>
        <div class="result-value">{emoji} {result}</div>
        <div class="result-note">{note}</div>
        </div>""",
        unsafe_allow_html=True
        )


        st.markdown("### Estimated Survival Probability")

        prob_col1, prob_col2 = st.columns(2)
        prob_col1.metric("Survival Probability", f"{probability:.1%}")
        prob_col2.metric("Non-Survival Probability", f"{1 - probability:.1%}")

        st.progress(float(probability))

        st.caption(
            "This is a model-generated probability, "
            "not a guarantee of an actual outcome."
        )

        with st.expander("View prediction input data"):

            st.dataframe(
                input_data,
                width="stretch",
                hide_index=True,
            )

    except Exception as error:

        st.error(f"Prediction error: {error}")


else:

    st.info(
        "👈 Enter passenger details in the sidebar "
        "and click Predict Survival to generate a prediction."
    )



# ----------------------------------
# FOOTER
# ----------------------------------

st.markdown("""
<div class="footer">
<b>TITANIC AI</b> | FIRST MACHINE LEARNING CLASSIFIER
<br><br>
Built with Python • Streamlit • Scikit-Learn
<br>
Educational demonstration using historical Titanic data.
</div>
""", unsafe_allow_html=True)
