import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

st.set_page_config(
    page_title="Model Performance | Titanic AI",
    page_icon="📊",
    layout="wide"
)

FEATURES = ["pclass", "sex", "age", "fare"]

# Results from the completed Project 04 notebook
BASELINE_ACCURACY = 0.594
MODEL_ACCURACY = 0.797
CONFUSION_MATRIX = [[72, 13], [16, 42]]

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #07111f 0%, #101d32 55%, #0a1424 100%);
    color: #f1f5f9;
}
.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}
header[data-testid="stHeader"] { background: transparent; }
h1, h2, h3 { color: #f8fafc !important; }
p, label, span { color: #cbd5e1; }
div[data-testid="stMetric"] {
    background: #14243a;
    border: 1px solid #2d4059;
    border-radius: 15px;
    padding: 18px;
}
.performance-card {
    background: linear-gradient(120deg, #172b46, #102038);
    border: 1px solid #344963;
    border-radius: 18px;
    padding: 26px;
    margin-bottom: 22px;
}
.eyebrow {
    color: #e6bd72;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 3px;
}
.small-note {
    color: #aebdd0;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)


nav_label, predictor_link, performance_link = st.columns([0.8, 1, 1])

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


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


st.markdown("""
<div class="performance-card">
  <div class="eyebrow">TITANIC AI • MODEL INSIGHTS</div>
  <h1>Model Performance</h1>
  <p class="small-note">
    Review the Decision Tree model's test results, classification
    errors and the features it relied on.
  </p>
</div>
""", unsafe_allow_html=True)

try:
    model = load_model()
except FileNotFoundError:
    st.error("model.joblib was not found. Place it in the main project folder.")
    st.stop()
except Exception as error:
    st.error(f"Could not load the model: {error}")
    st.stop()

st.subheader("Performance overview")
m1, m2, m3 = st.columns(3)
m1.metric("Test accuracy", f"{MODEL_ACCURACY:.1%}")
m2.metric("Baseline accuracy", f"{BASELINE_ACCURACY:.1%}")
m3.metric("Above baseline", f"+{(MODEL_ACCURACY - BASELINE_ACCURACY)*100:.1f} pp")

st.caption(
    "These evaluation figures are from the completed Project 04 test run "
    "(143 test records). They are reference results, not a live re-evaluation."
)

st.divider()

st.subheader("Confusion matrix")
st.write(
    "Rows show the actual class and columns show the model's predicted class. "
    "Class 0 means Not Survived; class 1 means Survived."
)

cm = pd.DataFrame(
    CONFUSION_MATRIX,
    index=["Actual: Not Survived", "Actual: Survived"],
    columns=["Predicted: Not Survived", "Predicted: Survived"]
)

left, right = st.columns([1.25, 1])

with left:
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        linewidths=1,
        linecolor="#d7e0ea",
        cbar=False,
        ax=ax
    )
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title("Titanic Survival — Confusion Matrix")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("#e6bd72")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with right:
    st.markdown("#### How to read it")
    st.metric("Correctly identified non-survivors", "72")
    st.metric("Correctly identified survivors", "42")
    st.metric("Incorrect predictions", "29")
    st.info(
        "The model correctly classified 72 passengers who did not survive "
        "and 42 passengers who survived in this test set."
    )

st.divider()

st.subheader("Feature importance")
st.write(
    "Feature importance indicates how much each input feature contributed "
    "to the Decision Tree's splitting decisions. It does not show causation."
)

try:
    importances = model.feature_importances_
    feature_names = FEATURES

    if len(importances) != len(feature_names):
        st.warning(
            "The saved model's feature count does not match the four expected "
            "Project 04 features. Check that you copied the correct model.joblib."
        )
    else:
        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importances
        }).sort_values("Importance", ascending=False)

        c1, c2 = st.columns([1.2, 1])

        with c1:
            fig, ax = plt.subplots(
            figsize=(7, 4.5),
            facecolor="#14243a"
            )

            ax.set_facecolor("#14243a")

            sns.barplot(
                data=importance_df,
                x="Importance",
                y="Feature",
                color="#d5a84f",
                ax=ax
            )

            ax.set_title(
                "Decision Tree Feature Importance",
                color="#e6bd72"
            )

            ax.set_xlabel("Importance score", color="white")
            ax.set_ylabel("", color="white")
            ax.tick_params(colors="white")

            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with c2:
            st.dataframe(
                importance_df.style.format({"Importance": "{:.3f}"}),
                hide_index=True,
                use_container_width=True
            )
            st.caption(
                "Values are calculated from the model.joblib file loaded by this app."
            )
except AttributeError:
    st.warning(
        "Feature importance is unavailable for this saved model. "
        "Confirm that model.joblib contains the Project 04 Decision Tree."
    )

st.divider()

st.subheader("Interpretation and limitations")
st.markdown("""
- The depth-4 Decision Tree achieved **79.7% test accuracy**, compared with
  **59.4% baseline accuracy** in the Project 04 run.
- The confusion matrix shows both correct predictions and two kinds of
  classification errors.
- Feature importance describes how the fitted tree used its input variables;
  it does not establish that any feature caused survival.
- These results come from one train-test split and a historical dataset.
  They should not be treated as a guarantee of performance on new populations.
- The Project 04 depth comparison selected the highest score using the same
  test set across several depths. A separate validation set or cross-validation
  would provide a more reliable model-selection estimate.
""")

st.caption(
    "TITANIC AI • First Machine Learning Classifier • Educational demonstration"
)
