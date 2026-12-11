import altair as alt
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Model Performance | Titanic AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

FEATURES = ["pclass", "sex", "age", "fare"]

# Results from the completed Project 04 notebook (143 test records)
BASELINE_ACCURACY = 0.594
MODEL_ACCURACY = 0.797
CONFUSION_MATRIX = [[72, 13], [16, 42]]

TN, FP = CONFUSION_MATRIX[0]
FN, TP = CONFUSION_MATRIX[1]
TOTAL_TEST = TN + FP + FN + TP
PRECISION_SURVIVED = TP / (TP + FP)
RECALL_SURVIVED = TP / (TP + FN)

st.markdown("""
<style>
.stApp {
    background: radial-gradient(circle at top right, #162944 0%, #0b1628 48%, #07101d 100%);
    color: #f1f5f9;
}
.block-container {
    max-width: 1250px;
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
}
header[data-testid="stHeader"] {
    background: transparent;
}
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b1728 0%, #08111f 100%);
    border-right: 1px solid #26374e;
}
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    padding-top: 1.5rem;
}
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
h1, h2, h3 {
    color: #f8fafc !important;
}
p, label, span {
    color: #cbd5e1;
}
div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #152740, #101f34);
    border: 1px solid #2d425e;
    border-radius: 14px;
    padding: 16px 18px;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.22);
}
div[data-testid="stMetricValue"] {
    color: #f8fafc;
}
.performance-card {
    background: linear-gradient(125deg, #182d4a 0%, #102038 100%);
    border: 1px solid #354c69;
    border-radius: 18px;
    padding: 28px 32px;
    margin-bottom: 24px;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.28);
}
.eyebrow {
    color: #e6bd72;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-bottom: 6px;
}
.small-note {
    color: #b8c7d9;
    font-size: 15px;
    line-height: 1.6;
    margin: 0;
}
.section-card {
    background: #122136;
    border: 1px solid #2a3f5a;
    border-radius: 16px;
    padding: 20px;
}
.insight-box {
    background: rgba(230, 189, 114, 0.08);
    border: 1px solid rgba(230, 189, 114, 0.35);
    border-radius: 12px;
    padding: 14px 16px;
    color: #e2e8f0;
    font-size: 14px;
    line-height: 1.55;
    margin-top: 12px;
}
.footer {
    text-align: center;
    color: #8292a7;
    font-size: 12px;
    padding: 22px 0 6px;
    border-top: 1px solid #26374e;
    margin-top: 32px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


with st.sidebar:
    st.markdown("""
    <div class="brand-header">
        <div class="brand-title">🚢 TITANIC AI</div>
        <div class="brand-sub">Model Performance</div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()
    st.markdown("### Evaluation Summary")
    st.info(
        "Model: Decision Tree (max_depth=4)\n\n"
        f"Test Records: {TOTAL_TEST}\n\n"
        f"Test Accuracy: {MODEL_ACCURACY:.1%}\n\n"
        f"Baseline Accuracy: {BASELINE_ACCURACY:.1%}"
    )

nav_label, predictor_link, performance_link, _ = st.columns([0.9, 1.1, 1.4, 2.6], vertical_alignment="center")
with nav_label:
    st.caption("NAVIGATION")
with predictor_link:
    st.page_link("app.py", label="Predictor", icon="🚢")
with performance_link:
    st.page_link("pages/2_Model_Performance.py", label="Model Performance", icon="📊")

st.markdown("""
<div class="performance-card">
  <div class="eyebrow">TITANIC AI • MODEL INSIGHTS</div>
  <h1 style="margin: 0 0 8px 0;">Model Performance</h1>
  <p class="small-note">
    Review the Decision Tree classifier's test accuracy, confusion matrix breakdown,
    and the input features it relied on most.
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
m1, m2, m3, m4 = st.columns(4)
m1.metric("Test accuracy", f"{MODEL_ACCURACY:.1%}", f"+{(MODEL_ACCURACY - BASELINE_ACCURACY)*100:.1f} pp vs baseline")
m2.metric("Baseline accuracy", f"{BASELINE_ACCURACY:.1%}")
m3.metric("Survival precision", f"{PRECISION_SURVIVED:.1%}")
m4.metric("Survival recall", f"{RECALL_SURVIVED:.1%}")

st.caption(
    f"These evaluation figures are from the completed Project 04 test run "
    f"({TOTAL_TEST} test records). They are reference results, not a live re-evaluation."
)

st.divider()

st.subheader("Confusion matrix")
st.write(
    "Rows show the actual outcome and columns show the model's prediction "
    "(0 = Not Survived, 1 = Survived)."
)

cm_records = [
    {"Actual": "Not Survived (0)", "Predicted": "Not Survived (0)", "Count": TN, "Category": "True Negative", "Share": TN / TOTAL_TEST},
    {"Actual": "Not Survived (0)", "Predicted": "Survived (1)", "Count": FP, "Category": "False Positive", "Share": FP / TOTAL_TEST},
    {"Actual": "Survived (1)", "Predicted": "Not Survived (0)", "Count": FN, "Category": "False Negative", "Share": FN / TOTAL_TEST},
    {"Actual": "Survived (1)", "Predicted": "Survived (1)", "Count": TP, "Category": "True Positive", "Share": TP / TOTAL_TEST},
]
cm_df = pd.DataFrame(cm_records)

left, right = st.columns([1.25, 1], gap="large")

with left:
    base_cm = alt.Chart(cm_df).encode(
        x=alt.X(
            "Predicted:N",
            sort=["Not Survived (0)", "Survived (1)"],
            title="Predicted class",
            axis=alt.Axis(labelAngle=0, labelColor="#cbd5e1", titleColor="#f8fafc", labelFontSize=12, titleFontSize=13, titlePadding=10),
        ),
        y=alt.Y(
            "Actual:N",
            sort=["Not Survived (0)", "Survived (1)"],
            title="Actual class",
            axis=alt.Axis(labelColor="#cbd5e1", titleColor="#f8fafc", labelFontSize=12, titleFontSize=13, titlePadding=10),
        ),
    )

    heatmap = base_cm.mark_rect(cornerRadius=8, stroke="#0b1728", strokeWidth=4).encode(
        color=alt.Color(
            "Count:Q",
            scale=alt.Scale(domain=[0, 40, 80], range=["#1b3554", "#3b82f6", "#e6bd72"]),
            legend=None,
        ),
        tooltip=[
            alt.Tooltip("Category:N", title="Outcome"),
            alt.Tooltip("Actual:N", title="Actual"),
            alt.Tooltip("Predicted:N", title="Predicted"),
            alt.Tooltip("Count:Q", title="Passengers"),
            alt.Tooltip("Share:Q", title="Test Share", format=".1%"),
        ],
    )

    text_color = alt.condition(
        alt.datum.Count >= 40,
        alt.value("#0b1728"),
        alt.value("#f8fafc"),
    )

    count_text = base_cm.mark_text(fontSize=24, fontWeight="bold", dy=-10).encode(
        text="Count:Q",
        color=text_color,
    )

    sub_text = base_cm.mark_text(fontSize=12, dy=14).encode(
        text="Category:N",
        color=text_color,
    )

    cm_chart = (
        (heatmap + count_text + sub_text)
        .properties(
            title=alt.TitleParams(
                text="Titanic Survival — Confusion Matrix",
                color="#e6bd72",
                fontSize=16,
                anchor="start",
                offset=12,
            ),
            height=340,
            background="#122136",
            padding={"left": 16, "right": 16, "top": 16, "bottom": 12},
            usermeta={"embedOptions": {"renderer": "svg"}},
        )
        .configure_view(strokeWidth=0)
    )
    st.altair_chart(cm_chart, width="stretch")

with right:
    st.markdown("#### Breakdown")
    r1c1, r1c2 = st.columns(2)
    r1c1.metric("True Negatives", f"{TN}", "Correct non-survivors", delta_color="off")
    r1c2.metric("True Positives", f"{TP}", "Correct survivors", delta_color="off")

    r2c1, r2c2 = st.columns(2)
    r2c1.metric("False Positives", f"{FP}", "Over-predicted", delta_color="off")
    r2c2.metric("False Negatives", f"{FN}", "Missed survivors", delta_color="off")

    st.markdown(
        f"""
        <div class="insight-box">
            <b>{TN + TP} of {TOTAL_TEST}</b> test passengers ({MODEL_ACCURACY:.1%}) were
            classified correctly, compared with <b>{FP + FN}</b> misclassifications
            ({FP} false positives and {FN} false negatives).
        </div>
        """,
        unsafe_allow_html=True,
    )

st.divider()

st.subheader("Feature importance")
st.write(
    "Feature importance shows how much each input feature contributed to the "
    "Decision Tree's splitting decisions. It does not establish causation."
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
        feature_labels = {
            "sex": "Gender (sex)",
            "pclass": "Passenger Class (pclass)",
            "age": "Age (age)",
            "fare": "Ticket Fare (fare)",
        }
        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Label": [feature_labels.get(f, f) for f in feature_names],
            "Importance": importances,
        }).sort_values("Importance", ascending=False).reset_index(drop=True)
        importance_df["Share"] = importance_df["Importance"].map(lambda v: f"{v:.1%}")

        c1, c2 = st.columns([1.3, 1], gap="large")

        with c1:
            bars = alt.Chart(importance_df).mark_bar(
                cornerRadiusTopRight=6,
                cornerRadiusBottomRight=6,
                height=34,
            ).encode(
                x=alt.X(
                    "Importance:Q",
                    title="Importance score",
                    scale=alt.Scale(domain=[0, max(0.65, float(importance_df["Importance"].max()) * 1.18)]),
                    axis=alt.Axis(
                        labelColor="#cbd5e1",
                        titleColor="#f8fafc",
                        gridColor="#26374e",
                        format=".2f",
                    ),
                ),
                y=alt.Y(
                    "Label:N",
                    sort="-x",
                    title="",
                    axis=alt.Axis(labelColor="#f1f5f9", labelFontSize=12, labelLimit=180),
                ),
                color=alt.Color(
                    "Importance:Q",
                    scale=alt.Scale(range=["#5b84b1", "#d5a84f", "#f0cb7c"]),
                    legend=None,
                ),
                tooltip=[
                    alt.Tooltip("Label:N", title="Feature"),
                    alt.Tooltip("Importance:Q", title="Importance", format=".3f"),
                    alt.Tooltip("Share:N", title="Relative Share"),
                ],
            )

            bar_labels = alt.Chart(importance_df).mark_text(
                align="left",
                baseline="middle",
                dx=8,
                color="#f8fafc",
                fontSize=12,
                fontWeight="bold",
            ).encode(
                x="Importance:Q",
                y=alt.Y("Label:N", sort="-x"),
                text=alt.Text("Importance:Q", format=".3f"),
            )

            imp_chart = (
                (bars + bar_labels)
                .properties(
                    title=alt.TitleParams(
                        text="Decision Tree Feature Importance",
                        color="#e6bd72",
                        fontSize=16,
                        anchor="start",
                        offset=12,
                    ),
                    height=300,
                    background="#122136",
                    padding={"left": 16, "right": 24, "top": 16, "bottom": 12},
                    usermeta={"embedOptions": {"renderer": "svg"}},
                )
                .configure_view(strokeWidth=0)
            )
            st.altair_chart(imp_chart, width="stretch")

        with c2:
            display_df = importance_df[["Label", "Importance", "Share"]].rename(
                columns={"Label": "Feature", "Share": "Contribution"}
            )
            st.dataframe(
                display_df.style.format({"Importance": "{:.3f}"}),
                hide_index=True,
                width="stretch",
            )
            st.caption(
                "Values are calculated live from the loaded model.joblib file."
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

st.markdown("""
<div class="footer">
  <b>TITANIC AI</b> • Model Performance Dashboard • Educational demonstration using historical Titanic data
</div>
""", unsafe_allow_html=True)
