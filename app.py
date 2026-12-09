"""
app.py - Streamlit web app for Financial News Sentiment Classification.
Run locally:  streamlit run app.py
"""
import json
import joblib
import pandas as pd
import streamlit as st

from preprocess import clean_text

st.set_page_config(page_title="Financial Sentiment Classifier", page_icon="📈", layout="centered")

COLORS = {"positive": "#2e7d32", "neutral": "#546e7a", "negative": "#c62828"}
ICONS = {"positive": "📈", "neutral": "➖", "negative": "📉"}
EXAMPLES = {
    "Positive": "Net sales increased by 18% to EUR 52 million and operating profit rose strongly.",
    "Negative": "The company reported a net loss and will lay off 200 employees due to weak demand.",
    "Neutral": "The company will publish its interim report on 15 August at its head office.",
}


@st.cache_resource
def load_artifacts():
    model = joblib.load("models/model.pkl")
    vectorizer = joblib.load("models/vectorizer.pkl")
    with open("models/metrics.json") as f:
        meta = json.load(f)
    return model, vectorizer, meta


model, vectorizer, meta = load_artifacts()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("About the model")
    st.write(f"**Algorithm:** {meta['best_model']}")
    st.write("**Features:** TF-IDF (unigrams + bigrams)")
    st.write("**Dataset:** Financial PhraseBank (4,840 sentences)")
    m = meta["metrics"]
    st.metric("Test accuracy", f"{m['Accuracy']:.1%}")
    st.metric("Macro F1-score", f"{m['F1 (macro)']:.1%}")
    st.caption("Classes: negative · neutral · positive")

# --------------------------------------------------------------------- main
st.title("📈 Financial News Sentiment Classifier")
st.write("Paste a sentence from financial news. The model predicts whether it is "
         "**positive**, **neutral** or **negative** from an investor's point of view.")

if "text" not in st.session_state:
    st.session_state["text"] = ""

st.write("Try an example:")
cols = st.columns(len(EXAMPLES))
for col, (name, sentence) in zip(cols, EXAMPLES.items()):
    if col.button(name, use_container_width=True):
        st.session_state["text"] = sentence

user_text = st.text_area("Financial sentence", key="text", height=130,
                         placeholder="e.g. Operating profit rose to EUR 13.1 mn from EUR 8.7 mn ...")

if st.button("Predict", type="primary"):
    if not user_text.strip():
        st.warning("Please enter some text first.")
    else:
        cleaned = clean_text(user_text)
        if not cleaned:
            st.warning("After cleaning, no meaningful words were left. Please enter a longer sentence.")
        else:
            vec = vectorizer.transform([cleaned])
            label = model.predict(vec)[0]
            st.markdown(
                f"<div style='padding:18px;border-radius:12px;background:{COLORS[label]}1A;"
                f"border:2px solid {COLORS[label]};text-align:center'>"
                f"<span style='font-size:15px'>Predicted sentiment</span><br>"
                f"<span style='font-size:34px;font-weight:700;color:{COLORS[label]}'>"
                f"{ICONS[label]} {label.upper()}</span></div>", unsafe_allow_html=True)

            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(vec)[0]
                prob_df = pd.DataFrame({"Class": model.classes_, "Probability": probs}) \
                            .sort_values("Probability", ascending=False)
                st.subheader("Confidence scores")
                for _, r in prob_df.iterrows():
                    st.write(f"**{r['Class'].capitalize()}** - {r['Probability']:.1%}")
                    st.progress(float(r["Probability"]))
            with st.expander("See the cleaned text the model actually used"):
                st.code(cleaned)

st.divider()
st.caption("NLP semester project · Multiclass text classification with scikit-learn and Streamlit")
