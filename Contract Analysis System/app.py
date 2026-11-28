import streamlit as st
import pandas as pd
import json, re, io
import fitz
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

st.set_page_config(page_title="Contract Analysis", layout="wide")
st.title("NLP Based Contract Analysis System")
st.warning("Decision support only. Not legal advice.")


@st.cache_resource
def train_model():
    with open("CUAD_v1.json", encoding="utf-8") as f:
        data = json.load(f)["data"]

    mapping = {
        "Termination": ["termination", "notice period to terminate",
                        "expiration date", "renewal term"],
        "Penalties": ["liquidated damages"],
        "Liability": ["cap on liability", "uncapped liability"],
        "Confidentiality": ["confidentiality"],
        "Indemnity": ["indemnification"],
        "Payment": ["payment terms"],
        "Dispute Resolution": ["governing law", "jurisdiction", "arbitration"]
    }

    samples, labels = [], []

    for contract in data:
        for para in contract["paragraphs"]:
            for qa in para["qas"]:
                q = qa["question"].lower()
                category = next(
                    (c for c, words in mapping.items()
                     if any(w in q for w in words)), None)

                for ans in qa.get("answers", []):
                    text = ans.get("text", "").strip()
                    if category and len(text.split()) >= 4:
                        samples.append(text)
                        labels.append(category)

    counts = pd.Series(labels).value_counts()
    keep = counts[counts >= 2].index
    samples, labels = zip(*[
        (x, y) for x, y in zip(samples, labels) if y in keep
    ])

    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), max_features=15000),
        LogisticRegression(max_iter=500, class_weight="balanced")
    )

    metrics = None
    try:
        x1, x2, y1, y2 = train_test_split(
            list(samples), list(labels), test_size=0.25,
            random_state=42, stratify=list(labels))
        model.fit(x1, y1)
        metrics = classification_report(
            y2, model.predict(x2), output_dict=True,
            zero_division=0)
    except ValueError:
        pass

    model.fit(list(samples), list(labels))
    return model, metrics, len(samples)

try:
    model, metrics, total = train_model()
    st.success(f"CUAD loaded! Training samples: {total}")
except Exception as e:
    st.error(f"Error: {e}")
    st.stop()


def extract(file):
    content = file.read()
    if file.name.endswith(".pdf"):
        doc = fitz.open(stream=content, filetype="pdf")
        return [(i+1, p.get_text()) for i, p in enumerate(doc)]
    if file.name.endswith(".docx"):
        doc = Document(io.BytesIO(content))
        return [(i+1, p.text) for i, p in enumerate(doc.paragraphs)]
    return [(i+1, line) for i, line in
            enumerate(content.decode("utf-8", errors="ignore").splitlines())]


def risk_check(text):
    rules = {
        "HIGH": ["unlimited liability", "without prior notice",
                 "waive all rights", "immediate termination"],
        "MEDIUM": ["liquidated damages", "automatic renewal",
                   "without cause", "late payment"]
    }
    for level in ["HIGH", "MEDIUM"]:
        found = [w for w in rules[level] if w in text.lower()]
        if found:
            return level, "Triggered by: " + ", ".join(found)
    return "LOW", "No configured risk trigger found."


st.header("Upload Contract")
file = st.file_uploader("Upload PDF, DOCX or TXT",
                        type=["pdf", "docx", "txt"])

if file:
    results = []
    for page, content in extract(file):
        for sentence in re.split(r'(?<=[.!?])\s+|\n+', content):
            sentence = sentence.strip()
            if len(sentence.split()) >= 5:
                category = model.predict([sentence])[0]
                risk, reason = risk_check(sentence)
                results.append({
                    "Category": category,
                    "Supporting Text": sentence,
                    "Risk": risk,
                    "Location": page,
                    "Explanation": reason,
                    "Human Review": "Pending"
                })

    df = pd.DataFrame(results)
    st.header("Contract Analysis Results")

    if not df.empty:
        a, b, c = st.columns(3)
        a.metric("Total Clauses", len(df))
        b.metric("High Risk", sum(df.Risk == "HIGH"))
        c.metric("Medium Risk", sum(df.Risk == "MEDIUM"))

        st.dataframe(df, use_container_width=True)

        st.subheader("Human Review")
        reviewed = st.data_editor(
            df, use_container_width=True,
            disabled=["Category", "Supporting Text",
                      "Risk", "Location", "Explanation"]
        )

        st.download_button(
            "Download Contract Report",
            reviewed.to_csv(index=False),
            "contract_report.csv"
        )
    else:
        st.info("No matching clauses found.")


st.header("Model Evaluation")
if metrics:
    a, b, c = st.columns(3)
    a.metric("Precision", round(metrics["macro avg"]["precision"], 3))
    b.metric("Recall", round(metrics["macro avg"]["recall"], 3))
    c.metric("F1 Score", round(metrics["macro avg"]["f1-score"], 3))
else:
    st.info("Not enough annotated examples for holdout evaluation.")