from pathlib import Path
import re
import joblib
import pandas as pd
from flask import Flask, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
DATA_PATH = BASE_DIR / "data" / "news_dataset.csv"

app = Flask(__name__)

def build_demo_model():
    """Train a small illustrative model from the included demo dataset."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    data = pd.read_csv(DATA_PATH)
    model = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=5000)),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])
    model.fit(data["text"].astype(str), data["label"].astype(str))
    joblib.dump(model, MODEL_PATH)
    return model

def get_model():
    if MODEL_PATH.exists():
        try:
            return joblib.load(MODEL_PATH)
        except Exception:
            pass
    return build_demo_model()

def simple_signals(text):
    patterns = [
        r"\b(shocking|secret|miracle|exposed|they don't want you to know)\b",
        r"\b(share this|forward this|100% guaranteed|instant cure)\b",
        r"!{2,}"
    ]
    found = []
    for pattern in patterns:
        if re.search(pattern, text, flags=re.IGNORECASE):
            found.append("Uses sensational or urgent wording")
            break
    if re.search(r"\b(study|research|according to|official|department|university)\b", text, re.I):
        found.append("Mentions a source or research context; verify the source independently")
    if not found:
        found.append("No obvious wording signals detected")
    return found

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    article = ""
    if request.method == "POST":
        article = request.form.get("article", "").strip()
        if len(article) < 30:
            result = {"error": "Please enter at least 30 characters so the text can be analyzed."}
        else:
            model = get_model()
            prediction = model.predict([article])[0]
            probabilities = model.predict_proba([article])[0]
            confidence = round(float(max(probabilities)) * 100, 1)
            if prediction == "misleading":
                label = "Potentially Misleading"
                description = "The wording resembles examples labelled as misleading in this demo dataset."
                status = "warning"
            else:
                label = "No Strong Misinformation Signals"
                description = "The wording resembles examples labelled as less suspicious in this demo dataset. This does not prove the claim is true."
                status = "good"
            result = {
                "label": label,
                "description": description,
                "confidence": confidence,
                "status": status,
                "signals": simple_signals(article)
            }
    return render_template("index.html", result=result, article=article)

if __name__ == "__main__":
    # First run trains the demonstration model automatically.
    get_model()
    app.run(host="127.0.0.1", port=5000, debug=True)
