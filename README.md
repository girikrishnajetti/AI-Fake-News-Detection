# AI-Powered Fake News Detection & Credibility Analyzer

TruthLens is a student portfolio project that demonstrates a basic NLP and machine-learning workflow for analyzing news text.

## Features
- Flask web interface for submitting a headline or article excerpt
- TF-IDF text feature extraction
- Logistic Regression classification
- Basic language-signal highlighting
- Model confidence display and analysis explanation
- Responsive interface

## Technology stack
Python, Flask, Pandas, Scikit-learn, TF-IDF, Logistic Regression, HTML, CSS, JavaScript.

## Setup (Windows)

1. Install Python 3.10 or newer.
2. Open this project folder in Command Prompt.
3. Create a virtual environment:

   ```cmd
   python -m venv venv
   ```

4. Activate it:

   ```cmd
   venv\Scripts\activate
   ```

5. Install dependencies:

   ```cmd
   pip install -r requirements.txt
   ```

6. Start the application:

   ```cmd
   python app.py
   ```

7. Open http://127.0.0.1:5000 in your browser.

## Dataset and model note
The included `data/news_dataset.csv` is a small illustrative dataset created for demonstrating the application flow. It is not a validated news corpus and is not suitable for real-world misinformation decisions. The model is trained automatically on first run and saved locally as `model.joblib`.

For meaningful evaluation, replace the demo CSV with a properly sourced, labelled, balanced dataset; document its provenance and licensing; then evaluate with a held-out test set and metrics such as precision, recall, F1-score, and confusion matrix.

## Responsible use
This tool does not fact-check claims, retrieve sources, or establish truth. A model score is not the probability that a story is true. Verify claims using multiple independent, reputable sources.
