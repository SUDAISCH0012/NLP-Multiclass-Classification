# Financial News Sentiment Classification (NLP Semester Project)

Multiclass text classification (negative / neutral / positive) on the **Financial PhraseBank**
dataset, with a Streamlit web app.

- **Dataset:** https://www.kaggle.com/ankurzing/sentiment-analysis-for-financial-news
  (Malo et al., 2014 - https://arxiv.org/abs/1307.5336)
- **Input column:** `text` | **Target column:** `label` | **Samples:** 4,846 (4,840 after removing 6 duplicates)
- **Representation:** TF-IDF (unigrams + bigrams)
- **Models:** Multinomial Naive Bayes, Logistic Regression, SVM (LinearSVC), Decision Tree
- **Selection metric:** macro F1 (classes are imbalanced)

## Files
| File | Purpose |
|---|---|
| `preprocess.py` | Text cleaning (shared by training and the app) |
| `train.py` | EDA, preprocessing, training, evaluation, saving model |
| `app.py` | Streamlit web app |
| `models/` | `model.pkl`, `vectorizer.pkl`, `metrics.json` |
| `outputs/` | Plots, comparison table, classification report |
| `data/all-data.csv` | Dataset |

## Run locally
```bash
pip install -r requirements.txt
python train.py          # re-trains and re-creates models/ and outputs/
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)
1. Push this whole folder to a public GitHub repo (include `models/`).
2. Go to https://share.streamlit.io, sign in with GitHub, click **New app**.
3. Select the repo, branch `main`, main file `app.py`, then **Deploy**.
4. Copy the public URL into your submission.

Tip: run `python train.py` on your own machine before pushing so the saved model
matches your scikit-learn version.
