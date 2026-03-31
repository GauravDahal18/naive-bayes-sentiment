# 💬 Sentiment Analyzer — Multinomial Naive Bayes From Scratch

Binary sentiment classification (Positive / Negative) using **Multinomial Naive Bayes built entirely from scratch** — no sklearn, no NLTK classifiers.

## What's Implemented From Scratch

| Component | Details |
|---|---|
| **Text cleaner** | Lowercase, strip HTML, remove punctuation |
| **Tokenizer** | Split + custom stopword removal (~80 words) |
| **Vocabulary builder** | Top-N most frequent tokens via Counter |
| **Vectorizer** | Word-count arrays from scratch |
| **Laplace smoothing** | P(word\|class) = (count + α) / (total + α·V) |
| **Log-posteriors** | log prior + word_vec @ log_likelihoods |
| **Softmax conversion** | Log → probabilities (numerically stable) |
| **Stratified split** | Manual train/test split |
| **Confusion matrix** | Pure numpy |
| **Precision / Recall / F1** | From scratch |

## App Tabs (5)

| Tab | Content |
|---|---|
| Dataset | Class distribution (positive / negative), review length histogram, sample records |
| Preprocessing | Step-by-step pipeline, live cleaning demo, vocabulary stats & top-20 word chart |
| Train Model | Vocab size, Laplace α, test size, random seed — trains the model and shows priors + discriminative words |
| Results | Accuracy, precision, recall, F1, confusion matrix, per-class metrics, all test predictions with confidence |
| Live Predict | Type any review → instant classification, posterior probability bar chart, token & vocabulary breakdown |

## Setup

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Using Your Own Dataset

Upload a file via the sidebar. The app supports two formats:

### FastText `.txt` format (default)
```
__label__2 Great product!
__label__1 Terrible quality.
```
- `__label__1` → **negative**
- `__label__2` → **positive**

The included `test.ft.txt` dataset uses this format.




