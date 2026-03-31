import re
import math
import os
import tempfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import streamlit as st
from collections import defaultdict, Counter



STOPWORDS = set([
    "i","me","my","myself","we","our","ours","ourselves","you","your","yours",
    "he","him","his","she","her","hers","it","its","they","them","their",
    "what","which","who","this","that","these","those","am","is","are","was",
    "were","be","been","being","have","has","had","do","does","did","will",
    "would","could","should","may","might","shall","can","a","an","the",
    "and","but","or","nor","for","yet","so","at","by","from","in","into",
    "of","on","to","up","as","if","then","than","too","very","just","about",
    "with","also","after","before","while","since","because","though","s","t",
    "br","re","ve","ll","don","didn","doesn","isn","wasn","weren","haven",
])

LABEL_COLORS = {
    "positive": "#1D9E75",
    "negative": "#D85A30",
}


 # TEXT PREPROCESSING 


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)          # strip HTML tags
    text = re.sub(r"[^a-z\s]", " ", text)          # keep only letters
    text = re.sub(r"\s+", " ", text).strip()
    return text

def tokenize(text: str) -> list[str]:
    tokens = clean_text(text).split()
    return [t for t in tokens if t not in STOPWORDS and len(t) > 2]

def build_vocabulary(texts: list[str], max_vocab: int = 5000) -> dict[str, int]:
    freq = Counter()
    for t in texts:
        freq.update(tokenize(t))
    most_common = freq.most_common(max_vocab)
    return {word: idx for idx, (word, _) in enumerate(most_common)}


#  MULTINOMIAL NAIVE BAYES CLASS


class MultinomialNaiveBayes:
    """
    Multinomial Naive Bayes for text classification .
    Uses word-count vectors and Laplace smoothing.
    """

    def __init__(self, alpha: float = 1.0, max_vocab: int = 5000):
        self.alpha     = alpha        # Laplace smoothing parameter
        self.max_vocab = max_vocab
        self.vocab_    = {}
        self.classes_  = []
        self.log_priors_     = {}
        self.log_likelihoods_ = {}    # {class: array of log P(word|class)}

    # ----- fit -----
    def fit(self, texts: list[str], labels: list[str]):
        self.classes_ = sorted(set(labels))
        self.vocab_   = build_vocabulary(texts, self.max_vocab)
        V = len(self.vocab_)
        n = len(labels)

        for c in self.classes_:
            # Prior: log P(class)
            class_count = sum(1 for l in labels if l == c)
            self.log_priors_[c] = math.log(class_count / n)

            # Word counts for this class
            word_counts = np.zeros(V, dtype=np.float64)
            for text, label in zip(texts, labels):
                if label == c:
                    for token in tokenize(text):
                        if token in self.vocab_:
                            word_counts[self.vocab_[token]] += 1

            # Log likelihood with Laplace smoothing:
            # log P(word | class) = log( (count + alpha) / (total_words + alpha*V) )
            total = word_counts.sum() + self.alpha * V
            self.log_likelihoods_[c] = np.log((word_counts + self.alpha) / total)

    #  text → count vector
    def _vectorize(self, text: str) -> np.ndarray:
        V   = len(self.vocab_)
        vec = np.zeros(V, dtype=np.float64)
        for token in tokenize(text):
            if token in self.vocab_:
                vec[self.vocab_[token]] += 1
        return vec

    #  log posterior for one text 
    def _log_posterior(self, text: str) -> dict[str, float]:
        vec = self._vectorize(text)
        return {
            c: self.log_priors_[c] + float(vec @ self.log_likelihoods_[c])
            for c in self.classes_
        }

    #  predict_proba 
    def predict_proba(self, texts: list[str]) -> np.ndarray:
        proba = []
        for text in texts:
            log_posts = np.array([self._log_posterior(text)[c] for c in self.classes_])
            log_posts -= log_posts.max()
            exp_posts  = np.exp(log_posts)
            proba.append(exp_posts / exp_posts.sum())
        return np.array(proba)

    #  predict 
    def predict(self, texts: list[str]) -> list[str]:
        proba = self.predict_proba(texts)
        return [self.classes_[np.argmax(p)] for p in proba]

    #  accuracy 
    def score(self, texts: list[str], labels: list[str]) -> float:
        preds = self.predict(texts)
        return sum(p == t for p, t in zip(preds, labels)) / len(labels)

    #  top discriminative words per class 
    def top_words(self, c: str, n: int = 15) -> list[tuple[str, float]]:
        idx_to_word = {v: k for k, v in self.vocab_.items()}
        scores = self.log_likelihoods_[c]
        top_idx = np.argsort(scores)[::-1][:n]
        return [(idx_to_word[i], float(scores[i])) for i in top_idx]


#  UTILITY FUNCTIONS 


def stratified_split(texts, labels, test_size=0.2, seed=42):
    rng    = np.random.RandomState(seed)
    tr_t, tr_l, te_t, te_l = [], [], [], []
    for c in sorted(set(labels)):
        idx = [i for i, l in enumerate(labels) if l == c]
        rng.shuffle(idx)
        n_test = max(1, int(len(idx) * test_size))
        for i in idx[:n_test]:
            te_t.append(texts[i]); te_l.append(labels[i])
        for i in idx[n_test:]:
            tr_t.append(texts[i]); tr_l.append(labels[i])
    return tr_t, te_t, tr_l, te_l

def confusion_matrix_scratch(y_true, y_pred, classes):
    n  = len(classes)
    ci = {c: i for i, c in enumerate(classes)}
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[ci[t]][ci[p]] += 1
    return cm

def precision_recall_f1(y_true, y_pred, classes):
    cm = confusion_matrix_scratch(y_true, y_pred, classes)
    metrics = {}
    for i, c in enumerate(classes):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        metrics[c] = {"precision": prec, "recall": rec, "f1": f1}
    return metrics



#  DATA LOADING


BUILTIN_REVIEWS = [
    ("This product is absolutely amazing! Best purchase I've ever made.", "positive"),
    ("Incredible quality and fast shipping. Highly recommend!", "positive"),
    ("Works perfectly, exceeded my expectations completely.", "positive"),
    ("Love it! Great value for money, will buy again.", "positive"),
    ("Fantastic product, exactly as described.", "positive"),
    ("Outstanding quality, very happy with this purchase.", "positive"),
    ("Superb! Everything I hoped for and more.", "positive"),
    ("Excellent product, arrived quickly and well packaged.", "positive"),
    ("So happy with this! It works exactly as advertised.", "positive"),
    ("Perfect gift idea, recipient was thrilled. Five stars!", "positive"),
    ("Really good product overall. Does what it says.", "positive"),
    ("Nice quality, arrived on time, no complaints.", "positive"),
    ("Pretty good for the price. Would recommend.", "positive"),
    ("Good product, works as expected. Nothing special but solid.", "positive"),
    ("Decent purchase. Happy with it.", "positive"),
    ("Disappointed. Product does not work as described.", "negative"),
    ("Terrible quality. Broke after two days of use.", "negative"),
    ("Waste of money. Do not buy this product.", "negative"),
    ("Arrived damaged and customer service was unhelpful.", "negative"),
    ("Worst purchase ever. Completely useless.", "negative"),
    ("Very poor quality. Nothing like the pictures shown.", "negative"),
    ("Stopped working after one week. Very disappointed.", "negative"),
    ("Do not waste your money. This is garbage.", "negative"),
    ("Horrible experience. Product and service both terrible.", "negative"),
    ("Returned immediately. Cheap and poorly made.", "negative"),
    ("Awful. Does not do what the description claims at all.", "negative"),
    ("Total scam. Poor quality and never received refund.", "negative"),
    ("Packaging was damaged, product inside broken.", "negative"),
    ("Very unhappy. Would give zero stars if possible.", "negative"),
    ("Cheap material, fell apart instantly. Avoid!", "negative"),
]

# Maps FastText-style labels to sentiment strings
_LABEL_MAP = {
    "__label__1": "negative",
    "__label__2": "positive",
}

def _parse_fasttext_line(line: str):
    """Parse a FastText-format line: '__label__X <text>'"""
    line = line.strip()
    if not line:
        return None, None
    parts = line.split(" ", 1)
    if len(parts) < 2:
        return None, None
    raw_label, text = parts[0], parts[1].strip()
    sentiment = _LABEL_MAP.get(raw_label)
    return text, sentiment

@st.cache_data
def load_data(uploaded_path=None):
    if uploaded_path and os.path.exists(uploaded_path):
        ext = os.path.splitext(uploaded_path)[1].lower()

        # ── FastText .txt format ──────────────────────────────────
        if ext == ".txt":
            rows = []
            with open(uploaded_path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    text, sentiment = _parse_fasttext_line(line)
                    if text and sentiment:
                        rows.append({"review": text, "sentiment": sentiment})
            if not rows:
                st.error("Could not parse any lines from the .txt file. "
                         "Expected FastText format: '__label__1 <text>' or '__label__2 <text>'")
                st.stop()
            df = pd.DataFrame(rows)
            return df, False

        # CSV format 
        df = pd.read_csv(uploaded_path)
        text_col  = next((c for c in df.columns if "review" in c.lower() or "text" in c.lower() or "comment" in c.lower()), df.columns[0])
        score_col = next((c for c in df.columns if "score" in c.lower() or "star" in c.lower() or "rating" in c.lower()), None)
        label_col = next((c for c in df.columns if "sentiment" in c.lower() or "label" in c.lower()), None)

        if score_col:
            df["sentiment"] = df[score_col].apply(
                lambda x: "positive" if float(x) >= 4 else "negative"
            )
        elif label_col:
            raw = df[label_col].str.lower().str.strip()
            df["sentiment"] = raw.map(lambda v: _LABEL_MAP.get(v, v))
        else:
            st.error("Could not detect a label or rating column.")
            st.stop()

        df = df[[text_col, "sentiment"]].dropna()
        df.columns = ["review", "sentiment"]
        df = df[df["sentiment"].isin(["positive", "negative"])]
        return df, False

    # Built-in fallback
    df = pd.DataFrame(BUILTIN_REVIEWS, columns=["review", "sentiment"])
    return df, True



#  STREAMLIT APP


st.set_page_config(
    page_title="Sentiment Analysis — NB ",
    layout="wide",
)

st.title("Sentiment Analyzer")
st.caption("Multinomial Naive Bayes implemented · Positive / Negative")

# Sidebar: dataset upload
with st.sidebar:
    st.header("Dataset")
    uploaded = st.file_uploader(
        "Upload dataset (.txt or .csv)",
        type=["txt", "csv"],
        help="FastText .txt format: '__label__1 <review>' / '__label__2 <review>', or a CSV with review + score/sentiment columns.",
    )
    upload_path = None
    if uploaded:
        upload_path = os.path.join(tempfile.gettempdir(), uploaded.name)
        with open(upload_path, "wb") as f:
            f.write(uploaded.read())

    st.divider()
    st.markdown("""
    **Supported formats**

    **FastText .txt** (current dataset):
    ```
    __label__2 Great product!
    __label__1 Terrible quality.
    ```
    `__label__1` → **negative** · `__label__2` → **positive**

    ---
    **CSV** (alternative):

    | review | score |
    |--------|-------|
    | Great product! | 5 |
    | Terrible quality | 1 |

    Score mapping: 1–2 → negative · 4–5 → positive
    """)

df, using_builtin = load_data(upload_path)

if using_builtin:
    st.info("Using built-in demo dataset (30 reviews). Upload your own dataset (.txt or .csv) in the sidebar for real results.")
else:
    st.success(f"Loaded {len(df):,} reviews from your dataset.")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Dataset", "Preprocessing", "Train Model", "Results", "Live Predict"
])



#  TAB 1 — DATASET
with tab1:
    st.subheader("Dataset Overview")

    c1, c2, c3 = st.columns(3)
    counts = df["sentiment"].value_counts()
    c1.metric("Total Reviews", f"{len(df):,}")
    c2.metric("Positive",      f"{counts.get('positive', 0):,}")
    c3.metric("Negative",      f"{counts.get('negative', 0):,}")

    st.divider()
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("**Class Distribution**")
        fig, ax = plt.subplots(figsize=(5, 3))
        labels_order = [l for l in ["positive", "negative"] if l in counts]
        vals   = [counts[l] for l in labels_order]
        colors = [LABEL_COLORS[l] for l in labels_order]
        ax.bar(labels_order, vals, color=colors, edgecolor="white", linewidth=1.5)
        ax.set_ylabel("Reviews")
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig, use_container_width=True)

    with col_b:
        st.markdown("**Review Length Distribution**")
        df["word_count"] = df["review"].apply(lambda x: len(str(x).split()))
        fig2, ax2 = plt.subplots(figsize=(5, 3))
        for label in labels_order:
            sub = df[df["sentiment"] == label]["word_count"]
            ax2.hist(sub, bins=20, alpha=0.6, label=label, color=LABEL_COLORS[label])
        ax2.set_xlabel("Word count")
        ax2.set_ylabel("Reviews")
        ax2.legend(fontsize=8)
        ax2.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig2, use_container_width=True)

    st.divider()
    st.markdown("**Sample Reviews**")
    st.dataframe(
        df.groupby("sentiment", group_keys=False).apply(lambda x: x.sample(min(3, len(x)), random_state=1))
          .reset_index(drop=True)[["sentiment", "review"]],
        use_container_width=True, hide_index=True,
    )



#  TAB 2 — PREPROCESSING

with tab2:
    st.subheader("Text Preprocessing — From Scratch")

    st.markdown("""
    Before the model can learn, raw text must be converted into numbers.
    Here's every step the code does, with no external NLP libraries:

    1. **Lowercase** — "Amazing" → "amazing"
    2. **Strip HTML** — removes `<br />` tags common in web reviews
    3. **Remove punctuation & numbers** — keep only letters
    4. **Tokenize** — split into individual words
    5. **Remove stopwords** — drop "the", "is", "a", etc. (custom list, ~80 words)
    6. **Remove short tokens** — drop words ≤ 2 characters
    7. **Build vocabulary** — keep the top N most frequent words across all reviews
    8. **Vectorize** — convert each review into a word-count array of length N
    """)

    st.divider()
    st.markdown("**Try it live — enter any text:**")
    demo_text = st.text_area("Input text", "This product is absolutely amazing! Best purchase I've ever made.", height=80)
    if demo_text:
        tokens   = tokenize(demo_text)
        cleaned  = clean_text(demo_text)
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**After cleaning:**")
            st.code(cleaned)
        with col2:
            st.markdown(f"**Tokens after stopword removal ({len(tokens)}):**")
            st.code("  ".join(tokens) if tokens else "(all stopwords)")

    st.divider()
    st.markdown("**Vocabulary statistics from current dataset**")
    all_tokens = []
    for review in df["review"]:
        all_tokens.extend(tokenize(review))
    freq = Counter(all_tokens)

    col3, col4, col5 = st.columns(3)
    col3.metric("Unique tokens (raw)",    f"{len(freq):,}")
    col4.metric("Total token occurrences", f"{sum(freq.values()):,}")
    col5.metric("Avg tokens per review",   f"{sum(freq.values()) // max(1,len(df))}")

    st.markdown("**Top 20 most frequent words (after stopword removal)**")
    top20 = freq.most_common(20)
    fig3, ax3 = plt.subplots(figsize=(10, 3))
    ax3.bar([w for w, _ in top20], [c for _, c in top20], color="#5DCAA5", edgecolor="white")
    ax3.set_ylabel("Frequency")
    ax3.tick_params(axis="x", rotation=40, labelsize=9)
    ax3.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig3, use_container_width=True)



#  TAB 3 — TRAIN MODEL

with tab3:
    st.subheader("Train the Multinomial Naive Bayes Model")

    col1, col2 = st.columns(2)
    with col1:
        max_vocab   = st.slider("Vocabulary size",        500,  10000, 3000, 500)
        test_size   = st.slider("Test set size (%)",       10,   40,    20,   5) / 100
    with col2:
        alpha       = st.slider("Laplace smoothing (α)",  0.01,  5.0,   1.0, 0.01,
                                help="α=1 is standard. Lower = model trusts counts more. Higher = smoother.")
        random_seed = st.number_input("Random seed", 0, 999, 42, 1)

    st.markdown(f"""
    > **α = {alpha:.2f}** means: instead of raw word counts, use (count + {alpha:.2f}).
    > This prevents zero-probability for words not seen in a class during training.
    """)

    if st.button("Train Model", type="primary"):
        texts  = df["review"].tolist()
        labels = df["sentiment"].tolist()

        tr_t, te_t, tr_l, te_l = stratified_split(
            texts, labels, test_size=test_size, seed=int(random_seed)
        )

        with st.spinner("Training..."):
            model = MultinomialNaiveBayes(alpha=alpha, max_vocab=max_vocab)
            model.fit(tr_t, tr_l)

        st.session_state.update({
            "model": model, "te_t": te_t, "te_l": te_l,
            "tr_t": tr_t, "tr_l": tr_l,
        })
        st.success(f"Trained on {len(tr_t):,} reviews · Testing on {len(te_t):,} reviews · Vocab: {len(model.vocab_):,} words")

        st.divider()
        st.markdown("**Learned Class Priors**")
        prior_df = pd.DataFrame({
            "Sentiment": model.classes_,
            "P(class)":  [round(math.exp(model.log_priors_[c]), 4) for c in model.classes_],
            "log P(class)": [round(model.log_priors_[c], 4) for c in model.classes_],
        })
        st.dataframe(prior_df, hide_index=True, use_container_width=True)

        st.divider()
        st.markdown("**Most Discriminative Words per Class**")
        cols = st.columns(len(model.classes_))
        for i, c in enumerate(model.classes_):
            with cols[i]:
                st.markdown(f"**{c.capitalize()}**")
                top = model.top_words(c, 12)
                wdf = pd.DataFrame(top, columns=["word", "log P(word|class)"])
                wdf["log P(word|class)"] = wdf["log P(word|class)"].round(4)
                st.dataframe(wdf, hide_index=True, use_container_width=True)

    elif "model" not in st.session_state:
        st.warning("Configure parameters above and click **Train Model** to begin.")



#  TAB 4 — RESULTS

with tab4:
    st.subheader("Model Evaluation Results")

    if "model" not in st.session_state:
        st.warning("Train the model first in the **Train Model** tab.")
    else:
        model = st.session_state["model"]
        te_t  = st.session_state["te_t"]
        te_l  = st.session_state["te_l"]

        y_pred   = model.predict(te_t)
        accuracy = model.score(te_t, te_l)
        classes  = model.classes_
        metrics  = precision_recall_f1(te_l, y_pred, classes)
        cm       = confusion_matrix_scratch(te_l, y_pred, classes)

        avg_p = np.mean([m["precision"] for m in metrics.values()])
        avg_r = np.mean([m["recall"]    for m in metrics.values()])
        avg_f = np.mean([m["f1"]        for m in metrics.values()])

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy",      f"{accuracy*100:.1f}%")
        c2.metric("Avg Precision", f"{avg_p*100:.1f}%")
        c3.metric("Avg Recall",    f"{avg_r*100:.1f}%")
        c4.metric("Avg F1 Score",  f"{avg_f*100:.1f}%")

        st.divider()
        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown("**Confusion Matrix**")
            fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
            colors_list = [LABEL_COLORS[c] for c in classes]
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                        xticklabels=classes, yticklabels=classes,
                        linewidths=0.5, ax=ax_cm)
            ax_cm.set_xlabel("Predicted"); ax_cm.set_ylabel("Actual")
            st.pyplot(fig_cm, use_container_width=True)

        with col_b:
            st.markdown("**Per-Class Metrics**")
            mdf = pd.DataFrame({
                "Sentiment": classes,
                "Precision": [round(metrics[c]["precision"], 3) for c in classes],
                "Recall":    [round(metrics[c]["recall"],    3) for c in classes],
                "F1 Score":  [round(metrics[c]["f1"],        3) for c in classes],
            })
            st.dataframe(mdf, hide_index=True, use_container_width=True)

        
            

        st.divider()
        st.markdown("**All Test Predictions**")
        probas = model.predict_proba(te_t)
        results_df = pd.DataFrame({
            "Review":     [r[:80] + "..." if len(r) > 80 else r for r in te_t],
            "Actual":     te_l,
            "Predicted":  y_pred,
            "Correct":    [a == p for a, p in zip(te_l, y_pred)],
            "Confidence": [f"{p.max()*100:.1f}%" for p in probas],
        })
        st.dataframe(results_df, use_container_width=True, hide_index=True)



#  TAB 5 — LIVE PREDICT

with tab5:
    st.subheader("Live Sentiment Predictor")

    if "model" not in st.session_state:
        st.warning("Train the model first in the **Train Model** tab.")
    else:
        model = st.session_state["model"]

        st.markdown("Type any product review below and get an instant sentiment prediction.")

        examples = {
            "Choose an example...": "",
            "Positive — great product": "This is absolutely fantastic! Best purchase I have made all year. Arrived quickly and works perfectly.",
            "Negative — bad experience": "Terrible quality. Broke after two days and customer support was completely unhelpful. Do not buy this.",
        }
        example_choice = st.selectbox("Or pick an example:", list(examples.keys()))
        default_text   = examples[example_choice]

        user_review = st.text_area(
            "Your review:",
            value=default_text,
            height=120,
            placeholder="Type a product review here...",
        )

        if user_review.strip():
            tokens = tokenize(user_review)
            proba  = model.predict_proba([user_review])[0]
            pred   = model.classes_[np.argmax(proba)]

            color  = LABEL_COLORS.get(pred, "#888")

            st.divider()
            st.markdown(f"### Prediction: **{pred.upper()}**")
            st.markdown(f"Confidence: **{proba.max()*100:.1f}%**")

            # Probability bars
            fig_p, ax_p = plt.subplots(figsize=(6, 2))
            bar_colors  = [LABEL_COLORS[c] for c in model.classes_]
            bars = ax_p.barh(model.classes_, proba, color=bar_colors, edgecolor="white", height=0.5)
            ax_p.set_xlim(0, 1)
            ax_p.set_xlabel("Posterior Probability")
            for bar, prob in zip(bars, proba):
                ax_p.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                          f"{prob*100:.1f}%", va="center", fontsize=10)
            ax_p.spines[["top", "right"]].set_visible(False)
            st.pyplot(fig_p, use_container_width=True)

            st.divider()
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Tokens after preprocessing**")
                if tokens:
                    st.code("  ".join(tokens))
                else:
                    st.warning("No meaningful tokens found after preprocessing.")

            with col2:
                st.markdown("**Words found in vocabulary**")
                in_vocab  = [t for t in tokens if t in model.vocab_]
                out_vocab = [t for t in tokens if t not in model.vocab_]
                st.markdown(f"In vocab: **{len(in_vocab)}** words")
                st.markdown(f"OOV (out-of-vocabulary): **{len(out_vocab)}** words")
                if out_vocab:
                    st.caption("OOV words: " + ", ".join(out_vocab[:10]))

            st.divider()
            st.markdown("**Step-by-step log-posterior breakdown**")
            breakdown = []
            for c in model.classes_:
                lp = model._log_posterior(user_review)
                breakdown.append({
                    "Sentiment":      c,
                    "log P(class)":   round(math.exp(model.log_priors_[c]), 4),
                    "Log Posterior":  round(lp[c], 2),
                    "Probability":    f"{proba[model.classes_.index(c)]*100:.2f}%",
                })
            st.dataframe(pd.DataFrame(breakdown), hide_index=True, use_container_width=True)
