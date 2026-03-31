# 💬 Sentiment Analyzer — Naive Bayes 

Binary sentiment classification (**Positive** / **Negative**) using a **Naive Bayes model** 

---

##  Table of Contents

- [Features](#-features)
- [What's Implemented From Scratch](#-whats-implemented-from-scratch)
- [Prerequisites](#-prerequisites)
- [Installation & Setup](#-installation--setup)
- [Download the Dataset](#-download-the-dataset)
- [Running the Application](#-running-the-application)
- [How to Use the Application](#-how-to-use-the-application)
  - [Uploading a Dataset](#1-uploading-a-dataset)
  - [Tab 1 — Dataset](#2-tab-1--dataset)
  - [Tab 2 — Preprocessing](#3-tab-2--preprocessing)
  - [Tab 3 — Train Model](#4-tab-3--train-model)
  - [Tab 4 — Results](#5-tab-4--results)
  - [Tab 5 — Live Predict](#6-tab-5--live-predict)
- [Supported Dataset Formats](#-supported-dataset-formats)
- [Project Structure](#-project-structure)
- [Dependencies](#-dependencies)

---

##  Features

- **No external ML libraries** — the entire Naive Bayes pipeline is coded from scratch
- **Interactive Streamlit web app** with 5 dedicated tabs
- **Upload your own dataset** (`.txt` or `.csv`) via the sidebar
- **Built-in demo dataset** (30 reviews) so you can try the app instantly
- **Live prediction** — type any review and get instant classification with confidence scores
- **Full evaluation suite** — accuracy, precision, recall, F1, confusion matrix
- **Visual exploration** — charts for class distribution, word frequencies, review lengths, and more

---





##  Prerequisites

- **Python 3.10+** installed on your system
- **pip** (Python package manager)
- **Git** (optional, for cloning the repository)

---

##  Installation & Setup

### Step 1 — Clone the Repository

```bash
git clone https://github.com/GauravDahal18/naive-bayes-sentiment.git
cd naive-bayes-sentiment
```

Or download the ZIP from GitHub and extract it.




### Step 2 — Install Dependencies

```bash
pip install -r requirements.txt
```

This installs: `numpy`, `pandas`, `matplotlib`, `seaborn`, and `streamlit`.



---

##  Download the Dataset

A pre-formatted FastText dataset is available for download from Google Drive:

 **[Download dataset.txt from Google Drive](https://drive.google.com/file/d/1nKAdtyNA_gMK7n-6jq3GKx08F8kJugeV/view?usp=sharing)**

### How to download:

1. Click the link above
2. On the Google Drive page, click the **Download** button (⬇️ icon at the top)
3. Save the `dataset.txt` file to your computer (you can save it anywhere — you'll upload it through the app)

> This dataset uses the **FastText format** where each line is:
> ```
> __label__2 Great product, works perfectly!
> __label__1 Terrible quality, broke after one day.
> ```
> - `__label__1` → **Negative**
> - `__label__2` → **Positive**

---

##  Running the Application

Once dependencies are installed, start the app with:

```bash
streamlit run app.py
```

The app will open in your default browser at **http://localhost:8501**.

> If the browser doesn't open automatically, copy the URL from the terminal and paste it into your browser.

---

##  How to Use the Application

### 1. Uploading a Dataset

When the app starts, it uses a **built-in demo dataset** of 30 reviews. To use a real dataset:

1. Look at the **left sidebar** — you'll see a **"Dataset"** section
2. Click **"Browse files"** under the file uploader
3. Select your dataset file (`.txt` or `.csv` format)
4. The app will automatically load and parse your file
5. A green success message will show how many reviews were loaded

>  **Tip:** Use the `dataset.txt` file downloaded from the [Google Drive link above](#-download-the-dataset) for the best experience.

---

### 2. Tab 1 — Dataset

This tab gives you an **overview of your loaded data**:

- **Metrics row** — Total number of reviews, count of Positive reviews, count of Negative reviews
- **Class Distribution chart** — A bar chart showing how many reviews belong to each class
- **Review Length Distribution** — A histogram showing word counts per review, colored by sentiment
- **Sample Reviews** — A table showing a few random examples from each class

> Use this tab to verify your dataset loaded correctly and to understand the data balance.

---

### 3. Tab 2 — Preprocessing

This tab explains and demonstrates the **text preprocessing pipeline**:

- Read through the **8-step preprocessing pipeline** explanation (lowercase → tokenize → stopword removal → vocabulary → vectorize)
- Use the **"Try it live"** text area to enter any text and see:
  - The **cleaned** version (after HTML removal, lowercasing, punctuation stripping)
  - The **final tokens** (after stopword removal and short-word filtering)
- View **vocabulary statistics** from the current dataset:
  - Number of unique tokens
  - Total token occurrences
  - Average tokens per review
- See the **Top 20 most frequent words** bar chart

---

### 4. Tab 3 — Train Model

This is where you **configure and train** the Naive Bayes classifier:

1. **Adjust the hyperparameters** using the sliders:
   - **Vocabulary size** (500–10,000) — how many top words to keep
   - **Test set size** (10%–40%) — portion of data reserved for evaluation
   - **Laplace smoothing α** (0.01–5.0) — smoothing parameter (1.0 is standard)
   - **Random seed** — for reproducible train/test splits
2. Click the **"Train Model"** button
3. After training completes, you'll see:
   - A success message with train/test counts and vocabulary size
   - **Learned Class Priors** — P(positive) and P(negative)
   - **Most Discriminative Words** — the top 12 words most associated with each sentiment class

>  **You must train the model before using the Results or Live Predict tabs.**

---

### 5. Tab 4 — Results

After training, this tab shows **full model evaluation**:

- **Overall Metrics** — Accuracy, Average Precision, Average Recall, Average F1 Score
- **Confusion Matrix** — Heatmap showing true vs. predicted labels
- **Per-Class Metrics** — Precision, Recall, and F1 broken down by sentiment class


---

### 6. Tab 5 — Live Predict

This tab lets you **classify any text in real time**:

1. Type a product review in the text area, or select one of the **pre-built examples** from the dropdown
2. The model instantly shows:
   - **Prediction** (POSITIVE or NEGATIVE) with confidence


---

##  Supported Dataset Formats

The app supports two formats, uploaded via the sidebar:

### FastText `.txt` Format (Recommended)

Each line contains a label followed by the review text:

```
__label__2 Great product, works perfectly!
__label__1 Terrible quality, very disappointed.
```

| Label | Sentiment |
|---|---|
| `__label__1` | Negative |
| `__label__2` | Positive |

### CSV Format

A `.csv` file with columns for the review text and a score/label:

| review | score |
|---|---|
| Great product! | 5 |
| Terrible quality | 1 |

- The app auto-detects columns named `review`, `text`, or `comment` for the text
- For scores: **1–2 → Negative**, **4–5 → Positive**
- Alternatively, a column named `sentiment` or `label` with values `positive`/`negative` works too

---

##  Project Structure

```
naive-bayes-sentiment/
├── app.py               # Main Streamlit application (all logic in one file)
├── requirements.txt     # Python dependencies
└── README.md            # This file
```

---

##  Dependencies

| Package | Minimum Version | Purpose |
|---|---|---|
| `numpy` | ≥ 1.24 | Array operations, vectorization |
| `pandas` | ≥ 2.0 | DataFrames for data handling |
| `matplotlib` | ≥ 3.7 | Charts and visualizations |
| `seaborn` | ≥ 0.12 | Confusion matrix heatmap |
| `streamlit` | ≥ 1.32 | Web application framework |


---

## 📄 License

This project is open-source and available for educational purposes.
