# 🔍 Patent Lens

**Bayesian N-Gram Based Technology Trend Detection**

Patent Lens is a Natural Language Processing (NLP) web application that analyzes patent data to discover which technologies are **growing** or **declining** over time. It reads a CSV file of patent titles, extracts meaningful phrases using **N-Gram models** (Bigrams and Trigrams), and applies **Bayesian estimation** to calculate the probability of a technology trending upward or downward between two selected years.

---

## 🚀 Live Application

🔗 **[https://hurriyazareenpatent-lens.streamlit.app/](https://hurriyazareenpatent-lens.streamlit.app/)**

---

## ✨ What the Project Does

- 📂 **Flexible Data Input** — Use the built-in dataset or upload any standard CSV file containing patent data.
- 🔎 **Auto-Detection** — Automatically detects the Title and Date columns in your CSV.
- 📅 **Universal Date Parsing** — Handles multiple date formats (`2019`, `15/03/2019`, `20240229`, etc.) without crashing.
- 🧹 **NLP Preprocessing** — Removes stopwords and applies Porter Stemming to clean the text.
- 📊 **N-Gram Extraction** — Generates Bigrams and Trigrams from patent titles.
- 🎯 **Bayesian Scoring** — Calculates the posterior probability of a phrase trending up or down.
- 📈 **Interactive Charts** — Green (growing) and Red (declining) bar charts for quick insights.
- 💾 **Export Results** — Download the full trend analysis as a CSV file.

---

## 🧠 How It Works

1. **Input** — Choose the default dataset or upload a custom CSV file.
2. **Preparation** — Data is loaded, Title and Date columns are auto-detected, and dates are converted to standardized years.
3. **NLP Processing** — Text is cleaned (stopwords removed), then bigrams/trigrams are extracted.
4. **Scoring** — Bayesian probability is calculated for each phrase based on its frequency in the base year vs. the current year.
5. **Display** — The app shows interactive green/red charts and a downloadable CSV of full results.

### Bayesian Formula

```
P = (1 + c) / (2 + b + c) * 100
```

Where:
- `b` = count of the phrase in the **base year**
- `c` = count of the phrase in the **current year**
- `Beta(1,1)` prior → posterior mean

---

## 🛠️ Tools & Technologies Used

| Tool / Library | Purpose |
|---|---|
| **Python** | Core programming language |
| **Streamlit** | Building the interactive web application UI |
| **Pandas** | Data loading, cleaning, and manipulation |
| **NLTK** | NLP tasks — stopword removal and Porter Stemming |
| **Matplotlib / Streamlit Charts** | Visualizing growing and declining technology trends |
| **CSV** | Input data format and downloadable results |

---

## 📦 Dependencies — `requirements.txt`

```text
streamlit
pandas
nltk
```

---

## ⚙️ Running the Project Locally

Open a terminal in the project folder and run:

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python -m nltk.downloader stopwords
streamlit run app.py
```

Then open the local URL shown in your terminal (usually `http://localhost:8501`).

---

## 📁 Project Structure

```
patent-lens/
│
├── app.py                 # Main Streamlit application (UI + orchestration)
├── patent_lense.py        # Backend: data loading, N-gram extraction, Bayesian scoring
├── requirements.txt       # Project dependencies
├── archive/
│   └── patent.csv         # Default Indian Patent dataset
└── README.md
```

---

## 📊 Sample Run

| Metric | Value |
|---|---|
| Dataset | Default Indian Patent Dataset |
| Years Compared | 2010 vs 2019 |
| Total Phrases Analyzed | 432 |
| Growing Technologies | 219 |
| Declining Technologies | 143 |

The app successfully parses various date formats and applies Bayesian scoring without crashing.

---

## ⚠️ Limitations

- **Trigram Sparsity** — Trigrams (3-word phrases) are more specific but appear much less frequently than bigrams. On small datasets, many valid trigrams may be filtered out by the `min_count` threshold.
- **Ambiguous Dates** — Dates like `03/04/2021` are parsed as US format (March 4th) by default in Pandas. This is mitigated using `dayfirst=True`, but highly inconsistent dates may still cause minor parsing errors.
- **Synonyms** — A custom synonym dictionary (e.g., mapping "electric vehicle" → "ev") is included, but the code does not automatically understand complex synonyms.

---

## 🔗 Links

| | |
|---|---|
| 🌐 **Live App** | [https://hurriyazareenpatent-lens.streamlit.app/](https://hurriyazareenpatent-lens.streamlit.app/) |
| 💻 **GitHub Repository** | [https://github.com/hurriyazareen/patent-lens](https://github.com/hurriyazareen/patent-lens) |

---

<p align="center">
  Made with ❤️ by <strong>Hurriya Zareen</strong>
</p>
