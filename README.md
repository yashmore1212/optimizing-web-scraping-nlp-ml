# 🛡️ Optimizing Web Scraping for Enhancing Efficiency using NLP and ML
### 🔗 [Launch Live Interactive Dashboard](https://jzxfq3h5ym2eoklns2qw2b.streamlit.app/)

An end-to-end **Threat Intelligence & Web News Analysis Dashboard** built with Python, Natural Language Processing (NLP), Machine Learning (ML), and Streamlit. This project optimizes multi-source web scraping workflows by automating data deduplication, unstructured text preprocessing, threat categorization, and real-time visual analytics.

## 🚀 Key Features
- **Optimized Multi-Source Web Scraper (`scraper.py`):** Automates extraction from *The Hacker News*, *SecurityWeek*, *IT Security Guru*, and *Infosecurity Magazine* with polite crawl delays, error handling, and automatic headline deduplication to eliminate redundant storage.
- **NLP Preprocessing Pipeline (`nlp_processor.py`):** Cleans raw HTML/URLs using regex, tokenizes text, removes stopwords, applies Porter stemming via NLTK, and extracts domain-specific cybersecurity indicators.
- **ML Threat Classifier (`model.py`):** Uses a **TF-IDF (unigrams + bigrams) + Logistic Regression** pipeline to automatically categorize articles into **Ransomware, Malware, Phishing, Data Breach, Vulnerability,** and **General Security News** with confidence scores.
- **Interactive Analytics Dashboard (`app.py`):** Built with Streamlit and Plotly featuring live scraping triggers, multi-filter search, threat distribution charts, keyword frequency analysis, word clouds, and one-click model retraining.

## 📂 Project Structure
```text
optimizing-web-scraping-nlp-ml/
├── app.py                  # Streamlit web dashboard
├── scraper.py              # Web scraping & CSV deduplication module
├── nlp_processor.py        # NLP cleaning, stemming & keyword extraction
├── model.py                # TF-IDF + Logistic Regression ML classifier
├── dataset.csv             # Labeled cybersecurity training dataset
├── requirements.txt        # Python dependencies
├── data/
│   └── scraped_news.csv    # Cached scraped & deduplicated articles
└── models/
    └── threat_classifier.pkl # Trained ML classification pipeline
```

## 🛠️ Installation & Usage
1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd optimizing-web-scraping-nlp-ml
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the dashboard:**
   ```bash
   streamlit run app.py
   ```
