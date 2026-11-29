"""
model.py — Machine Learning Classification Module
Trains a Logistic Regression classifier to label cybersecurity article categories.
"""

import os
import pickle
import pandas as pd
import numpy as np
from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics         import classification_report, accuracy_score
from sklearn.pipeline        import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

from nlp_processor import clean_text

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(__file__)
MODELS_DIR    = os.path.join(BASE_DIR, "models")
MODEL_PATH    = os.path.join(MODELS_DIR, "threat_classifier.pkl")
DATASET_PATH  = os.path.join(BASE_DIR, "dataset.csv")

os.makedirs(MODELS_DIR, exist_ok=True)

# ── Category labels ────────────────────────────────────────────────────────────
CATEGORIES = [
    "Malware",
    "Phishing",
    "Ransomware",
    "Data Breach",
    "Vulnerability",
    "General Security News",
]

# ── Built-in training dataset ──────────────────────────────────────────────────
TRAINING_DATA = [
    # Malware
    ("New malware strain targets Windows systems via USB drives",                     "Malware"),
    ("Trojan horse malware detected in popular Android apps",                         "Malware"),
    ("Sophisticated spyware campaign found targeting journalists",                    "Malware"),
    ("Rootkit malware discovered bypassing antivirus detection",                      "Malware"),
    ("Banking trojan steals credentials from millions of users",                      "Malware"),
    ("Adware bundled with free software installs silently on PCs",                   "Malware"),
    ("New worm spreads through network shares exploiting SMB flaw",                  "Malware"),
    ("Keylogger malware records keystrokes and sends data to C2 server",             "Malware"),
    ("Fileless malware uses PowerShell scripts to evade detection",                  "Malware"),
    ("Mobile malware disguised as COVID app targets Android users",                  "Malware"),

    # Phishing
    ("Phishing campaign impersonates Microsoft to steal Office 365 credentials",     "Phishing"),
    ("Spear phishing emails target healthcare workers with fake vaccine info",        "Phishing"),
    ("New phishing kit mimics PayPal login page to steal banking data",              "Phishing"),
    ("CEO fraud phishing attack costs company 1.5 million dollars",                  "Phishing"),
    ("Vishing calls targeting elderly citizens to steal social security numbers",     "Phishing"),
    ("SMS phishing smishing campaign impersonates FedEx delivery alerts",            "Phishing"),
    ("Credential harvesting phishing page bypasses two-factor authentication",       "Phishing"),
    ("Phishing attack targets university students during exam season",               "Phishing"),
    ("Google Docs phishing scam tricks users into sharing login credentials",        "Phishing"),
    ("Business email compromise BEC attack leads to wire fraud via phishing",       "Phishing"),

    # Ransomware
    ("LockBit ransomware group claims attack on government agency",                  "Ransomware"),
    ("Ransomware attack shuts down city hospital systems for three days",             "Ransomware"),
    ("New ransomware variant encrypts backups before locking main files",            "Ransomware"),
    ("REvil ransomware gang demands 70 million dollars for decryption key",          "Ransomware"),
    ("Conti ransomware source code leaked by disgruntled member",                    "Ransomware"),
    ("Ransomware attack disrupts fuel pipeline causing shortages",                   "Ransomware"),
    ("DarkSide ransomware targets manufacturing companies across Europe",            "Ransomware"),
    ("Ryuk ransomware infection takes down school district networks",                "Ransomware"),
    ("Double extortion ransomware steals data before encrypting systems",            "Ransomware"),
    ("Ransomware gang uses RDP exploit to gain initial access to victims",           "Ransomware"),

    # Data Breach
    ("Major data breach exposes personal information of 50 million users",           "Data Breach"),
    ("Healthcare provider suffers data breach leaking patient records",              "Data Breach"),
    ("Social media platform confirms breach affecting user passwords and emails",    "Data Breach"),
    ("Credit card data of thousands stolen in e-commerce site breach",              "Data Breach"),
    ("Misconfigured S3 bucket exposes sensitive government data online",             "Data Breach"),
    ("Insider threat leads to data exfiltration at financial institution",           "Data Breach"),
    ("Third-party vendor breach compromises customer data of retail giant",          "Data Breach"),
    ("Database leaked on dark web contains millions of hashed passwords",            "Data Breach"),
    ("Airlines data breach exposes frequent flyer personal information",             "Data Breach"),
    ("Password manager breach forces users to reset all stored credentials",         "Data Breach"),

    # Vulnerability
    ("Critical zero-day vulnerability found in Apache Log4j library",               "Vulnerability"),
    ("Microsoft patches 80 vulnerabilities in monthly Patch Tuesday update",        "Vulnerability"),
    ("Remote code execution vulnerability discovered in popular VPN software",      "Vulnerability"),
    ("CVE-2024-1234 allows privilege escalation on Windows 10 and 11",              "Vulnerability"),
    ("Unpatched vulnerability in IoT devices allows full remote takeover",          "Vulnerability"),
    ("Buffer overflow flaw found in open source cryptography library",              "Vulnerability"),
    ("Chrome browser vulnerability allows execution of arbitrary code",             "Vulnerability"),
    ("SQL injection flaw exposes millions of records in popular CMS",               "Vulnerability"),
    ("Researchers disclose zero-day exploit in industrial control systems",         "Vulnerability"),
    ("Authentication bypass vulnerability found in enterprise VPN solution",       "Vulnerability"),

    # General Security News
    ("CISA issues guidance on improving critical infrastructure security",           "General Security News"),
    ("FBI and Interpol disrupt major cybercrime network operating globally",        "General Security News"),
    ("New cybersecurity framework released for small and medium businesses",        "General Security News"),
    ("Nation state hacking group identified in long-term espionage campaign",       "General Security News"),
    ("Security researchers win bug bounty for discovering critical flaw",           "General Security News"),
    ("Zero trust architecture adoption increases among enterprise organizations",   "General Security News"),
    ("Quantum computing poses future threat to current encryption standards",       "General Security News"),
    ("Annual cybersecurity report shows rise in AI-powered attacks",               "General Security News"),
    ("Congress passes new legislation requiring faster breach disclosure",          "General Security News"),
    ("Ethical hacker reveals serious flaws in airport security systems",            "General Security News"),
]


# ── Build/load dataset ─────────────────────────────────────────────────────────

def build_dataset() -> pd.DataFrame:
    """Create training DataFrame from built-in data and any saved dataset.csv."""
    df = pd.DataFrame(TRAINING_DATA, columns=["text", "label"])

    # Merge with external dataset.csv if it has the right columns
    if os.path.exists(DATASET_PATH):
        try:
            ext = pd.read_csv(DATASET_PATH)
            if {"text", "label"}.issubset(ext.columns):
                df = pd.concat([df, ext], ignore_index=True)
        except Exception as e:
            print(f"[model] Could not load dataset.csv: {e}")

    df.drop_duplicates(subset=["text"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


# ── Train ──────────────────────────────────────────────────────────────────────

def train_model(use_random_forest: bool = False) -> tuple:
    """
    Train the classifier pipeline.
    Returns (pipeline, accuracy, report_str).
    """
    df     = build_dataset()
    X, y   = df["text"].tolist(), df["label"].tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    if use_random_forest:
        clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    else:
        clf = LogisticRegression(max_iter=1000, random_state=42, C=1.0)

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=clean_text,
            stop_words="english",
            max_features=2000,
            ngram_range=(1, 2),
        )),
        ("clf", clf),
    ])

    pipeline.fit(X_train, y_train)
    y_pred   = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report   = classification_report(y_test, y_pred, zero_division=0)

    # Save model to disk
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipeline, f)

    print(f"[model] Accuracy: {accuracy:.2%}")
    print(report)
    return pipeline, accuracy, report


# ── Load ───────────────────────────────────────────────────────────────────────

def load_model():
    """Load saved model; train fresh if not found."""
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)
    print("[model] No saved model found — training now…")
    pipeline, _, _ = train_model()
    return pipeline


# ── Predict ────────────────────────────────────────────────────────────────────

def classify_articles(df: pd.DataFrame, model=None) -> pd.DataFrame:
    """
    Add a 'threat_category' column to the DataFrame.
    Uses 'combined_text' if available, else 'headline'.
    """
    if model is None:
        model = load_model()

    text_col = "combined_text" if "combined_text" in df.columns else "headline"
    texts = df[text_col].fillna("").astype(str).tolist()

    df = df.copy()
    df["threat_category"] = model.predict(texts)

    # Confidence scores (max probability)
    probs = model.predict_proba(texts)
    df["confidence"] = (np.max(probs, axis=1) * 100).round(1)

    return df


# ── Category stats ─────────────────────────────────────────────────────────────

def get_category_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Return count and percentage of each threat category."""
    if "threat_category" not in df.columns:
        return pd.DataFrame()
    counts = df["threat_category"].value_counts().reset_index()
    counts.columns = ["category", "count"]
    counts["percentage"] = (counts["count"] / counts["count"].sum() * 100).round(1)
    return counts


if __name__ == "__main__":
    pipeline, acc, report = train_model()
    print(f"Model saved. Accuracy: {acc:.2%}")

    test_texts = [
        "Ransomware encrypts hospital files demanding bitcoin payment",
        "Phishing email steals Microsoft 365 credentials",
        "Critical CVE vulnerability patched in Chrome browser",
    ]
    preds = pipeline.predict(test_texts)
    for text, pred in zip(test_texts, preds):
        print(f"  [{pred}] {text[:60]}")
