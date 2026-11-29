"""
app.py — CyberSec Intelligence Dashboard
Streamlit-powered dark-themed cybersecurity news analysis dashboard.
"""
import os
import io
import time
import warnings
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from model import CATEGORIES
warnings.filterwarnings("ignore")
# ── Must be first Streamlit call ───────────────────────────────────────────────
st.set_page_config(
    page_title="CyberSec Intelligence Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)
# ── Custom CSS — dark cyber theme ──────────────────────────────────────────────
st.html("""
<style>
/* ── Global ── */
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Exo+2:wght@300;400;600;700&display=swap');
html, body, [class*="css"] {
    font-family: 'Exo 2', sans-serif;
    background-color: #050d1a;
    color: #c8d8e8;
}
/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0a1628 0%, #050d1a 100%);
    border-right: 1px solid #1a3a5c;
}
[data-testid="stSidebar"] * { color: #a0c0e0 !important; }
/* ── Metric cards ── */
[data-testid="stMetric"] {
    background: linear-gradient(135deg, #0d1f35 0%, #0a1628 100%);
    border: 1px solid #1e4060;
    border-radius: 10px;
    padding: 16px !important;
    box-shadow: 0 0 15px rgba(0, 170, 255, 0.08);
}
[data-testid="stMetricValue"] {
    font-family: 'Share Tech Mono', monospace;
    color: #00d4ff !important;
    font-size: 2rem !important;
}
[data-testid="stMetricLabel"] { color: #6a9fc0 !important; }
/* ── Headers ── */
h1, h2, h3 {
    font-family: 'Share Tech Mono', monospace;
    color: #00d4ff !important;
    letter-spacing: 1px;
}
h1 { text-shadow: 0 0 20px rgba(0, 212, 255, 0.4); }
/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #003d6b 0%, #00254a 100%);
    color: #00d4ff !important;
    border: 1px solid #005a9e;
    border-radius: 6px;
    font-family: 'Share Tech Mono', monospace;
    letter-spacing: 1px;
    transition: all 0.2s;
    width: 100%;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #005a9e 0%, #003d6b 100%);
    box-shadow: 0 0 12px rgba(0, 212, 255, 0.35);
    border-color: #00d4ff;
}
/* ── Dataframe ── */
[data-testid="stDataFrame"] {
    border: 1px solid #1a3a5c;
    border-radius: 8px;
}
/* ── Text input ── */
.stTextInput input, .stSelectbox select {
    background: #0d1f35 !important;
    border: 1px solid #1e4060 !important;
    color: #c8d8e8 !important;
    border-radius: 6px;
}
/* ── Progress bar ── */
.stProgress > div > div { background-color: #00d4ff !important; }
/* ── Divider ── */
hr { border-color: #1a3a5c; }
/* ── Success / error / info ── */
.stSuccess { background: rgba(0, 212, 100, 0.1) !important; border-color: #00d464 !important; }
.stError   { background: rgba(255, 60,  60, 0.1) !important; border-color: #ff3c3c !important; }
.stInfo    { background: rgba(0, 150, 255, 0.1) !important; border-color: #0096ff !important; }
/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] { background: #0a1628; border-bottom: 2px solid #1a3a5c; }
.stTabs [data-baseweb="tab"]      { color: #6a9fc0 !important; }
.stTabs [aria-selected="true"]    { color: #00d4ff !important; border-bottom: 2px solid #00d4ff !important; }
/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #050d1a; }
::-webkit-scrollbar-thumb { background: #1a3a5c; border-radius: 3px; }
/* ── Glowing header bar ── */
.cyber-header {
    background: linear-gradient(90deg, #003d6b, #001a30, #003d6b);
    border: 1px solid #005a9e;
    border-radius: 10px;
    padding: 16px 24px;
    margin-bottom: 20px;
    text-align: center;
    box-shadow: 0 0 30px rgba(0, 100, 180, 0.2);
}
.cyber-header h1 { margin: 0; font-size: 1.8rem; }
.cyber-header p  { margin: 4px 0 0; color: #6a9fc0; font-size: 0.85rem; }
/* ── Threat badge ── */
.badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 12px;
    font-size: 0.75rem;
    font-family: 'Share Tech Mono', monospace;
    font-weight: 600;
}
</style>
""")
# ── Lazy imports (heavy) ───────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_model():
    from model import load_model
    return load_model()
# ── Colour map for categories ──────────────────────────────────────────────────
CATEGORY_COLORS = {
    "Ransomware":            "#ff4c4c",
    "Malware":               "#ff8c00",
    "Phishing":              "#ffdc00",
    "Data Breach":           "#00d4ff",
    "Vulnerability":         "#a855f7",
    "General Security News": "#22c55e",
}
# ── Helper: load data ──────────────────────────────────────────────────────────
def load_data() -> pd.DataFrame:
    from scraper      import load_csv
    from nlp_processor import process_dataframe
    from model        import classify_articles
    df = load_csv()
    if df.empty:
        return df
    df = process_dataframe(df)
    model = get_model()
    df = classify_articles(df, model)
    return df
# ── Helper: scrape fresh data ──────────────────────────────────────────────────
def run_scraper() -> pd.DataFrame:
    from scraper       import scrape_all
    from nlp_processor import process_dataframe
    from model         import classify_articles
    progress_bar = st.progress(0)
    status_text  = st.empty()
    def cb(pct, msg):
        progress_bar.progress(pct)
        status_text.text(f"⚡ {msg}")
    df = scrape_all(progress_callback=cb)
    progress_bar.empty()
    status_text.empty()
    if df.empty:
        st.warning("⚠️ No articles scraped — check your internet connection.")
        return df
    df = process_dataframe(df)
    model = get_model()
    df = classify_articles(df, model)
    return df
# ── Plots ──────────────────────────────────────────────────────────────────────
PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#c8d8e8", family="Exo 2"),
    margin=dict(l=20, r=20, t=40, b=20),
)
def plot_pie(df: pd.DataFrame) -> go.Figure:
    counts = df["threat_category"].value_counts().reset_index()
    counts.columns = ["category", "count"]
    colors = [CATEGORY_COLORS.get(c, "#888") for c in counts["category"]]
    fig = go.Figure(go.Pie(
        labels=counts["category"],
        values=counts["count"],
        hole=0.45,
        marker=dict(colors=colors, line=dict(color="#050d1a", width=2)),
        textinfo="label+percent",
        textfont=dict(size=12),
        hovertemplate="<b>%{label}</b><br>Count: %{value}<br>%{percent}<extra></extra>",
    ))
    fig.update_layout(title="Threat Category Distribution", **PLOTLY_LAYOUT)
    return fig
def plot_bar_sources(df: pd.DataFrame) -> go.Figure:
    counts = df["source"].value_counts().reset_index()
    counts.columns = ["source", "count"]
    fig = go.Figure(go.Bar(
        x=counts["count"],
        y=counts["source"],
        orientation="h",
        marker=dict(
            color=counts["count"],
            colorscale=[[0, "#003d6b"], [1, "#00d4ff"]],
            line=dict(color="#001a30", width=1),
        ),
        hovertemplate="<b>%{y}</b><br>Articles: %{x}<extra></extra>",
    ))
    fig.update_layout(
        title="Articles by Source",
        xaxis_title="Count",
        yaxis_title="",
        **PLOTLY_LAYOUT,
    )
    return fig
def plot_keyword_bar(kw_df: pd.DataFrame) -> go.Figure:
    top = kw_df.head(15)
    fig = go.Figure(go.Bar(
        x=top["keyword"],
        y=top["count"],
        marker=dict(
            color=top["count"],
            colorscale=[[0, "#003d6b"], [0.5, "#0096ff"], [1, "#00d4ff"]],
        ),
        hovertemplate="<b>%{x}</b><br>Occurrences: %{y}<extra></extra>",
    ))
    fig.update_layout(
        title="Top Cybersecurity Keyword Frequencies",
        xaxis_title="Keyword",
        yaxis_title="Count",
        **PLOTLY_LAYOUT,
    )
    return fig
def plot_timeline(df: pd.DataFrame) -> go.Figure:
    """Articles per day timeline (best-effort date parsing)."""
    df2 = df.copy()
    df2["date_parsed"] = pd.to_datetime(df2["date"], errors="coerce", utc=True)
    df2 = df2.dropna(subset=["date_parsed"])
    if df2.empty:
        return None
    df2["day"] = df2["date_parsed"].dt.date
    daily = df2.groupby("day").size().reset_index(name="count")
    fig = go.Figure(go.Scatter(
        x=daily["day"],
        y=daily["count"],
        mode="lines+markers",
        line=dict(color="#00d4ff", width=2),
        marker=dict(color="#00d4ff", size=6),
        fill="tozeroy",
        fillcolor="rgba(0,212,255,0.08)",
        hovertemplate="Date: %{x}<br>Articles: %{y}<extra></extra>",
    ))
    fig.update_layout(
        title="Articles Published Over Time",
        xaxis_title="Date",
        yaxis_title="Count",
        **PLOTLY_LAYOUT,
    )
    return fig
def make_wordcloud(text: str) -> plt.Figure:
    wc = WordCloud(
        width=900, height=400,
        background_color="black",
        colormap="cool",
        max_words=120,
        prefer_horizontal=0.85,
        collocations=False,
    ).generate(text or "cybersecurity threat intelligence")
    fig, ax = plt.subplots(figsize=(9, 4), facecolor="black")
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    plt.tight_layout(pad=0)
    return fig
# ── Sidebar ────────────────────────────────────────────────────────────────────
def render_sidebar(df: pd.DataFrame) -> tuple[str, str, str]:
    with st.sidebar:
        st.markdown("## 🛡️ CyberSec Intel")
        st.caption("AI-Powered Threat Dashboard")
        st.divider()
        # ── Scrape button
        if st.button("⚡ Scrape Live News", use_container_width=True):
            with st.spinner("Connecting to threat feeds…"):
                fresh = run_scraper()
            if not fresh.empty:
                st.session_state["df"] = fresh
                st.success(f"✅ Fetched {len(fresh)} articles!")
            st.rerun()
        st.divider()
        st.markdown("### 🔍 Filters")
        # ── Source filter
        sources = ["All Sources"] + (sorted(df["source"].unique().tolist()) if not df.empty else [])
        source_filter = st.selectbox("Source", sources)
        # ── Category filter
        cats = ["All Categories"] + CATEGORIES
        cat_filter = st.selectbox("Threat Category", cats)
        # ── Search
        search_query = st.text_input("🔎 Search headlines…", placeholder="ransomware, CVE, …")
        st.divider()
        # ── Stats
        if not df.empty:
            st.markdown("### 📊 Quick Stats")
            st.metric("Total Articles", len(df))
            st.metric("Sources",        df["source"].nunique() if "source" in df.columns else 0)
            if "threat_category" in df.columns:
                top_cat = df["threat_category"].value_counts().idxmax()
                st.metric("Top Threat", top_cat)
        st.divider()
        st.caption("🤖 Powered by NLP + ML\n\nScrapes live cybersecurity feeds and classifies threats using TF-IDF + Logistic Regression.")
    return source_filter, cat_filter, search_query
# ── Apply filters ──────────────────────────────────────────────────────────────
def apply_filters(df: pd.DataFrame, source: str, category: str, query: str) -> pd.DataFrame:
    if df.empty:
        return df
    if source != "All Sources":
        df = df[df["source"] == source]
    if category != "All Categories":
        df = df[df["threat_category"] == category]
    if query.strip():
        mask = (
            df["headline"].str.contains(query, case=False, na=False) |
            df.get("summary", pd.Series(dtype=str)).str.contains(query, case=False, na=False)
        )
        df = df[mask]
    return df
# ── Main app ───────────────────────────────────────────────────────────────────
def main():
    # ── Session state init
    if "df" not in st.session_state:
        with st.spinner("Loading data…"):
            st.session_state["df"] = load_data()
    df_full = st.session_state["df"]
    # ── Sidebar & filters
    source_filter, cat_filter, search_query = render_sidebar(df_full)
    df = apply_filters(df_full, source_filter, cat_filter, search_query)
    # ── Header
    st.markdown("""
    <div class="cyber-header">
        <h1>🛡️ CyberSec Intelligence Dashboard</h1>
        <p>Real-time cybersecurity threat analysis powered by NLP & Machine Learning</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Empty state
    if df_full.empty:
        st.info("📡 No data yet. Click **⚡ Scrape Live News** in the sidebar to fetch the latest threat intelligence.")
        return

    # ── KPI row
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1: st.metric("📰 Articles", len(df))
    with col2: st.metric("🌐 Sources",  df["source"].nunique() if "source" in df.columns else 0)
    with col3:
        if "threat_category" in df.columns:
            ransomware_count = len(df[df["threat_category"] == "Ransomware"])
            st.metric("🔴 Ransomware", ransomware_count)
    with col4:
        if "threat_category" in df.columns:
            breach_count = len(df[df["threat_category"] == "Data Breach"])
            st.metric("💧 Breaches", breach_count)
    with col5:
        if "confidence" in df.columns:
            avg_conf = df["confidence"].mean()
            st.metric("🎯 Avg Confidence", f"{avg_conf:.1f}%")

    st.divider()

    # ── Tabs
    tabs = st.tabs([
        "📋 News Feed",
        "📊 Analytics",
        "☁️ Word Cloud",
        "🧠 Model Info",
    ])

    # ─────────────────────────────────────────────
    with tabs[0]:   # NEWS FEED
        st.markdown(f"### 📡 Threat Intelligence Feed  &nbsp; `{len(df)} results`")

        # Download button
        csv_bytes = df.to_csv(index=False).encode()
        st.download_button(
            label="⬇️ Download CSV",
            data=csv_bytes,
            file_name="cybersec_threats.csv",
            mime="text/csv",
        )

        # Display table
        display_cols = [c for c in ["headline", "threat_category", "confidence", "source", "date", "link"]
                        if c in df.columns]
        st.dataframe(
            df[display_cols].reset_index(drop=True),
            use_container_width=True,
            height=450,
            column_config={
                "link": st.column_config.LinkColumn("🔗 Link"),
                "confidence": st.column_config.ProgressColumn(
                    "Confidence %", min_value=0, max_value=100, format="%.1f%%"
                ),
                "threat_category": st.column_config.TextColumn("🏷️ Category"),
            },
        )

    # ─────────────────────────────────────────────
    with tabs[1]:   # ANALYTICS
        if "threat_category" not in df.columns:
            st.warning("Run the scraper first to generate analytics.")
        else:
            row1_col1, row1_col2 = st.columns(2)
            with row1_col1:
                st.plotly_chart(plot_pie(df), use_container_width=True)
            with row1_col2:
                if "source" in df.columns:
                    st.plotly_chart(plot_bar_sources(df), use_container_width=True)

            # Keyword frequency
            from nlp_processor import get_keyword_frequencies
            kw_df = get_keyword_frequencies(df)
            if not kw_df.empty:
                st.plotly_chart(plot_keyword_bar(kw_df), use_container_width=True)

            # Timeline
            fig_tl = plot_timeline(df)
            if fig_tl:
                st.plotly_chart(fig_tl, use_container_width=True)

            # Category breakdown table
            st.markdown("#### 🗂️ Category Breakdown")
            from model import get_category_stats
            stats = get_category_stats(df)
            if not stats.empty:
                for _, row in stats.iterrows():
                    color = CATEGORY_COLORS.get(row["category"], "#888")
                    bar_w = int(row["percentage"] * 3)
                    st.markdown(
                        f"<div style='margin:4px 0'>"
                        f"<span style='color:{color};font-weight:600;width:180px;display:inline-block'>"
                        f"{row['category']}</span>"
                        f"<span style='background:{color};display:inline-block;height:14px;"
                        f"width:{bar_w}px;border-radius:3px;margin:0 8px;vertical-align:middle'></span>"
                        f"<span style='color:#6a9fc0'>{row['count']} ({row['percentage']}%)</span>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

    # ─────────────────────────────────────────────
    with tabs[2]:   # WORD CLOUD
        st.markdown("### ☁️ Keyword Cloud")
        from nlp_processor import get_wordcloud_text
        wc_text = get_wordcloud_text(df)
        if wc_text.strip():
            fig_wc = make_wordcloud(wc_text)
            st.pyplot(fig_wc, use_container_width=True)
        else:
            st.info("Not enough text to generate a word cloud.")

        # Detected keywords table
        if "detected_keywords" in df.columns:
            st.markdown("#### 🔑 Articles with Detected Keywords")
            kw_df_display = df[df["detected_keywords"].str.strip() != ""][
                ["headline", "detected_keywords", "threat_category"]
            ].head(30)
            st.dataframe(kw_df_display, use_container_width=True, height=300)

    # ─────────────────────────────────────────────
    with tabs[3]:   # MODEL INFO
        st.markdown("### 🧠 Model Information & Training")
        st.markdown("""
        **Algorithm:** Logistic Regression with TF-IDF features  
        **Feature extraction:** TF-IDF (unigrams + bigrams, max 2000 features)  
        **Training split:** 80% train / 20% test  
        **Categories:** Malware · Phishing · Ransomware · Data Breach · Vulnerability · General Security News
        """)

        if st.button("🔄 Retrain Model", use_container_width=True):
            with st.spinner("Training model on dataset…"):
                from model import train_model
                pipeline, acc, report = train_model()
            st.success(f"✅ Model retrained — accuracy: **{acc:.2%}**")
            st.code(report, language="text")

        st.divider()
        st.markdown("#### 🏷️ Sample Predictions")
        test_headlines = [
            "LockBit ransomware group encrypts hospital systems demanding bitcoin",
            "Phishing email impersonates Microsoft to steal Office365 credentials",
            "Critical zero-day CVE vulnerability patched in Chrome browser",
            "Major data breach exposes 40 million credit card records",
            "New banking trojan malware targets Android devices in Europe",
        ]
        try:
            model = get_model()
            preds = model.predict(test_headlines)
            probs = model.predict_proba(test_headlines)
            confs = (np.max(probs, axis=1) * 100).round(1)
            for headline, pred, conf in zip(test_headlines, preds, confs):
                color = CATEGORY_COLORS.get(pred, "#888")
                st.markdown(
                    f"<div style='padding:8px;margin:4px 0;background:#0d1f35;"
                    f"border-left:3px solid {color};border-radius:4px'>"
                    f"<span style='color:{color};font-weight:600'>[{pred}]</span> "
                    f"<span style='color:#c8d8e8'>{headline}</span> "
                    f"<span style='color:#6a9fc0;float:right'>{conf}%</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
        except Exception as e:
            st.error(f"Model error: {e}")


if __name__ == "__main__":
    main()
