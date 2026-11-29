"""
scraper.py — Web Scraping Module
Scrapes cybersecurity news from multiple sources and saves to CSV.
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
from datetime import datetime
import time
import os
import random

# ── Headers to mimic a real browser ───────────────────────────────────────────
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
CSV_PATH = os.path.join(DATA_DIR, "scraped_news.csv")

os.makedirs(DATA_DIR, exist_ok=True)


# ── Individual scrapers ────────────────────────────────────────────────────────

def scrape_hackernews(limit: int = 20) -> list[dict]:
    """Scrape The Hacker News for cybersecurity articles."""
    articles = []
    url = "https://thehackernews.com/"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        posts = soup.find_all("div", class_="body-post", limit=limit)
        for post in posts:
            try:
                title_tag = post.find("h2", class_="home-title")
                link_tag  = post.find("a", class_="story-link")
                desc_tag  = post.find("div", class_="home-desc")
                date_tag  = post.find("span", class_="h-datetime")

                headline = title_tag.get_text(strip=True) if title_tag else "N/A"
                link     = link_tag["href"]             if link_tag  else "N/A"
                summary  = desc_tag.get_text(strip=True) if desc_tag  else "N/A"
                date     = date_tag.get_text(strip=True) if date_tag  else str(datetime.today().date())

                if headline != "N/A":
                    articles.append({
                        "headline": headline,
                        "summary":  summary,
                        "link":     link,
                        "date":     date,
                        "source":   "The Hacker News",
                    })
            except Exception:
                continue

    except Exception as e:
        print(f"[scraper] HackerNews error: {e}")

    return articles


def scrape_securityweek(limit: int = 15) -> list[dict]:
    """Scrape SecurityWeek for cybersecurity articles."""
    articles = []
    url = "https://www.securityweek.com/"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        # SecurityWeek uses article tags
        posts = soup.find_all("article", limit=limit)
        for post in posts:
            try:
                title_tag = post.find(["h2", "h3"])
                link_tag  = post.find("a", href=True)
                desc_tag  = post.find("p")
                time_tag  = post.find("time")

                headline = title_tag.get_text(strip=True) if title_tag else "N/A"
                href     = link_tag["href"]               if link_tag  else "N/A"
                link     = href if href.startswith("http") else "https://www.securityweek.com" + href
                summary  = desc_tag.get_text(strip=True)  if desc_tag  else "N/A"
                date     = time_tag.get("datetime", str(datetime.today().date())) if time_tag else str(datetime.today().date())

                if headline != "N/A":
                    articles.append({
                        "headline": headline,
                        "summary":  summary,
                        "link":     link,
                        "date":     date,
                        "source":   "SecurityWeek",
                    })
            except Exception:
                continue

    except Exception as e:
        print(f"[scraper] SecurityWeek error: {e}")

    return articles


def scrape_itsecurityguru(limit: int = 15) -> list[dict]:
    """Scrape IT Security Guru for cybersecurity articles."""
    articles = []
    url = "https://www.itsecurityguru.org/"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        posts = soup.find_all("article", limit=limit)
        for post in posts:
            try:
                title_tag = post.find(["h2", "h3"])
                link_tag  = title_tag.find("a", href=True) if title_tag else None
                desc_tag  = post.find("div", class_=lambda c: c and "entry" in c.lower())
                time_tag  = post.find("time")

                headline = title_tag.get_text(strip=True) if title_tag else "N/A"
                link     = link_tag["href"]               if link_tag  else "N/A"
                summary  = desc_tag.get_text(strip=True)[:300] if desc_tag else "N/A"
                date     = time_tag.get("datetime", str(datetime.today().date())) if time_tag else str(datetime.today().date())

                if headline != "N/A":
                    articles.append({
                        "headline": headline,
                        "summary":  summary,
                        "link":     link,
                        "date":     date,
                        "source":   "IT Security Guru",
                    })
            except Exception:
                continue

    except Exception as e:
        print(f"[scraper] ITSecurityGuru error: {e}")

    return articles


def scrape_infosecurity_magazine(limit: int = 15) -> list[dict]:
    """Scrape Infosecurity Magazine for cybersecurity articles."""
    articles = []
    url = "https://www.infosecurity-magazine.com/news/"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        posts = soup.find_all("article", limit=limit)
        for post in posts:
            try:
                title_tag = post.find(["h2", "h3", "h4"])
                link_tag  = post.find("a", href=True)
                desc_tag  = post.find("p")
                time_tag  = post.find("time")

                headline = title_tag.get_text(strip=True) if title_tag else "N/A"
                href     = link_tag["href"]               if link_tag  else "N/A"
                link     = href if href.startswith("http") else "https://www.infosecurity-magazine.com" + href
                summary  = desc_tag.get_text(strip=True)  if desc_tag  else "N/A"
                date     = time_tag.get("datetime", str(datetime.today().date())) if time_tag else str(datetime.today().date())

                if headline != "N/A":
                    articles.append({
                        "headline": headline,
                        "summary":  summary,
                        "link":     link,
                        "date":     date,
                        "source":   "Infosecurity Magazine",
                    })
            except Exception:
                continue

    except Exception as e:
        print(f"[scraper] InfosecurityMag error: {e}")

    return articles


# ── Master scrape function ─────────────────────────────────────────────────────

def scrape_all(progress_callback=None) -> pd.DataFrame:
    """
    Run all scrapers, combine results, deduplicate, and save to CSV.
    progress_callback(float 0-1, str message) — optional Streamlit progress hook.
    """
    all_articles = []
    scrapers = [
        ("The Hacker News",       scrape_hackernews),
        ("SecurityWeek",          scrape_securityweek),
        ("IT Security Guru",      scrape_itsecurityguru),
        ("Infosecurity Magazine",  scrape_infosecurity_magazine),
    ]

    for idx, (name, fn) in enumerate(scrapers):
        if progress_callback:
            progress_callback((idx) / len(scrapers), f"Scraping {name}…")
        print(f"[scraper] Scraping {name}…")
        results = fn()
        all_articles.extend(results)
        time.sleep(random.uniform(0.5, 1.5))   # polite crawl delay

    if progress_callback:
        progress_callback(1.0, "Done scraping!")

    if not all_articles:
        print("[scraper] No articles scraped — returning empty DataFrame.")
        return pd.DataFrame(columns=["headline", "summary", "link", "date", "source"])

    df = pd.DataFrame(all_articles)
    df.drop_duplicates(subset=["headline"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    df["scraped_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    df.to_csv(CSV_PATH, index=False)
    print(f"[scraper] Saved {len(df)} articles to {CSV_PATH}")
    return df


def load_csv() -> pd.DataFrame:
    """Load previously scraped data from CSV."""
    if os.path.exists(CSV_PATH):
        return pd.read_csv(CSV_PATH)
    return pd.DataFrame(columns=["headline", "summary", "link", "date", "source"])


if __name__ == "__main__":
    df = scrape_all()
    print(df.head())
