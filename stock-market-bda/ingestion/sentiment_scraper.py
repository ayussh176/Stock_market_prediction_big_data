"""
══════════════════════════════════════════════════════════════
 Sentiment Scraper — Twitter/X Stock Sentiment Analysis
 Uses Tweepy to fetch stock-related tweets, computes
 TextBlob sentiment polarity, and saves results to CSV.
══════════════════════════════════════════════════════════════
"""

import os
import sys
import csv
from datetime import datetime, timedelta
from collections import defaultdict

import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

load_dotenv()

# ══════════════════════ Twitter API Credentials ══════════════════════

TWITTER_BEARER_TOKEN = os.getenv("TWITTER_BEARER_TOKEN", "")
TWITTER_API_KEY = os.getenv("TWITTER_API_KEY", "")
TWITTER_API_SECRET = os.getenv("TWITTER_API_SECRET", "")
TWITTER_ACCESS_TOKEN = os.getenv("TWITTER_ACCESS_TOKEN", "")
TWITTER_ACCESS_SECRET = os.getenv("TWITTER_ACCESS_SECRET", "")

# ══════════════════════ Configuration ══════════════════════

STOCK_SYMBOLS = os.getenv(
    "STOCK_SYMBOLS",
    "RELIANCE.NS,TCS.NS,INFY.NS,HDFCBANK.NS,ICICIBANK.NS,"
    "SBIN.NS,BHARTIARTL.NS,ITC.NS,KOTAKBANK.NS,LT.NS"
).split(",")

OUTPUT_DIR = os.getenv("BRONZE_LAYER_LOCAL", "./data/bronze")
SENTIMENT_FILE = os.path.join(OUTPUT_DIR, "sentiment_data.csv")
MAX_TWEETS_PER_SYMBOL = 100


def get_clean_symbol(symbol: str) -> str:
    """Strip exchange suffix from symbol (e.g., RELIANCE.NS → RELIANCE)."""
    return symbol.replace(".NS", "").replace(".BO", "")


def create_tweepy_client():
    """
    Create a Tweepy client using bearer token authentication.
    Falls back to API v1.1 if v2 client fails.
    """
    try:
        import tweepy

        if TWITTER_BEARER_TOKEN and TWITTER_BEARER_TOKEN != "your_bearer_token_here":
            # Twitter API v2 client
            client = tweepy.Client(
                bearer_token=TWITTER_BEARER_TOKEN,
                wait_on_rate_limit=True
            )
            print("[✓] Tweepy v2 client created (Bearer Token)")
            return client, "v2"
        elif TWITTER_API_KEY and TWITTER_API_KEY != "your_api_key_here":
            # Twitter API v1.1 fallback
            auth = tweepy.OAuthHandler(TWITTER_API_KEY, TWITTER_API_SECRET)
            auth.set_access_token(TWITTER_ACCESS_TOKEN, TWITTER_ACCESS_SECRET)
            api = tweepy.API(auth, wait_on_rate_limit=True)
            print("[✓] Tweepy v1.1 client created (OAuth)")
            return api, "v1"
        else:
            print("[⚠] No valid Twitter credentials found in .env")
            print("    → Using synthetic sentiment data for demonstration")
            return None, None

    except ImportError:
        print("[⚠] tweepy not installed. Using synthetic sentiment data.")
        return None, None
    except Exception as e:
        print(f"[✗] Tweepy client error: {e}")
        return None, None


def search_tweets_v2(client, query: str, max_results: int = 100):
    """Search tweets using Twitter API v2."""
    import tweepy

    tweets = []
    try:
        response = client.search_recent_tweets(
            query=f"{query} stock -is:retweet lang:en",
            max_results=min(max_results, 100),
            tweet_fields=["created_at", "text", "public_metrics"]
        )
        if response.data:
            tweets = [tweet.text for tweet in response.data]
            print(f"    → Fetched {len(tweets)} tweets for '{query}'")
    except Exception as e:
        print(f"    [✗] v2 search error for '{query}': {e}")

    return tweets


def search_tweets_v1(api, query: str, max_results: int = 100):
    """Search tweets using Twitter API v1.1."""
    import tweepy

    tweets = []
    try:
        for tweet in tweepy.Cursor(
            api.search_tweets,
            q=f"{query} stock -filter:retweets",
            lang="en",
            tweet_mode="extended"
        ).items(max_results):
            tweets.append(tweet.full_text)
        print(f"    → Fetched {len(tweets)} tweets for '{query}'")
    except Exception as e:
        print(f"    [✗] v1 search error for '{query}': {e}")

    return tweets


def compute_sentiment(tweets: list) -> dict:
    """
    Compute average sentiment polarity for a list of tweet texts
    using TextBlob.

    Returns:
        dict with tweet_count and avg_polarity (-1 to +1)
    """
    try:
        from textblob import TextBlob
    except ImportError:
        print("[⚠] textblob not installed. Using random polarity.")
        import random
        return {
            "tweet_count": len(tweets),
            "avg_polarity": round(random.uniform(-0.3, 0.5), 4)
        }

    if not tweets:
        return {"tweet_count": 0, "avg_polarity": 0.0}

    polarities = []
    for text in tweets:
        try:
            blob = TextBlob(text)
            polarities.append(blob.sentiment.polarity)
        except Exception:
            continue

    avg_polarity = sum(polarities) / len(polarities) if polarities else 0.0

    return {
        "tweet_count": len(tweets),
        "avg_polarity": round(avg_polarity, 4)
    }


def generate_synthetic_sentiment(symbols: list) -> list:
    """
    Generate synthetic sentiment data when Twitter API is unavailable.
    Uses realistic random distributions for demonstration.
    """
    import random

    print("[→] Generating synthetic sentiment data...")
    results = []

    for symbol in symbols:
        clean = get_clean_symbol(symbol)

        # Generate for last 30 days
        for days_ago in range(30):
            date = (datetime.now() - timedelta(days=days_ago)).strftime("%Y-%m-%d")
            tweet_count = random.randint(20, 200)
            # Slightly positive bias (stocks tend to have positive sentiment)
            avg_polarity = round(random.gauss(0.1, 0.25), 4)
            avg_polarity = max(-1.0, min(1.0, avg_polarity))

            results.append({
                "symbol": clean,
                "date": date,
                "tweet_count": tweet_count,
                "avg_polarity": avg_polarity
            })

    return results


def scrape_sentiment():
    """
    Main pipeline: scrape tweets for each stock symbol,
    compute sentiment, and save to CSV.
    """
    print("═" * 60)
    print("  Stock Sentiment Scraper")
    print(f"  Symbols: {len(STOCK_SYMBOLS)} stocks")
    print(f"  Output : {SENTIMENT_FILE}")
    print("═" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Try to create Tweepy client
    client, version = create_tweepy_client()

    results = []

    if client is None:
        # No valid API credentials → generate synthetic data
        results = generate_synthetic_sentiment(STOCK_SYMBOLS)
    else:
        # Real API scraping
        today = datetime.now().strftime("%Y-%m-%d")

        for i, symbol in enumerate(STOCK_SYMBOLS, 1):
            clean = get_clean_symbol(symbol)
            print(f"\n[{i}/{len(STOCK_SYMBOLS)}] Scraping sentiment for {clean}")

            # Search tweets
            if version == "v2":
                tweets = search_tweets_v2(client, clean, MAX_TWEETS_PER_SYMBOL)
            else:
                tweets = search_tweets_v1(client, clean, MAX_TWEETS_PER_SYMBOL)

            # Compute sentiment
            sentiment = compute_sentiment(tweets)

            results.append({
                "symbol": clean,
                "date": today,
                "tweet_count": sentiment["tweet_count"],
                "avg_polarity": sentiment["avg_polarity"]
            })

            print(f"    Sentiment: polarity={sentiment['avg_polarity']}, "
                  f"tweets={sentiment['tweet_count']}")

    # ── Save Results to CSV ──
    df = pd.DataFrame(results)
    df.to_csv(SENTIMENT_FILE, index=False)
    print(f"\n[✓] Sentiment data saved to {SENTIMENT_FILE}")
    print(f"    Total records: {len(results)}")

    # ── Summary ──
    print("\n" + "═" * 60)
    print("  Sentiment Summary")
    print("═" * 60)
    summary = df.groupby("symbol").agg(
        avg_polarity=("avg_polarity", "mean"),
        total_tweets=("tweet_count", "sum")
    ).round(4)
    print(summary.to_string())
    print("═" * 60)

    return df


if __name__ == "__main__":
    scrape_sentiment()
