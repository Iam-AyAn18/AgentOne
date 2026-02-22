"""
Indian Stock Market Analyst Bot
Uses Agno framework with Gemini 3 Flash, yfinance data, and Discord notifications.
"""

import os
from datetime import datetime
from typing import Optional

import pytz
import requests
import yfinance as yf
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from agno.agent import Agent
from agno.models.google import Gemini

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
load_dotenv()

IST = pytz.timezone("Asia/Kolkata")
DEFAULT_TICKERS = ["RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "^NSEI"]
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
DISCORD_WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL")


# ---------------------------------------------------------------------------
# Market hours (IST)
# ---------------------------------------------------------------------------
def is_indian_market_open() -> bool:
    """
    Return True only when Indian market is open: Monday–Friday, 09:15–15:30 IST.
    """
    now = datetime.now(IST)
    if now.weekday() >= 5:  # Saturday=5, Sunday=6
        return False
    open_time = now.replace(hour=9, minute=15, second=0, microsecond=0)
    close_time = now.replace(hour=15, minute=30, second=0, microsecond=0)
    return open_time <= now <= close_time


# ---------------------------------------------------------------------------
# Research: fetch last 5 minutes of 1m data + recent headlines
# ---------------------------------------------------------------------------
def fetch_market_data(tickers: Optional[list[str]] = None) -> str:
    """
    Fetch the last 5 minutes of 1-minute interval price data and recent
    headlines for the given tickers. Use for Indian NSE symbols.
    """
    tickers = tickers or DEFAULT_TICKERS
    ticker_list = " ".join(tickers)
    result_parts = []

    # Last 5 x 1m candles: request 1d of 1m data and take last 5 rows per ticker
    try:
        hist = yf.download(
            ticker_list,
            period="1d",
            interval="1m",
            group_by="ticker",
            progress=False,
            threads=False,
            auto_adjust=True,
        )
        if hist.empty:
            result_parts.append("Price data: unavailable (market may be closed or no data).")
        else:
            # Handle single vs multi-ticker column structure
            if len(tickers) == 1:
                hist = hist.copy()
                hist.columns = [f"{tickers[0]} {c}" for c in hist.columns]
            last_5 = hist.tail(5)
            result_parts.append("Last 5 minutes (1m candles):")
            result_parts.append(last_5.to_string())
    except Exception as e:
        result_parts.append(f"Price data error: {e}")

    # Recent headlines per ticker
    result_parts.append("\nRecent headlines:")
    for t in tickers:
        try:
            tk = yf.Ticker(t)
            news = getattr(tk, "news", None) or []
            headlines = [n.get("title", "") for n in news[:5]]
            result_parts.append(f"\n{t}: " + " | ".join(headlines or ["No headlines"]))
        except Exception as e:
            result_parts.append(f"\n{t}: headlines error: {e}")

    return "\n".join(result_parts)


# ---------------------------------------------------------------------------
# Analyst output schema
# ---------------------------------------------------------------------------
class MarketAnalysis(BaseModel):
    sentiment: str = Field(description="One of: Bullish, Bearish, Neutral")
    confidence_score: int = Field(description="Confidence as integer 0-100 (percentage)")
    reason: str = Field(description="One-sentence reason for the sentiment")


# ---------------------------------------------------------------------------
# Agents
# ---------------------------------------------------------------------------
def get_research_agent() -> Agent:
    """Research agent with tool to fetch last 5 min 1m data and headlines."""
    return Agent(
        name="ResearchAgent",
        model=Gemini(id="gemini-2.0-flash"),  # lightweight for tool use
        tools=[fetch_market_data],
        markdown=True,
        instructions=[
            "You are a market data researcher for Indian equities (NSE).",
            "When asked for market data, call fetch_market_data to get the latest 5-minute "
            "1m price data and recent headlines for the default tickers.",
            "Return the raw data in a clear, concise summary suitable for an analyst.",
        ],
    )


def get_analyst_agent() -> Agent:
    """Analyst agent using Gemini 3 Flash; outputs Sentiment, Confidence %, Reason."""
    return Agent(
        name="AnalystAgent",
        model=Gemini(id="gemini-3-flash-preview"),
        markdown=True,
        output_schema=MarketAnalysis,
        instructions=[
            "You are an Indian stock market analyst. Given market data (prices and headlines), "
            "produce a single overall market view.",
            "Output exactly: Sentiment (Bullish/Bearish/Neutral), Confidence Score (0-100%), "
            "and a one-sentence Reason.",
        ],
    )


# ---------------------------------------------------------------------------
# Discord
# ---------------------------------------------------------------------------
def send_discord_embed(
    title: str,
    sentiment: str,
    confidence: int,
    reason: str,
    webhook_url: Optional[str] = None,
) -> None:
    webhook_url = webhook_url or DISCORD_WEBHOOK_URL
    if not webhook_url:
        print("DISCORD_WEBHOOK_URL not set; skipping Discord.")
        return
    sentiment_lower = sentiment.strip().lower()
    if "bullish" in sentiment_lower:
        color = 0x00FF00  # Green
    elif "bearish" in sentiment_lower:
        color = 0xFF0000  # Red
    else:
        color = 0x808080  # Grey (Neutral)
    payload = {
        "embeds": [
            {
                "title": title,
                "color": color,
                "fields": [
                    {"name": "Sentiment", "value": sentiment, "inline": True},
                    {"name": "Confidence", "value": f"{confidence}%", "inline": True},
                    {"name": "Reason", "value": reason, "inline": False},
                ],
                "footer": {"text": f"IST {datetime.now(IST).strftime('%Y-%m-%d %H:%M')}"},
            }
        ]
    }
    resp = requests.post(webhook_url, json=payload, timeout=10)
    resp.raise_for_status()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    if not is_indian_market_open():
        print("Exiting: Indian market is closed (Mon–Fri 09:15–15:30 IST only).")
        return
    if not GOOGLE_API_KEY:
        print("GOOGLE_API_KEY not set. Exiting.")
        return

    # 1) Research: gather data
    research_agent = get_research_agent()
    research_response = research_agent.run(
        "Fetch the latest 5-minute 1m price data and recent headlines for "
        "RELIANCE.NS, TCS.NS, INFY.NS, HDFCBANK.NS, and ^NSEI. Summarize the data clearly."
    )
    research_content = (
        research_response.content if hasattr(research_response, "content") else str(research_response)
    )
    if not research_content:
        research_content = "No research data returned."

    # 2) Analyst: structured analysis
    analyst_agent = get_analyst_agent()
    analyst_response = analyst_agent.run(
        f"Based on the following Indian market data, provide your analysis in the required "
        f"structured format (Sentiment, Confidence %, one-sentence Reason).\n\n{research_content}"
    )
    content = getattr(analyst_response, "content", None)
    if content is None:
        content = analyst_response
    if isinstance(content, MarketAnalysis):
        analysis = content
    elif isinstance(content, dict):
        analysis = MarketAnalysis(**content)
    else:
        # Fallback: try to parse or use defaults
        try:
            analysis = MarketAnalysis(
                sentiment="Neutral",
                confidence_score=50,
                reason=str(content)[:200],
            )
        except Exception:
            analysis = MarketAnalysis(
                sentiment="Neutral",
                confidence_score=50,
                reason="Analysis could not be parsed.",
            )

    # 3) Discord
    send_discord_embed(
        title="Indian Market Analysis",
        sentiment=analysis.sentiment,
        confidence=analysis.confidence_score,
        reason=analysis.reason,
    )
    print(f"Sentiment: {analysis.sentiment} | Confidence: {analysis.confidence_score}% | {analysis.reason}")


if __name__ == "__main__":
    main()
