from datetime import datetime, timezone
from typing import Dict, List, Optional
import yfinance as yf
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from data.mappings import candidate_yahoo_tickers
from utils.config import get_gemini_api_key, get_gemini_model, now_iso
from utils.logger import RunLogCollector, get_logger
from utils.schemas import DataTrace, NewsSentimentOutput

logger = get_logger("NewsAgent")


class NewsAgent:
    """Fetches real news and uses LangChain + Gemini to analyze news context."""

    def __init__(self, api_key: Optional[str] = None, model_name: Optional[str] = None, max_articles: int = 5):
        self.api_key = get_gemini_api_key(api_key)
        self.model_name = get_gemini_model(model_name)
        self.max_articles = max_articles
        self.llm = None
        if self.api_key:
            self.llm = ChatGoogleGenerativeAI(
                model=self.model_name,
                google_api_key=self.api_key,
                timeout=30,
                max_retries=1,
            )

    def run(self, context: Dict, run_logs: Optional[RunLogCollector] = None) -> None:
        market_data = context.get("market_data", {})
        symbol = market_data.get("symbol", "")
        company_name = market_data.get("company_name", symbol)

        if not symbol:
            context["news_analysis"] = {
                "sentiment": "neutral",
                "confidence": "Low",
                "news_count": 0,
                "summary": "No symbol provided for news analysis.",
                "key_drivers": [],
                "risk_flags": [],
                "articles": [],
                "trace": DataTrace(source="Yahoo Finance News", fetched_at=now_iso()).model_dump(),
            }
            return

        articles, resolved_ticker, fetch_trace = self.get_news(symbol)
        llm_result, llm_trace = self._analyze_with_llm(symbol, company_name, articles)

        context["news_analysis"] = {
            "symbol": symbol,
            "resolved_ticker": resolved_ticker,
            "sentiment": llm_result["sentiment"],
            "confidence": llm_result["confidence"],
            "news_count": len(articles),
            "summary": llm_result["summary"],
            "key_drivers": llm_result["key_drivers"],
            "risk_flags": llm_result["risk_flags"],
            "articles": articles,
            "trace": fetch_trace,
            "llm_trace": llm_trace,
        }

        logger.info(
            "NewsAgent | %s (%s) | articles=%d | sentiment=%s (%s)",
            symbol,
            resolved_ticker,
            len(articles),
            llm_result["sentiment"],
            llm_result["confidence"],
        )
        if run_logs:
            run_logs.add(
                "NewsAnalysis",
                f"Fetched {len(articles)} news articles for {symbol}; LLM sentiment={llm_result['sentiment']}",
                symbol=symbol,
                data={
                    "resolved_ticker": resolved_ticker,
                    "news_count": len(articles),
                    "sentiment": llm_result["sentiment"],
                    "confidence": llm_result["confidence"],
                    "key_drivers": llm_result["key_drivers"],
                    "risk_flags": llm_result["risk_flags"],
                    "articles": articles,
                    "trace": fetch_trace,
                    "llm_trace": llm_trace,
                },
            )

    def get_news(self, symbol: str) -> tuple[List[Dict], str, Dict]:
        fetched_at = now_iso()
        for ticker in candidate_yahoo_tickers(symbol):
            try:
                yf_ticker = yf.Ticker(ticker)
                news_items = yf_ticker.news or []
                if not news_items:
                    continue

                articles: List[Dict] = []
                for item in news_items[:self.max_articles]:
                    content = item.get("content", {}) if isinstance(item.get("content"), dict) else {}
                    title = item.get("title") or content.get("title") or ""
                    summary = item.get("summary") or content.get("summary") or content.get("description") or ""
                    publisher = item.get("publisher") or (
                        content.get("provider", {}).get("displayName", "")
                        if isinstance(content.get("provider"), dict)
                        else ""
                    )
                    pub_raw = item.get("pubDate") or content.get("pubDate") or item.get("providerPublishTime") or ""
                    if isinstance(pub_raw, (int, float)):
                        published_at = datetime.fromtimestamp(pub_raw, tz=timezone.utc).astimezone().isoformat(timespec="seconds")
                    else:
                        published_at = str(pub_raw)

                    link = item.get("link") or (
                        content.get("canonicalUrl", {}).get("url", "")
                        if isinstance(content.get("canonicalUrl"), dict)
                        else ""
                    )

                    if title.strip():
                        articles.append({
                            "title": title.strip(),
                            "summary": summary.strip(),
                            "publisher": publisher.strip(),
                            "published_at": published_at,
                            "link": link,
                        })

                if articles:
                    latest_pub = articles[0].get("published_at", "")
                    trace = DataTrace(
                        source=f"Yahoo Finance News (yfinance) - {ticker}",
                        fetched_at=fetched_at,
                        data_window=f"Latest up to {self.max_articles} articles",
                        records_count=len(articles),
                        latest_timestamp=latest_pub,
                    ).model_dump()
                    return articles, ticker, trace
            except Exception as exc:
                logger.debug("News fetch failed for %s: %s", ticker, exc)

        trace = DataTrace(
            source=f"Yahoo Finance News (yfinance) - {symbol}",
            fetched_at=fetched_at,
            data_window="Latest up to 10 articles",
            records_count=0,
        ).model_dump()
        return [], symbol, trace

    def _analyze_with_llm(self, symbol: str, company_name: str, articles: List[Dict]) -> tuple[Dict, Dict]:
        analyzed_at = now_iso()
        if not articles:
            return (
                {
                    "sentiment": "neutral",
                    "confidence": "Low",
                    "summary": f"No recent news articles found for {company_name} ({symbol}).",
                    "key_drivers": [],
                    "risk_flags": ["No recent news coverage available"],
                },
                {"source": "no_articles", "fetched_at": analyzed_at},
            )

        if not self.llm:
            return (
                {
                    "sentiment": "neutral",
                    "confidence": "Low",
                    "summary": "GEMINI_API_KEY is not configured; cannot run LLM contextual news analysis.",
                    "key_drivers": [a["title"] for a in articles[:3]],
                    "risk_flags": ["LLM news analysis skipped: missing GEMINI_API_KEY"],
                },
                {"source": "missing_api_key", "fetched_at": analyzed_at},
            )

        formatted_articles = "\n".join(
            f"[{idx + 1}] {a['title']} ({a['publisher'] or 'Unknown'}, {a['published_at'] or 'N/A'}): "
            f"{(a['summary'] or '')[:220]}"
            for idx, a in enumerate(articles)
        )

        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "You are a financial news analyst. Analyze the actual context, tone, earnings/regulatory/macro "
                "catalysts, and downside risks of the provided news articles for the target stock. "
                "Do NOT rely on naive word counts; evaluate business impact and nuance.",
            ),
            (
                "human",
                "Stock: {company_name} ({symbol})\n\n"
                "Recent News Articles:\n{articles}\n\n"
                "Provide structured contextual sentiment analysis.",
            ),
        ])

        try:
            chain = prompt | self.llm.with_structured_output(NewsSentimentOutput)
            result: NewsSentimentOutput = chain.invoke({
                "company_name": company_name,
                "symbol": symbol,
                "articles": formatted_articles,
            })
            return (
                result.model_dump(),
                {"source": f"Gemini via LangChain ({self.model_name})", "fetched_at": analyzed_at},
            )
        except Exception as exc:
            logger.error("LLM news analysis error for %s: %s", symbol, exc)
            return (
                {
                    "sentiment": "neutral",
                    "confidence": "Low",
                    "summary": f"LLM news analysis failed ({exc}); review extracted headlines manually.",
                    "key_drivers": [a["title"] for a in articles[:3]],
                    "risk_flags": [f"LLM error: {exc}"],
                },
                {"source": f"error_fallback ({self.model_name})", "fetched_at": analyzed_at},
            )
