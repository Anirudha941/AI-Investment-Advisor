import json
from typing import Dict, Optional
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from utils.config import get_gemini_api_key, get_gemini_model, now_iso
from utils.logger import RunLogCollector, get_logger
from utils.schemas import DataTrace, LLMDecisionOutput

logger = get_logger("DecisionAgent")


class DecisionAgent:
    """Synthesizes technicals, news context, and historical risk via LangChain + Gemini."""

    def __init__(self, api_key: Optional[str] = None, model_name: Optional[str] = None):
        self.api_key = get_gemini_api_key(api_key)
        self.model_name = get_gemini_model(model_name)
        self.llm = None
        if self.api_key:
            self.llm = ChatGoogleGenerativeAI(
                model=self.model_name,
                google_api_key=self.api_key,
                timeout=30,
                max_retries=1,
            )

    def run(self, context: Dict, run_logs: Optional[RunLogCollector] = None) -> Dict:
        market_data = context.get("market_data", {})
        user_profile = context.get("user_profile", {})
        tech = context.get("technical_analysis", {})
        news = context.get("news_analysis", {})
        risk = context.get("risk_assessment", {})

        symbol = market_data.get("symbol", "Unknown")
        company = market_data.get("company_name", symbol)
        action = str(user_profile.get("action", "buy")).lower()

        if self.llm:
            decision, llm_trace = self._decide_with_llm(
                action=action,
                symbol=symbol,
                company=company,
                user_profile=user_profile,
                tech=tech,
                news=news,
                risk=risk,
            )
        else:
            decision, llm_trace = self._deterministic_fallback(
                action=action,
                tech=tech,
                news=news,
                risk=risk,
            )

        result = {
            "symbol": symbol,
            "action_intent": action,
            "news_sentiment": news.get("sentiment", "neutral"),
            "technical_signal": tech.get("signal", "neutral"),
            "risk_level": risk.get("risk_level", "moderate"),
            "recommendation": decision["recommendation"],
            "confidence": decision["confidence"],
            "reasoning": decision["reasoning"],
            "key_factors": decision.get("key_factors", []),
            "action_plan": decision.get("action_plan", ""),
            "trace": llm_trace,
        }
        context["final_decision"] = result

        logger.info(
            "DecisionAgent | %s (%s) | recommendation=%s (%s)",
            symbol,
            action.upper(),
            result["recommendation"],
            result["confidence"],
        )
        if run_logs:
            run_logs.add(
                "LLMDecision",
                f"Generated {result['recommendation']} ({result['confidence']}) for {symbol} [{action.upper()}]",
                symbol=symbol,
                data=result,
            )
        return result

    def _decide_with_llm(
        self,
        action: str,
        symbol: str,
        company: str,
        user_profile: Dict,
        tech: Dict,
        news: Dict,
        risk: Dict,
    ) -> tuple[Dict, Dict]:
        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "You are a senior quantitative & fundamental investment advisor. "
                "You receive Python-computed technical indicators, LLM-analyzed news context, and "
                "historical portfolio risk/correlation metrics. "
                "Rules:\n"
                "1. Never recalculate or invent technical indicators; cite only the provided numbers.\n"
                "2. Never base a decision on RSI alone; weigh trend (SMA20/50), momentum (MACD/RSI), "
                "volume, news catalysts/risks, and portfolio correlation/volatility together.\n"
                "3. Tailor the recommendation to the user's explicit intent: "
                "if action='buy', evaluate Strong Buy / Buy / Hold / Avoid; "
                "if action='sell', evaluate Strong Sell / Sell / Hold (keep).",
            ),
            (
                "human",
                "User Intent: {action}\n"
                "Stock: {company} ({symbol})\n"
                "User Profile: {user_profile}\n\n"
                "Python Technical Analysis:\n{technical}\n\n"
                "Contextual News Analysis:\n{news}\n\n"
                "Historical Portfolio Risk & Correlation:\n{risk}\n\n"
                "Provide your structured investment decision.",
            ),
        ])

        news_compact = {
            "sentiment": news.get("sentiment"),
            "confidence": news.get("confidence"),
            "news_count": news.get("news_count"),
            "summary": news.get("summary"),
            "key_drivers": news.get("key_drivers", []),
            "risk_flags": news.get("risk_flags", []),
        }
        risk_compact = {
            "risk_level": risk.get("risk_level"),
            "risk_tolerance": risk.get("risk_tolerance"),
            "portfolio_volatility_pct": risk.get("portfolio_volatility_pct"),
            "concentration_hhi": risk.get("concentration_hhi"),
            "avg_pairwise_correlation": risk.get("avg_pairwise_correlation"),
            "candidate_correlation": risk.get("candidate_correlation"),
            "var_95_daily_pct": risk.get("var_95_daily_pct"),
            "max_drawdown_pct": risk.get("max_drawdown_pct"),
        }
        tech_compact = {
            "signal": tech.get("signal"),
            "signal_breakdown": tech.get("signal_breakdown", {}),
            "indicators": tech.get("indicators", {}),
        }

        try:
            chain = prompt | self.llm.with_structured_output(LLMDecisionOutput)
            output: LLMDecisionOutput = chain.invoke({
                "action": action.upper(),
                "company": company,
                "symbol": symbol,
                "user_profile": json.dumps({
                    "available_amount": user_profile.get("available_amount"),
                    "current_value": user_profile.get("current_value"),
                    "risk_tolerance": user_profile.get("risk_tolerance"),
                    "timeline": user_profile.get("timeline"),
                    "goals": user_profile.get("goals"),
                }),
                "technical": json.dumps(tech_compact),
                "news": json.dumps(news_compact),
                "risk": json.dumps(risk_compact),
            })
            trace = DataTrace(
                source=f"Gemini via LangChain ({self.model_name})",
                fetched_at=now_iso(),
                data_window="Multi-factor synthesis (Technical + News + Historical Risk)",
                records_count=1,
            ).model_dump()
            return output.model_dump(), trace
        except Exception as exc:
            logger.error("LLM decision error for %s: %s", symbol, exc)
            fallback, _ = self._deterministic_fallback(action, tech, news, risk)
            fallback["reasoning"] = f"[Fallback due to LLM error: {exc}] " + fallback["reasoning"]
            trace = DataTrace(
                source=f"Fallback (LLM error: {self.model_name})",
                fetched_at=now_iso(),
            ).model_dump()
            return fallback, trace

    def _deterministic_fallback(self, action: str, tech: Dict, news: Dict, risk: Dict) -> tuple[Dict, Dict]:
        """Multi-factor fallback when GEMINI_API_KEY is missing."""
        tech_sig = tech.get("signal", "neutral")
        news_sent = news.get("sentiment", "neutral")
        risk_lvl = risk.get("risk_level", "moderate")

        score = 0.0
        if tech_sig == "buy":
            score += 1.5
        elif tech_sig == "sell":
            score -= 1.5

        if news_sent == "positive":
            score += 1.25
        elif news_sent == "negative":
            score -= 1.25

        if risk_lvl == "low":
            score += 0.5
        elif risk_lvl == "high":
            score -= 0.75

        if action == "sell":
            if score <= -1.5:
                rec = "Strong Sell"
            elif score <= -0.5 or risk_lvl == "high":
                rec = "Sell"
            else:
                rec = "Hold"
        else:
            if risk_lvl == "high" and score < 1.5:
                rec = "Avoid"
            elif score >= 2.0:
                rec = "Strong Buy"
            elif score >= 0.75:
                rec = "Buy"
            elif score <= -1.5:
                rec = "Sell"
            else:
                rec = "Hold"

        trace = DataTrace(
            source="Deterministic Multi-Factor Fallback (no GEMINI_API_KEY)",
            fetched_at=now_iso(),
        ).model_dump()
        return (
            {
                "recommendation": rec,
                "confidence": "Low",
                "reasoning": f"Multi-factor fallback: technical={tech_sig}, news={news_sent}, risk={risk_lvl}.",
                "key_factors": [f"Technical: {tech_sig}", f"News: {news_sent}", f"Risk: {risk_lvl}"],
                "action_plan": "Configure GEMINI_API_KEY in .env for full LLM contextual synthesis.",
            },
            trace,
        )
