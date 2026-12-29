from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from typing import Dict, List, Optional
from langchain_core.runnables import RunnableLambda

from agents.decision_agent import DecisionAgent
from agents.growth_stock_agent import GrowthStockAgent
from agents.llm_parser import LLMParserAgent
from agents.news_agent import NewsAgent
from agents.risk_agent import RiskAgent
from agents.technical_agent import TechnicalAgent
from data.mappings import resolve_symbol, stock_sectors, stock_symbols
from utils.config import get_gemini_api_key, get_gemini_model, now_iso
from utils.logger import RunLogCollector, get_logger

logger = get_logger("MCPServer")


class MCPServer:
    """Orchestrates Buy/Sell -> Stock Analysis -> News Analysis -> LLM Decision via LangChain."""

    def __init__(self, llm_api_key: Optional[str] = None, model_name: Optional[str] = None):
        self.api_key = get_gemini_api_key(llm_api_key)
        self.model_name = get_gemini_model(model_name)

        self.llm_parser = LLMParserAgent(self.api_key, self.model_name)
        self.growth_agent = GrowthStockAgent()
        self.tech_agent = TechnicalAgent()
        self.risk_agent = RiskAgent()
        self.news_agent = NewsAgent(self.api_key, self.model_name)
        self.decision_agent = DecisionAgent(self.api_key, self.model_name)
        self.supported_symbols = list(stock_symbols.keys())

        logger.info("MCPServer initialized | model=%s | api_key_set=%s", self.model_name, bool(self.api_key))

    def process(self, user_input: str) -> Dict:
        """Backward-compatible natural language entry point."""
        run_logs = RunLogCollector()
        parsed = self.llm_parser.parse(user_input, run_logs=run_logs)
        request = {
            "action": parsed.get("action", "buy"),
            "investments": [
                {
                    "name": inv.get("symbol", ""),
                    "symbol": resolve_symbol(inv.get("symbol", "")),
                    "amount": float(inv.get("amount", 0) or 0),
                }
                for inv in parsed.get("investments", [])
            ],
            "available_amount": 0.0,
            "current_portfolio_value": float(parsed.get("current_portfolio_value") or 0.0),
            "risk_tolerance": "moderate",
            "investment_timeline": "Medium-term (1-3 years)",
            "investment_goals": ["Wealth Creation"],
            "sectors": [parsed["sector_interest"]] if parsed.get("sector_interest") else [],
            "target_symbols": parsed.get("target_symbols", []),
            "raw_input": user_input,
        }
        return self.process_structured(request, run_logs=run_logs)

    def process_structured(
        self,
        request: Dict,
        run_logs: Optional[RunLogCollector] = None,
    ) -> Dict:
        """Run Buy/Sell -> Stock Analysis -> News Analysis -> LLM Decision pipeline."""
        run_logs = run_logs or RunLogCollector()
        run_started = now_iso()
        t0 = time.perf_counter()

        action = str(request.get("action", "buy")).lower()
        investments = request.get("investments", [])
        current_value = float(request.get("current_portfolio_value", 0) or 0)
        available_amount = float(request.get("available_amount", 0) or 0)
        risk_tolerance = str(request.get("risk_tolerance", "moderate")).lower()
        timeline = request.get("investment_timeline", "Long-term")
        goals = request.get("investment_goals", [])
        sectors = request.get("sectors", [])
        max_stocks = max(1, min(int(request.get("max_stocks", 3) or 3), 6))
        explicit_targets = [resolve_symbol(s) for s in request.get("target_symbols", []) if resolve_symbol(s)]

        run_logs.add(
            "PipelineStart",
            f"Starting {action.upper()} workflow | holdings={len(investments)} | sectors={sectors or 'Any'}",
            data={
                "action": action,
                "available_amount": available_amount,
                "current_portfolio_value": current_value,
                "risk_tolerance": risk_tolerance,
                "explicit_targets": explicit_targets,
            },
        )

        user_profile = {
            "action": action,
            "history": investments,
            "available_amount": available_amount,
            "current_value": current_value,
            "risk_tolerance": risk_tolerance,
            "timeline": timeline,
            "goals": goals,
        }

        # Overall portfolio historical risk
        portfolio_risk = self.risk_agent.assess_portfolio_and_candidate(
            investments=investments,
            current_value=current_value,
            risk_tolerance=risk_tolerance,
        )
        run_logs.add(
            "PortfolioRisk",
            f"Portfolio historical risk={portfolio_risk['risk_level']} | vol={portfolio_risk['portfolio_volatility_pct']}%",
            data=portfolio_risk,
        )

        # Resolve target stocks (capped at max_stocks)
        target_stocks = self._resolve_target_stocks(
            action, investments, sectors, explicit_targets, run_logs, max_stocks=max_stocks
        )

        # LangChain RunnableSequence: Stock Analysis -> News Analysis -> LLM Decision
        def stage_stock_analysis(ctx: Dict) -> Dict:
            self.tech_agent.run(ctx, run_logs=run_logs)
            self.risk_agent.run(ctx, run_logs=run_logs)
            return ctx

        def stage_news_analysis(ctx: Dict) -> Dict:
            self.news_agent.run(ctx, run_logs=run_logs)
            return ctx

        def stage_llm_decision(ctx: Dict) -> Dict:
            self.decision_agent.run(ctx, run_logs=run_logs)
            return ctx

        chain = (
            RunnableLambda(stage_stock_analysis)
            | RunnableLambda(stage_news_analysis)
            | RunnableLambda(stage_llm_decision)
        )

        def analyze_one(symbol: str) -> Optional[Dict]:
            company_name = stock_symbols.get(symbol, symbol)
            sector = stock_sectors.get(symbol, "Custom / Other")
            context = {
                "user_profile": user_profile,
                "market_data": {
                    "symbol": symbol,
                    "company_name": company_name,
                    "sector": sector,
                },
            }
            try:
                completed_ctx = chain.invoke(context)
                dec = completed_ctx.get("final_decision", {})
                return {
                    "symbol": symbol,
                    "company": company_name,
                    "sector": sector,
                    "action_intent": action,
                    "recommendation": dec.get("recommendation", "Hold"),
                    "confidence": dec.get("confidence", "Low"),
                    "news_sentiment": dec.get("news_sentiment", "neutral"),
                    "technical_signal": dec.get("technical_signal", "neutral"),
                    "reasoning": dec.get("reasoning", ""),
                    "key_factors": dec.get("key_factors", []),
                    "action_plan": dec.get("action_plan", ""),
                    "technical": completed_ctx.get("technical_analysis", {}),
                    "news": completed_ctx.get("news_analysis", {}),
                    "risk": completed_ctx.get("risk_assessment", {}),
                    "decision_trace": dec.get("trace", {}),
                }
            except Exception as exc:
                logger.error("Pipeline error for %s: %s", symbol, exc)
                run_logs.add("PipelineError", f"Failed analyzing {symbol}: {exc}", symbol=symbol, level="ERROR")
                return None

        recommendations_by_sym: Dict[str, Dict] = {}
        if target_stocks:
            workers = min(len(target_stocks), 3)
            with ThreadPoolExecutor(max_workers=workers) as executor:
                future_map = {executor.submit(analyze_one, sym): sym for sym in target_stocks}
                for future in as_completed(future_map):
                    sym = future_map[future]
                    res = future.result()
                    if res is not None:
                        recommendations_by_sym[sym] = res

        recommendations = [recommendations_by_sym[s] for s in target_stocks if s in recommendations_by_sym]
        duration_sec = round(time.perf_counter() - t0, 2)
        run_logs.add("PipelineEnd", f"Completed {len(recommendations)} stocks in {duration_sec}s")

        return {
            "run_timestamp": run_started,
            "duration_sec": duration_sec,
            "action": action,
            "parsed_context": {
                "action": action,
                "investments": investments,
                "current_portfolio_value": current_value,
                "available_amount": available_amount,
                "sectors": sectors,
                "target_stocks": target_stocks,
            },
            "portfolio_risk_level": portfolio_risk.get("risk_level", "moderate"),
            "portfolio_risk": portfolio_risk,
            "recommendations_count": len(recommendations),
            "recommendations": recommendations,
            "analysis_summary": self._generate_summary(recommendations, portfolio_risk.get("risk_level", "moderate"), action),
            "execution_logs": run_logs.entries,
        }

    def _resolve_target_stocks(
        self,
        action: str,
        investments: List[Dict],
        sectors: List[str],
        explicit_targets: List[str],
        run_logs: RunLogCollector,
        max_stocks: int = 3,
    ) -> List[str]:
        if explicit_targets:
            targets = list(dict.fromkeys(explicit_targets))[:max_stocks]
            run_logs.add("TargetSelection", f"Using explicit target symbols: {targets}")
            return targets

        if action == "sell":
            holding_syms = [
                resolve_symbol(inv.get("symbol") or inv.get("name") or "")
                for inv in investments
            ]
            targets = [s for s in dict.fromkeys(holding_syms) if s][:max_stocks]
            run_logs.add("TargetSelection", f"Sell mode targeting portfolio holdings: {targets}")
            return targets

        # Buy mode
        targets: List[str] = []
        if sectors:
            sector_lower = {s.lower() for s in sectors}
            targets = [sym for sym, sect in stock_sectors.items() if sect.lower() in sector_lower]
            if not targets:
                for sect in sectors[:2]:
                    growth = self.growth_agent.find_growing_stocks(sect, max_results=max_stocks)
                    targets.extend(self._extract_symbols_from_growth_data(growth))
        else:
            growth = self.growth_agent.find_growing_stocks("Technology", max_results=max_stocks)
            targets = self._extract_symbols_from_growth_data(growth)

        if not targets:
            targets = self.supported_symbols[:max_stocks]

        targets = list(dict.fromkeys(targets))[:max_stocks]
        run_logs.add("TargetSelection", f"Buy mode selected stocks: {targets}")
        return targets

    def analyze_single_stock(self, symbol: str, action: str = "buy") -> Dict:
        """Analyze a single stock symbol with full traceability."""
        norm = resolve_symbol(symbol)
        if not norm:
            return {"error": "Empty stock symbol"}
        result = self.process_structured({
            "action": action,
            "investments": [],
            "available_amount": 50000,
            "current_portfolio_value": 0,
            "risk_tolerance": "moderate",
            "target_symbols": [norm],
        })
        if not result.get("recommendations"):
            return {"symbol": norm, "error": "Analysis produced no result"}
        rec = result["recommendations"][0]
        return {
            "symbol": norm,
            "company": rec["company"],
            "sector": rec["sector"],
            "analysis": {
                "recommendation": rec["recommendation"],
                "confidence": rec["confidence"],
                "reasoning": rec["reasoning"],
                "action_plan": rec["action_plan"],
            },
            "detailed_data": {
                "news": rec["news"],
                "technical": rec["technical"],
                "risk": rec["risk"],
            },
            "execution_logs": result["execution_logs"],
        }

    def _extract_symbols_from_growth_data(self, growth_stocks: List[Dict]) -> List[str]:
        symbols: List[str] = []
        for stock in growth_stocks:
            text = f"{stock.get('name', '')} {stock.get('reason', '')}".upper()
            for symbol, company in stock_symbols.items():
                if symbol in text or company.upper() in text:
                    symbols.append(symbol)
        return list(dict.fromkeys(symbols)) or self.supported_symbols[:3]

    def _generate_summary(self, recommendations: List[Dict], risk_level: str, action: str) -> str:
        if not recommendations:
            return f"Portfolio risk level: {risk_level}. No recommendations generated."
        buy_count = sum(1 for r in recommendations if "Buy" in r.get("recommendation", ""))
        sell_count = sum(1 for r in recommendations if "Sell" in r.get("recommendation", ""))
        avoid_count = sum(1 for r in recommendations if r.get("recommendation") == "Avoid")
        hold_count = len(recommendations) - buy_count - sell_count - avoid_count
        return (
            f"Mode: {action.upper()} | Portfolio risk: {risk_level.upper()} | "
            f"Analyzed {len(recommendations)} stocks: {buy_count} Buy, {hold_count} Hold, "
            f"{sell_count} Sell, {avoid_count} Avoid."
        )

    def get_supported_stocks(self) -> Dict[str, str]:
        return stock_symbols.copy()
