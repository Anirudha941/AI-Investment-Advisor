from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import yfinance as yf

from data.mappings import candidate_yahoo_tickers, resolve_symbol
from utils.config import now_iso
from utils.logger import RunLogCollector, get_logger
from utils.schemas import DataTrace

logger = get_logger("RiskAgent")


class RiskAgent:
    """Computes portfolio risk using actual historical returns and correlations."""

    def __init__(self, period_months: int = 6):
        self.period = period_months
        self._price_cache: Dict[str, pd.Series] = {}

    def run(self, context: Dict, run_logs: Optional[RunLogCollector] = None) -> None:
        user_profile = context.get("user_profile", {})
        investments = user_profile.get("history", [])
        current_value = float(user_profile.get("current_value", 0) or 0)
        risk_tolerance = str(user_profile.get("risk_tolerance", "moderate")).lower()
        candidate_symbol = context.get("market_data", {}).get("symbol", "")

        assessment = self.assess_portfolio_and_candidate(
            investments=investments,
            current_value=current_value,
            risk_tolerance=risk_tolerance,
            candidate_symbol=candidate_symbol,
        )
        context["risk_assessment"] = assessment

        logger.info(
            "RiskAgent | candidate=%s | level=%s | port_vol=%.2f%% | cand_corr=%s",
            candidate_symbol or "-",
            assessment["risk_level"],
            assessment["portfolio_volatility_pct"],
            assessment.get("candidate_correlation"),
        )
        if run_logs:
            run_logs.add(
                "RiskAnalysis",
                f"Historical risk & correlation computed (level={assessment['risk_level']}, vol={assessment['portfolio_volatility_pct']}%)",
                symbol=candidate_symbol or "-",
                data=assessment,
            )

    def _fetch_close_series(self, symbol: str) -> Optional[pd.Series]:
        norm = resolve_symbol(symbol)
        if not norm:
            return None
        if norm in self._price_cache:
            return self._price_cache[norm]

        for ticker in candidate_yahoo_tickers(norm):
            try:
                raw = yf.download(
                    ticker,
                    period=f"{self.period}mo",
                    interval="1d",
                    progress=False,
                    auto_adjust=True,
                )
                if raw.empty:
                    continue
                if isinstance(raw.columns, pd.MultiIndex):
                    if ticker in raw.columns.get_level_values(-1):
                        raw = raw.xs(ticker, axis=1, level=-1)
                    else:
                        raw.columns = raw.columns.get_level_values(0)
                if "Close" in raw and not raw["Close"].dropna().empty:
                    series = raw["Close"].dropna().astype(float)
                    series.name = norm
                    self._price_cache[norm] = series
                    return series
            except Exception as exc:
                logger.debug("Price history fetch failed for %s: %s", ticker, exc)
        return None

    def assess_portfolio_and_candidate(
        self,
        investments: List[Dict],
        current_value: float,
        risk_tolerance: str = "moderate",
        candidate_symbol: str = "",
    ) -> Dict:
        fetched_at = now_iso()
        normalized_holdings: List[Dict] = []
        for inv in investments:
            raw_sym = inv.get("symbol") or inv.get("company") or inv.get("name") or ""
            sym = resolve_symbol(raw_sym)
            amt = float(inv.get("amount", inv.get("invested", 0)) or 0)
            if sym and amt > 0:
                normalized_holdings.append({"symbol": sym, "amount": amt})

        total_invested = sum(h["amount"] for h in normalized_holdings)
        hhi = self._calculate_hhi(normalized_holdings, total_invested)
        loss_pct = (
            max(0.0, (total_invested - current_value) / total_invested)
            if total_invested > 0 and current_value > 0
            else 0.0
        )

        # Fetch historical close series for portfolio holdings + candidate
        series_map: Dict[str, pd.Series] = {}
        for h in normalized_holdings:
            s = self._fetch_close_series(h["symbol"])
            if s is not None:
                series_map[h["symbol"]] = s

        cand_norm = resolve_symbol(candidate_symbol) if candidate_symbol else ""
        if cand_norm and cand_norm not in series_map:
            s = self._fetch_close_series(cand_norm)
            if s is not None:
                series_map[cand_norm] = s

        portfolio_vol_pct = 0.0
        avg_corr = 0.0
        cand_corr: Optional[float] = None
        var_95_pct = 0.0
        max_drawdown_pct = 0.0
        corr_matrix_dict: Dict[str, Dict[str, float]] = {}
        data_window = "No historical return data"
        records_count = 0

        holding_syms_with_data = [h["symbol"] for h in normalized_holdings if h["symbol"] in series_map]
        if holding_syms_with_data:
            prices_df = pd.DataFrame({s: series_map[s] for s in set(holding_syms_with_data)}).dropna()
            if len(prices_df) > 5:
                returns_df = prices_df.pct_change().dropna()
                records_count = len(returns_df)
                first_d = str(returns_df.index[0].date()) if hasattr(returns_df.index[0], "date") else str(returns_df.index[0])
                last_d = str(returns_df.index[-1].date()) if hasattr(returns_df.index[-1], "date") else str(returns_df.index[-1])
                data_window = f"{first_d} to {last_d} ({records_count} trading days)"

                # Portfolio weights aligned with prices_df columns
                amt_by_sym: Dict[str, float] = {}
                for h in normalized_holdings:
                    if h["symbol"] in prices_df.columns:
                        amt_by_sym[h["symbol"]] = amt_by_sym.get(h["symbol"], 0.0) + h["amount"]
                denom = sum(amt_by_sym.values()) or 1.0
                weights = np.array([amt_by_sym[col] / denom for col in returns_df.columns])

                cov_matrix = returns_df.cov().values * 252.0
                port_var = float(weights.T @ cov_matrix @ weights)
                portfolio_vol_pct = round(float(np.sqrt(max(port_var, 0.0)) * 100.0), 2)

                port_daily_returns = returns_df.values @ weights
                var_95_pct = round(float(np.percentile(port_daily_returns, 5) * 100.0), 2)

                cum_curve = np.cumprod(1.0 + port_daily_returns)
                running_max = np.maximum.accumulate(cum_curve)
                drawdowns = (cum_curve - running_max) / running_max
                max_drawdown_pct = round(float(np.min(drawdowns) * 100.0), 2)

                corr_df = returns_df.corr().fillna(0.0)
                corr_matrix_dict = {
                    r: {c: round(float(corr_df.loc[r, c]), 3) for c in corr_df.columns}
                    for r in corr_df.index
                }
                if len(corr_df.columns) > 1:
                    vals = corr_df.values
                    off_diag = vals[~np.eye(vals.shape[0], dtype=bool)]
                    avg_corr = round(float(np.mean(off_diag)), 3)
                else:
                    avg_corr = 1.0

                # Correlation between candidate stock and current portfolio
                if cand_norm and cand_norm in series_map:
                    port_series = pd.Series(port_daily_returns, index=returns_df.index, name="PORTFOLIO")
                    cand_ret = series_map[cand_norm].pct_change().dropna()
                    aligned = pd.concat([port_series, cand_ret], axis=1).dropna()
                    if len(aligned) > 5:
                        c_val = aligned.iloc[:, 0].corr(aligned.iloc[:, 1])
                        if pd.notna(c_val):
                            cand_corr = round(float(c_val), 3)

        # Calibrate risk score (0 to 1+) using actual historical volatility, correlation, HHI, and drawdown
        vol_component = min(portfolio_vol_pct / 40.0, 1.0)  # 40%+ annualized vol -> 1.0
        corr_component = max(0.0, avg_corr) if normalized_holdings else 0.0
        risk_score = (
            vol_component * 0.40
            + hhi * 0.25
            + corr_component * 0.20
            + min(loss_pct, 1.0) * 0.15
        )

        # Conservative investors have stricter thresholds; aggressive investors tolerate more risk
        thresholds = {
            "conservative": (0.25, 0.50),
            "moderate": (0.35, 0.65),
            "aggressive": (0.48, 0.78),
        }.get(risk_tolerance, (0.35, 0.65))

        if not normalized_holdings:
            risk_level = "low"
        elif risk_score <= thresholds[0]:
            risk_level = "low"
        elif risk_score <= thresholds[1]:
            risk_level = "moderate"
        else:
            risk_level = "high"

        trace = DataTrace(
            source="Yahoo Finance Historical Returns (yfinance) + Portfolio Covariance/Correlation",
            fetched_at=fetched_at,
            data_window=data_window,
            records_count=records_count,
        ).model_dump()

        return {
            "risk_level": risk_level,
            "risk_tolerance": risk_tolerance,
            "risk_score": round(float(risk_score), 3),
            "portfolio_volatility_pct": portfolio_vol_pct,
            "concentration_hhi": round(float(hhi), 3),
            "avg_pairwise_correlation": avg_corr,
            "candidate_correlation": cand_corr,
            "var_95_daily_pct": var_95_pct,
            "max_drawdown_pct": max_drawdown_pct,
            "unrealized_loss_pct": round(loss_pct * 100.0, 2),
            "correlation_matrix": corr_matrix_dict,
            "trace": trace,
        }

    def _calculate_hhi(self, holdings: List[Dict], total_invested: float) -> float:
        if not holdings or total_invested <= 0:
            return 0.0
        weights = [h["amount"] / total_invested for h in holdings]
        return float(sum(w ** 2 for w in weights))
