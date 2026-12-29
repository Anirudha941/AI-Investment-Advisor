from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import yfinance as yf

from data.mappings import candidate_yahoo_tickers
from utils.config import now_iso
from utils.logger import RunLogCollector, get_logger
from utils.schemas import DataTrace

logger = get_logger("TechnicalAgent")


def _extract_ohlcv(data: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Flatten MultiIndex columns returned by newer yfinance versions."""
    if data.empty:
        return data
    if isinstance(data.columns, pd.MultiIndex):
        if ticker in data.columns.get_level_values(-1):
            data = data.xs(ticker, axis=1, level=-1)
        elif ticker in data.columns.get_level_values(0):
            data = data.xs(ticker, axis=1, level=0)
        else:
            data.columns = data.columns.get_level_values(0)
    return data.dropna(subset=["Close"])


class TechnicalAgent:
    """Calculates all technical indicators strictly in Python (no LLM math)."""

    def __init__(self, period_months: int = 6):
        self.period = period_months

    def run(self, context: Dict, run_logs: Optional[RunLogCollector] = None) -> None:
        market_data = context.get("market_data", {})
        symbol = market_data.get("symbol", "")

        if not symbol:
            context["technical_analysis"] = {
                "signal": "neutral",
                "indicators": {},
                "signal_breakdown": {},
                "summary": "No symbol provided for technical analysis",
                "trace": DataTrace(
                    source="Yahoo Finance (yfinance)",
                    fetched_at=now_iso(),
                ).model_dump(),
            }
            return

        indicators, resolved_ticker, trace, latest_ohlcv = self.get_technical_indicators(symbol)
        signal, breakdown = self._generate_signal(indicators)
        summary = self._generate_summary(indicators, signal)

        context["technical_analysis"] = {
            "symbol": symbol,
            "resolved_ticker": resolved_ticker,
            "signal": signal,
            "signal_breakdown": breakdown,
            "indicators": indicators,
            "latest_ohlcv": latest_ohlcv,
            "summary": summary,
            "trace": trace,
        }

        logger.info(
            "TechnicalAgent | %s (%s) | signal=%s | RSI=%.2f | Close=%.2f | rows=%d",
            symbol,
            resolved_ticker,
            signal,
            indicators.get("RSI_14", 0.0),
            indicators.get("Close", 0.0),
            trace.get("records_count", 0),
        )
        if run_logs:
            run_logs.add(
                "StockAnalysis",
                f"Computed Python technical indicators for {symbol} via {resolved_ticker}",
                symbol=symbol,
                data={
                    "resolved_ticker": resolved_ticker,
                    "signal": signal,
                    "signal_breakdown": breakdown,
                    "latest_ohlcv": latest_ohlcv,
                    "indicators": indicators,
                    "trace": trace,
                },
            )

    def _fetch_history(self, symbol: str) -> Tuple[pd.DataFrame, str]:
        for ticker in candidate_yahoo_tickers(symbol):
            try:
                raw = yf.download(
                    ticker,
                    period=f"{self.period}mo",
                    interval="1d",
                    progress=False,
                    auto_adjust=True,
                )
                df = _extract_ohlcv(raw, ticker)
                if not df.empty:
                    return df, ticker
            except Exception as exc:
                logger.debug("Fetch failed for %s: %s", ticker, exc)
        return pd.DataFrame(), symbol

    def get_technical_indicators(self, symbol: str) -> Tuple[dict, str, dict, dict]:
        fetched_at = now_iso()
        data, resolved_ticker = self._fetch_history(symbol)
        if data.empty:
            trace = DataTrace(
                source=f"Yahoo Finance (yfinance) - {resolved_ticker}",
                fetched_at=fetched_at,
                data_window=f"{self.period}mo daily",
                records_count=0,
            ).model_dump()
            return {}, resolved_ticker, trace, {}

        close = data["Close"].astype(float)
        high = data["High"].astype(float)
        low = data["Low"].astype(float)
        volume = data["Volume"].astype(float)

        sma_20 = close.rolling(window=20).mean().iloc[-1] if len(close) >= 20 else close.mean()
        sma_50 = close.rolling(window=50).mean().iloc[-1] if len(close) >= 50 else close.mean()
        ema_12 = close.ewm(span=12, adjust=False).mean().iloc[-1]
        ema_26 = close.ewm(span=26, adjust=False).mean().iloc[-1]
        rsi_series = self.calculate_rsi(close)
        rsi = rsi_series.iloc[-1] if len(close) >= 14 else 50.0
        bb_upper, bb_lower = self.calculate_bollinger_bands(close)
        macd_line, macd_signal = self.calculate_macd(close)
        atr_14 = self.calculate_atr(high, low, close)
        vol_sma_20 = volume.rolling(window=20).mean().iloc[-1] if len(volume) >= 20 else volume.mean()

        pct_1d = ((close.iloc[-1] - close.iloc[-2]) / close.iloc[-2] * 100) if len(close) > 1 and close.iloc[-2] != 0 else 0.0
        pct_5d = ((close.iloc[-1] - close.iloc[-6]) / close.iloc[-6] * 100) if len(close) > 5 and close.iloc[-6] != 0 else 0.0
        pct_1m = ((close.iloc[-1] - close.iloc[-22]) / close.iloc[-22] * 100) if len(close) > 22 and close.iloc[-22] != 0 else 0.0

        daily_returns = close.pct_change().dropna()
        ann_vol = float(daily_returns.std() * np.sqrt(252) * 100) if len(daily_returns) > 1 else 0.0

        indicators = {
            "Close": round(float(close.iloc[-1]), 2),
            "SMA_20": round(float(sma_20), 2) if pd.notna(sma_20) else 0.0,
            "SMA_50": round(float(sma_50), 2) if pd.notna(sma_50) else 0.0,
            "EMA_12": round(float(ema_12), 2) if pd.notna(ema_12) else 0.0,
            "EMA_26": round(float(ema_26), 2) if pd.notna(ema_26) else 0.0,
            "RSI_14": round(float(rsi), 2) if pd.notna(rsi) else 50.0,
            "BB_Upper": round(float(bb_upper), 2) if pd.notna(bb_upper) else 0.0,
            "BB_Lower": round(float(bb_lower), 2) if pd.notna(bb_lower) else 0.0,
            "MACD": round(float(macd_line), 4) if pd.notna(macd_line) else 0.0,
            "MACD_Signal": round(float(macd_signal), 4) if pd.notna(macd_signal) else 0.0,
            "MACD_Histogram": round(float(macd_line - macd_signal), 4),
            "ATR_14": round(float(atr_14), 2) if pd.notna(atr_14) else 0.0,
            "Volume": int(volume.iloc[-1]) if pd.notna(volume.iloc[-1]) else 0,
            "Volume_SMA_20": int(vol_sma_20) if pd.notna(vol_sma_20) else 0,
            "Price_Change_1D": round(float(pct_1d), 2),
            "Price_Change_5D": round(float(pct_5d), 2),
            "Price_Change_1M": round(float(pct_1m), 2),
            "Annualized_Volatility_Pct": round(ann_vol, 2),
        }

        latest_idx = data.index[-1]
        first_idx = data.index[0]
        latest_date = str(latest_idx.date()) if hasattr(latest_idx, "date") else str(latest_idx)
        first_date = str(first_idx.date()) if hasattr(first_idx, "date") else str(first_idx)

        latest_ohlcv = {
            "date": latest_date,
            "open": round(float(data["Open"].iloc[-1]), 2) if "Open" in data else 0.0,
            "high": round(float(high.iloc[-1]), 2),
            "low": round(float(low.iloc[-1]), 2),
            "close": round(float(close.iloc[-1]), 2),
            "volume": int(volume.iloc[-1]) if pd.notna(volume.iloc[-1]) else 0,
        }

        trace = DataTrace(
            source=f"Yahoo Finance (yfinance) - {resolved_ticker}",
            fetched_at=fetched_at,
            data_window=f"{first_date} to {latest_date} ({self.period}mo daily)",
            records_count=len(data),
            latest_timestamp=latest_date,
        ).model_dump()

        return indicators, resolved_ticker, trace, latest_ohlcv

    def calculate_rsi(self, series: pd.Series, period: int = 14) -> pd.Series:
        delta = series.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.rolling(window=period).mean()
        avg_loss = loss.rolling(window=period).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        return rsi.fillna(100.0)

    def calculate_bollinger_bands(self, series: pd.Series, period: int = 20, std_dev: int = 2):
        if len(series) < period:
            sma = series.mean()
            std = series.std()
        else:
            sma = series.rolling(window=period).mean().iloc[-1]
            std = series.rolling(window=period).std().iloc[-1]
        std = 0.0 if pd.isna(std) else std
        return sma + (std_dev * std), sma - (std_dev * std)

    def calculate_macd(self, series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
        if len(series) < slow:
            return 0.0, 0.0
        ema_fast = series.ewm(span=fast, adjust=False).mean()
        ema_slow = series.ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        macd_signal = macd_line.ewm(span=signal, adjust=False).mean()
        return macd_line.iloc[-1], macd_signal.iloc[-1]

    def calculate_atr(self, high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> float:
        if len(close) < 2:
            return 0.0
        prev_close = close.shift(1)
        tr = pd.concat(
            [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
            axis=1,
        ).max(axis=1)
        atr = tr.rolling(window=min(period, len(tr))).mean().iloc[-1]
        return float(atr) if pd.notna(atr) else 0.0

    def _generate_signal(self, indicators: dict) -> Tuple[str, Dict[str, str]]:
        """Multi-indicator technical voting (never relies on RSI alone)."""
        if not indicators:
            return "neutral", {}

        breakdown: Dict[str, str] = {}
        votes: List[str] = []

        # 1. Trend (SMA 20 & SMA 50)
        close = indicators.get("Close", 0.0)
        sma_20 = indicators.get("SMA_20", 0.0)
        sma_50 = indicators.get("SMA_50", 0.0)
        if close > sma_20 > sma_50 > 0:
            breakdown["trend_sma"] = "bullish"
            votes.append("buy")
        elif 0 < close < sma_20 < sma_50:
            breakdown["trend_sma"] = "bearish"
            votes.append("sell")
        else:
            breakdown["trend_sma"] = "neutral"
            votes.append("neutral")

        # 2. MACD momentum
        macd = indicators.get("MACD", 0.0)
        macd_sig = indicators.get("MACD_Signal", 0.0)
        if macd > macd_sig and macd > 0:
            breakdown["momentum_macd"] = "bullish"
            votes.append("buy")
        elif macd < macd_sig and macd < 0:
            breakdown["momentum_macd"] = "bearish"
            votes.append("sell")
        else:
            breakdown["momentum_macd"] = "neutral"
            votes.append("neutral")

        # 3. RSI (only one vote out of four)
        rsi = indicators.get("RSI_14", 50.0)
        if rsi < 30:
            breakdown["rsi_14"] = "oversold (bullish)"
            votes.append("buy")
        elif rsi > 70:
            breakdown["rsi_14"] = "overbought (bearish)"
            votes.append("sell")
        else:
            breakdown["rsi_14"] = "neutral"
            votes.append("neutral")

        # 4. Bollinger Band position + Volume confirmation
        bb_upper = indicators.get("BB_Upper", 0.0)
        bb_lower = indicators.get("BB_Lower", 0.0)
        vol = indicators.get("Volume", 0)
        vol_avg = indicators.get("Volume_SMA_20", 0)
        high_vol = vol_avg > 0 and vol > vol_avg * 1.1
        if bb_lower > 0 and close <= bb_lower * 1.01:
            breakdown["bollinger_band"] = "near lower band"
            votes.append("buy" if high_vol else "neutral")
        elif bb_upper > 0 and close >= bb_upper * 0.99:
            breakdown["bollinger_band"] = "near upper band"
            votes.append("sell" if high_vol else "neutral")
        else:
            breakdown["bollinger_band"] = "mid-band"
            votes.append("neutral")

        buy_votes = votes.count("buy")
        sell_votes = votes.count("sell")
        if buy_votes > sell_votes:
            return "buy", breakdown
        if sell_votes > buy_votes:
            return "sell", breakdown
        return "neutral", breakdown

    def _generate_summary(self, indicators: dict, signal: str) -> str:
        if not indicators:
            return "No historical market data available."
        return (
            f"Signal: {signal.upper()} | Close: {indicators['Close']} | "
            f"SMA20/50: {indicators['SMA_20']}/{indicators['SMA_50']} | "
            f"MACD: {indicators['MACD']} (Sig: {indicators['MACD_Signal']}) | "
            f"RSI14: {indicators['RSI_14']} | 5D: {indicators['Price_Change_5D']}%"
        )
