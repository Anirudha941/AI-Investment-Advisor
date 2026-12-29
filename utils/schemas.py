from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class Holding(BaseModel):
    """Normalized portfolio holding."""
    name: str = Field(..., description="Company or display name")
    symbol: str = Field(..., description="Ticker symbol")
    amount: float = Field(..., ge=0, description="Invested amount in INR")


class DataTrace(BaseModel):
    """Traceability metadata for every data fetch or LLM inference."""
    source: str
    fetched_at: str
    data_window: str = ""
    records_count: int = 0
    latest_timestamp: str = ""


class ParsedHolding(BaseModel):
    symbol: str
    amount: float = 0.0


class ParsedInputOutput(BaseModel):
    """Structured output for natural language input parsing."""
    action: Literal["buy", "sell"] = "buy"
    investments: List[ParsedHolding] = Field(default_factory=list)
    current_portfolio_value: Optional[float] = None
    sector_interest: Optional[str] = None
    target_symbols: List[str] = Field(default_factory=list)


class NewsSentimentOutput(BaseModel):
    """Structured LLM output for contextual news analysis."""
    sentiment: Literal["positive", "negative", "neutral", "mixed"]
    confidence: Literal["High", "Medium", "Low"]
    summary: str = Field(..., description="Concise 2-3 sentence synthesis of the news context")
    key_drivers: List[str] = Field(default_factory=list, description="Main catalysts or headlines driving sentiment")
    risk_flags: List[str] = Field(default_factory=list, description="Notable risks or uncertainties in the news")


class LLMDecisionOutput(BaseModel):
    """Structured LLM output for final Buy/Sell investment decision."""
    recommendation: Literal["Strong Buy", "Buy", "Hold", "Sell", "Strong Sell", "Avoid"]
    confidence: Literal["High", "Medium", "Low"]
    reasoning: str = Field(..., description="Detailed multi-factor rationale citing technicals, news, and portfolio risk")
    key_factors: List[str] = Field(default_factory=list, description="Bullet list of decisive factors")
    action_plan: str = Field(..., description="Concrete next step aligned with user buy/sell intent and risk profile")
