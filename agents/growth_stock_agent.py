from datetime import datetime
from typing import Dict, List
from duckduckgo_search import DDGS

from utils.logger import get_logger

logger = get_logger("GrowthStockAgent")


class GrowthStockAgent:
    """Discovers candidate stocks via DuckDuckGo search using the current year."""

    def find_growing_stocks(self, sector: str, max_results: int = 3) -> List[Dict]:
        year = datetime.now().year
        query = f"Top growing companies in {sector} India {year}"
        try:
            results = DDGS().text(keywords=query, max_results=max_results)
        except Exception as exc:
            logger.warning("DuckDuckGo search failed for sector '%s': %s", sector, exc)
            return []

        stocks: List[Dict] = []
        for r in results:
            stocks.append({
                "name": r.get("title", ""),
                "reason": r.get("body", ""),
            })
            if len(stocks) >= max_results:
                break
        return stocks
