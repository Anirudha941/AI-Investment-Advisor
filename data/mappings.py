stock_symbols = {
    "SBIN": "State Bank of India",
    "HDFCBANK": "HDFC Bank",
    "ICICIBANK": "ICICI Bank",
    "AXISBANK": "Axis Bank",
    "KOTAKBANK": "Kotak Mahindra Bank",
    "SUNPHARMA": "Sun Pharmaceutical Industries",
    "DRREDDY": "Dr. Reddy's Laboratories",
    "CIPLA": "Cipla",
    "INFY": "Infosys",
    "TCS": "Tata Consultancy Services",
    "HCLTECH": "HCL Technologies",
    "WIPRO": "Wipro",
    "RELIANCE": "Reliance Industries",
    "ONGC": "Oil and Natural Gas Corporation",
    "NTPC": "NTPC Limited",
    "ITC": "ITC Limited",
    "HINDUNILVR": "Hindustan Unilever",
    "TATAMOTORS": "Tata Motors",
    "MARUTI": "Maruti Suzuki India",
    "LT": "Larsen & Toubro",
    "BHARTIARTL": "Bharti Airtel",
}

stock_sectors = {
    "SBIN": "Banking",
    "HDFCBANK": "Banking",
    "ICICIBANK": "Banking",
    "AXISBANK": "Banking",
    "KOTAKBANK": "Banking",
    "SUNPHARMA": "Pharmaceuticals",
    "DRREDDY": "Pharmaceuticals",
    "CIPLA": "Pharmaceuticals",
    "INFY": "Information Technology",
    "TCS": "Information Technology",
    "HCLTECH": "Information Technology",
    "WIPRO": "Information Technology",
    "RELIANCE": "Energy",
    "ONGC": "Energy",
    "NTPC": "Utilities",
    "ITC": "Consumer Goods",
    "HINDUNILVR": "Consumer Goods",
    "TATAMOTORS": "Automotive",
    "MARUTI": "Automotive",
    "LT": "Construction",
    "BHARTIARTL": "Telecommunications",
}

# Common company-name / alias -> ticker mapping for CSV & manual entry
COMPANY_ALIASES = {
    "APPLE": "AAPL",
    "APPLE INC": "AAPL",
    "MICROSOFT": "MSFT",
    "GOOGLE": "GOOGL",
    "ALPHABET": "GOOGL",
    "TESLA": "TSLA",
    "AMAZON": "AMZN",
    "NVIDIA": "NVDA",
    "META": "META",
    "STATE BANK OF INDIA": "SBIN",
    "SBI": "SBIN",
    "HDFC BANK": "HDFCBANK",
    "HDFC": "HDFCBANK",
    "ICICI BANK": "ICICIBANK",
    "ICICI": "ICICIBANK",
    "AXIS BANK": "AXISBANK",
    "KOTAK BANK": "KOTAKBANK",
    "SUN PHARMA": "SUNPHARMA",
    "DR REDDY": "DRREDDY",
    "INFOSYS": "INFY",
    "TATA CONSULTANCY SERVICES": "TCS",
    "HCL": "HCLTECH",
    "RELIANCE": "RELIANCE",
    "TATA MOTORS": "TATAMOTORS",
    "MARUTI SUZUKI": "MARUTI",
    "AIRTEL": "BHARTIARTL",
}


def resolve_symbol(name_or_symbol: str) -> str:
    """Normalize a user-provided company name or ticker into a clean symbol."""
    raw = str(name_or_symbol).strip().upper()
    if not raw:
        return ""
    if raw in stock_symbols:
        return raw
    if raw in COMPANY_ALIASES:
        return COMPANY_ALIASES[raw]
    for sym, comp in stock_symbols.items():
        if raw == comp.upper():
            return sym
    # Strip spaces if user typed a clean ticker like 'AAPL' or 'INFY.NS'
    return raw.replace(" ", "")


def candidate_yahoo_tickers(symbol: str) -> list[str]:
    """Return ordered Yahoo Finance ticker candidates for a symbol."""
    sym = symbol.strip().upper()
    if not sym:
        return []
    if "." in sym:
        return [sym]
    if sym in stock_symbols:
        return [f"{sym}.NS", sym]
    # For unknown symbols, try raw ticker first (e.g. AAPL), then .NS
    return [sym, f"{sym}.NS"]
