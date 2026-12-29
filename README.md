# 🧠 AI Investment Advisor

A multi-agent **Buy / Sell** investment analysis application built with **Streamlit**, **LangChain**, **Google Gemini (`google-genai`)**, and **Yahoo Finance (`yfinance`)**.

The system follows a strict separation between **deterministic Python financial math** and **LLM contextual reasoning**, with full data-source and timestamp traceability for every recommendation.

---

## ✨ Key Features

- **Buy & Sell Evaluation Modes**:
  - **Buy Mode**: Evaluate stocks by multi-selected sectors, explicit tickers, or DuckDuckGo growth discovery.
  - **Sell Mode**: Evaluate existing portfolio holdings (or custom tickers) for **Sell / Strong Sell / Hold**.
- **Two Portfolio Input Options**:
  1. **CSV Upload**: Upload a 2-column CSV (`name`, `amount`) with validation, preview, sample CSV download, and **Replace / Append** import modes.
  2. **Manual Entry**: Quick-select from popular NSE stocks or enter any company/ticker name and invested amount.
- **Python-Only Technical Analysis**: Computes 18 indicators (`Close`, `SMA_20`, `SMA_50`, `EMA_12`, `EMA_26`, `RSI_14`, `MACD`, `MACD_Signal`, `MACD_Histogram`, `BB_Upper/Lower`, `ATR_14`, `Volume`, `Volume_SMA_20`, `1D/5D/1M %`, `Annualized_Volatility_Pct`) strictly in Python using `pandas` and `numpy`.
- **LLM Contextual News Analysis**: Fetches recent news via `yfinance` and uses **LangChain + Gemini** (`with_structured_output`) to evaluate catalysts, business impact, and risk flags—never naive keyword counting.
- **Historical Return & Correlation Risk**: Computes portfolio annualized volatility ($\sqrt{w^T \Sigma w \times 252}$), pairwise return correlation matrix, candidate-to-portfolio correlation, 95% daily historical VaR, max drawdown, and HHI concentration from actual historical prices.
- **Multi-Factor LLM Decisions**: Synthesizes trend, momentum, volume, news context, and portfolio risk/correlation—never relying on RSI alone.
- **Full Traceability & Execution Logs**: Every stage records its data source, window, record count, and ISO-8601 timestamp, viewable in the **Structured Analysis** and **Execution Logs & Extracted Data** tabs as well as `logs/advisor.log`.

---

## 📌 Use Case Diagram

```mermaid
flowchart LR
    User["👤 Investor / User"]
    YF[("Yahoo Finance\n(yfinance)")]
    Gemini[("Google Gemini\n(LangChain + google-genai)")]
    DDGS[("DuckDuckGo\nSearch")]

    subgraph System["AI Investment Advisor System"]
        UC1["UC1: Configure .env & Model Settings"]
        UC2["UC2: Upload Portfolio CSV (name, amount)"]
        UC3["UC3: Manually Add / Remove Holdings"]
        UC4["UC4: Select Buy or Sell Intent & Risk Profile"]
        UC5["UC5: Select Target Sectors or Tickers"]
        UC6["UC6: Compute Python Technical Indicators"]
        UC7["UC7: Compute Historical Risk & Correlations"]
        UC8["UC8: Fetch & Analyze News Context"]
        UC9["UC9: Generate Structured Buy/Sell Decision"]
        UC10["UC10: Inspect Traceability & Execution Logs"]
    end

    User --> UC1
    User --> UC2
    User --> UC3
    User --> UC4
    User --> UC5
    User --> UC10

    UC4 --> UC6
    UC5 --> UC6
    UC6 --> UC7
    UC7 --> UC8
    UC8 --> UC9
    UC9 --> UC10

    UC5 -.-> DDGS
    UC6 -.-> YF
    UC7 -.-> YF
    UC8 -.-> YF
    UC8 -.-> Gemini
    UC9 -.-> Gemini
```

### Use Case Descriptions

| Use Case | Actor(s) | Description |
|---|---|---|
| **UC1: Configure `.env` & Model** | Investor | Loads `GEMINI_API_KEY` and `GEMINI_MODEL` from `.env` (or optional sidebar override). |
| **UC2: Upload Portfolio CSV** | Investor | Uploads a 2-column CSV (`name`, `amount`), validates rows, and replaces or appends to session holdings. |
| **UC3: Manual Portfolio Entry** | Investor | Adds/removes holdings via popular NSE dropdown or custom company/ticker input. |
| **UC4: Select Buy/Sell & Profile** | Investor | Chooses `Buy Stock(s)` or `Sell Stock(s)`, available capital, current portfolio value, risk tolerance, timeline, and goals. |
| **UC5: Target Selection** | Investor, DuckDuckGo | Picks sectors (multi-select), explicit tickers, or portfolio holdings (in Sell mode). Falls back to `GrowthStockAgent` when needed. |
| **UC6: Technical Analysis** | System, Yahoo Finance | Downloads 6 months of daily OHLCV and computes 18 indicators + multi-indicator vote in Python. |
| **UC7: Historical Risk & Correlation** | System, Yahoo Finance | Downloads historical closes for all holdings + candidate stock to compute covariance volatility, correlation matrix, VaR, drawdown, and HHI. |
| **UC8: Contextual News Analysis** | System, Yahoo Finance, Gemini | Fetches up to 5 recent articles per stock and uses LangChain structured output to extract sentiment, drivers, and risk flags. |
| **UC9: LLM Decision Synthesis** | System, Gemini | Combines technicals, news context, historical risk, and Buy/Sell intent into a structured recommendation, confidence, and action plan. |
| **UC10: Traceability & Logs** | Investor | Inspects extracted OHLCV, news headlines, correlation matrix, data timestamps, and JSON payloads per stage. |

---

## 🏗️ Pipeline & Sequence Architecture

### End-to-End Processing Flow

```mermaid
flowchart TD
    UI["Streamlit UI (main.py)\nPortfolio CSV / Manual + Buy/Sell Form"] --> MCP["MCPServer.process_structured() (mcp.py)"]
    MCP --> PortRisk["RiskAgent: Overall Portfolio\nHistorical Volatility, Correlation Matrix, HHI"]
    MCP --> Resolve["Target Stock Resolution\n(Explicit / Portfolio Holdings / Sectors / DDGS)"]
    Resolve --> Pool["Parallel ThreadPoolExecutor (max_workers=3)\nLangChain RunnableSequence per stock"]

    subgraph Pipeline["Per-Stock LangChain Pipeline"]
        S1["1. Stock Analysis\nTechnicalAgent (Python) + RiskAgent (Candidate Corr)"]
        S2["2. News Analysis\nNewsAgent (yfinance + Gemini Structured Output)"]
        S3["3. LLM Decision\nDecisionAgent (Gemini Structured Output)"]
        S1 --> S2 --> S3
    end

    Pool --> Pipeline
    Pipeline --> Results["Tab 2: Structured Analysis\nTab 3: Execution Logs & Extracted Data"]
```

### Interaction Sequence

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit UI (main.py)
    participant MCP as MCPServer (mcp.py)
    participant Tech as TechnicalAgent
    participant Risk as RiskAgent
    participant News as NewsAgent
    participant Dec as DecisionAgent
    participant YF as Yahoo Finance
    participant LLM as Gemini (LangChain)

    User->>UI: Upload CSV / Add Holdings & Click Run
    UI->>MCP: process_structured(request)
    MCP->>Risk: assess_portfolio_and_candidate()
    Risk->>YF: Download 6mo daily closes (all holdings)
    YF-->>Risk: Historical prices
    Risk-->>MCP: Volatility, Correlation Matrix, VaR, Drawdown, HHI

    par Parallel per target stock (up to 3 workers)
        MCP->>Tech: run(context)
        Tech->>YF: Download 6mo daily OHLCV
        YF-->>Tech: OHLCV DataFrame
        Tech-->>MCP: 18 Python indicators + multi-indicator signal

        MCP->>Risk: run(context)
        Risk-->>MCP: Candidate-to-portfolio correlation

        MCP->>News: run(context)
        News->>YF: Fetch latest up to 5 news items
        YF-->>News: Articles (title, summary, publisher, timestamp)
        News->>LLM: ChatGoogleGenerativeAI (NewsSentimentOutput)
        LLM-->>News: Sentiment, key drivers, risk flags

        MCP->>Dec: run(context)
        Dec->>LLM: ChatGoogleGenerativeAI (LLMDecisionOutput)
        LLM-->>Dec: Recommendation, confidence, reasoning, action plan
    end

    MCP-->>UI: Structured results + DataTrace + execution_logs
    UI-->>User: Render Structured Analysis & Logs tabs
```

---

## 📁 Project Structure

```text
AI-Investment-Advisor/
├── .env.example                 # Template for GEMINI_API_KEY, GEMINI_MODEL, LOG_LEVEL
├── .gitignore                   # Ignores .env, __pycache__, logs/, venv/
├── main.py                      # Streamlit UI (CSV upload, manual add, Buy/Sell, results, logs)
├── mcp.py                       # MCPServer orchestrating parallel LangChain pipelines
├── requirements.txt             # Python dependencies
├── agents/
│   ├── __init__.py
│   ├── technical_agent.py       # Pure-Python technical indicators & multi-indicator voting
│   ├── risk_agent.py            # Historical covariance, correlation matrix, VaR, drawdown, HHI
│   ├── news_agent.py            # yfinance news extraction + LangChain/Gemini context analysis
│   ├── decision_agent.py        # LangChain/Gemini multi-factor Buy/Sell synthesis
│   ├── llm_parser.py            # Optional natural-language parser (LangChain + Gemini)
│   └── growth_stock_agent.py    # DuckDuckGo fallback sector discovery
├── data/
│   ├── __init__.py
│   └── mappings.py              # Stock symbols, sectors, aliases, Yahoo ticker resolution
├── utils/
│   ├── __init__.py
│   ├── config.py                # .env loader & ISO-8601 timestamp helper
│   ├── logger.py                # Console/file logger + thread-safe RunLogCollector
│   └── schemas.py               # Pydantic models for holdings, traces, and LLM outputs
└── logs/
    └── advisor.log              # Persistent execution log (auto-created at runtime)
```

---

## ⚙️ Installation & Setup

### 1. Prerequisites
- Python 3.10+
- A Google Gemini API key

### 2. Install Dependencies
```bash
cd AI-Investment-Advisor
pip install -r requirements.txt
```

### 3. Configure `.env`
Copy `.env.example` to `.env` and add your API key:
```bash
cp .env.example .env
```
Edit `.env`:
```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash
LOG_LEVEL=INFO
```

### 4. Run the Application
```bash
streamlit run main.py
```

---

## 📄 Portfolio CSV Format

The CSV uploader expects **2 columns**: `name` and `amount` (case-insensitive headers).

```csv
name,amount
INFY,25000
SBIN,15000
CIPLA,10000
```

You can also download a sample CSV directly from the **Option 1: Upload CSV** tab in the UI.

---

## ⚡ Performance & Observability

- **Parallel Stock Processing**: `MCPServer` runs up to 3 stocks concurrently using `ThreadPoolExecutor` and caps default target stocks to **3** (adjustable from `1` to `6` via the **Max Stocks to Analyze** slider).
- **Compact News Prompts**: `NewsAgent` sends the latest 5 articles with truncated summaries to Gemini while keeping full metadata for traceability.
- **Timeouts**: LLM calls use `timeout=30` and `max_retries=1` so transient API `503` errors fall back cleanly instead of stalling.
- **Logs**: View stage-by-stage timings, extracted OHLCV, news headlines, and JSON payloads in the **Execution Logs & Extracted Data** tab or in `logs/advisor.log`.

---

## ⚠️ Disclaimer

This project is for educational and informational purposes only and does not constitute financial or investment advice. Always consult a qualified financial advisor before making investment decisions.
