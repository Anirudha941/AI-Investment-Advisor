import traceback
import pandas as pd
import streamlit as st

from data.mappings import resolve_symbol, stock_sectors, stock_symbols
from mcp import MCPServer
from utils.config import get_gemini_api_key, get_gemini_model


def initialize_session_state() -> None:
    if "user_investments" not in st.session_state:
        st.session_state.user_investments = []
    if "analysis_done" not in st.session_state:
        st.session_state.analysis_done = False
    if "analysis_result" not in st.session_state:
        st.session_state.analysis_result = None


def get_available_sectors() -> list[str]:
    predefined = set(stock_sectors.values())
    additional = {
        "Technology",
        "Healthcare",
        "Energy",
        "Finance",
        "Consumer Goods",
        "Telecommunications",
        "Utilities",
        "Automotive",
        "Construction",
    }
    return sorted(predefined.union(additional))


def parse_portfolio_csv(uploaded_file) -> tuple[list[dict], list[str]]:
    """Parse a 2-column CSV (name, amount) into normalized portfolio holdings."""
    errors: list[str] = []
    df = pd.read_csv(uploaded_file)
    df.columns = [str(c).strip().lower() for c in df.columns]

    if "name" not in df.columns or "amount" not in df.columns:
        return [], ["CSV must contain 'name' and 'amount' columns."]

    holdings: list[dict] = []
    for idx, row in df.iterrows():
        raw_name = str(row["name"]).strip()
        if not raw_name or raw_name.lower() == "nan":
            errors.append(f"Row {idx + 2}: empty name skipped.")
            continue
        try:
            amt = float(row["amount"])
        except (TypeError, ValueError):
            errors.append(f"Row {idx + 2} ({raw_name}): invalid amount '{row['amount']}'.")
            continue
        if amt <= 0:
            errors.append(f"Row {idx + 2} ({raw_name}): amount must be > 0.")
            continue

        symbol = resolve_symbol(raw_name)
        holdings.append({
            "name": stock_symbols.get(symbol, raw_name),
            "symbol": symbol,
            "amount": amt,
        })

    return holdings, errors


def main() -> None:
    initialize_session_state()

    st.set_page_config(
        page_title="AI Investment Advisor",
        page_icon="🧠",
        layout="wide",
    )

    st.title("🧠 AI Investment Advisor (LangChain + Gemini)")
    st.markdown(
        "Flow: **Buy / Sell** → **Stock Analysis (Python Technicals + Historical Risk)** "
        "→ **News Analysis (LLM Context)** → **LLM Decision (Traceable)**"
    )

    env_key = get_gemini_api_key()
    env_model = get_gemini_model()

    with st.sidebar:
        st.header("⚙️ Configuration (.env)")
        if env_key:
            st.success(f"✅ GEMINI_API_KEY loaded from .env ({env_model})")
        else:
            st.warning("⚠️ GEMINI_API_KEY not found in .env. Add it below or in .env.")

        api_key_override = st.text_input(
            "Optional API Key Override",
            type="password",
            help="Leave blank to use GEMINI_API_KEY from .env",
        )
        model_override = st.text_input(
            "Gemini Model",
            value=env_model,
            help="Loaded from GEMINI_MODEL in .env (default: gemini-2.5-flash)",
        )

        st.markdown("---")
        st.markdown("### 📐 Analytical Guardrails")
        st.markdown(
            "- **Python-only indicators** (SMA, EMA, RSI, MACD, Bollinger, ATR)\n"
            "- **LLM contextual news analysis** (no keyword-only scoring)\n"
            "- **Multi-factor decisions** (never RSI alone)\n"
            "- **Historical return & correlation risk**\n"
            "- **Full source & timestamp traceability**"
        )

    tab1, tab2, tab3 = st.tabs([
        "📋 Portfolio & Buy/Sell",
        "📊 Structured Analysis",
        "🪵 Execution Logs & Extracted Data",
    ])

    with tab1:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("1️⃣ Action & Financial Profile")
            action_label = st.radio(
                "Select Action",
                ["Buy Stock(s)", "Sell Stock(s)"],
                horizontal=True,
            )
            action = "buy" if action_label.startswith("Buy") else "sell"

            available_amount = st.number_input(
                "Available Amount for New Investment (₹)",
                min_value=0,
                max_value=50000000,
                value=50000,
                step=1000,
            )
            current_portfolio_value = st.number_input(
                "Current Total Portfolio Value (₹)",
                min_value=0,
                max_value=100000000,
                value=100000,
                step=1000,
            )
            risk_tolerance = st.selectbox(
                "Risk Tolerance",
                ["Conservative", "Moderate", "Aggressive"],
                index=1,
            )
            investment_timeline = st.selectbox(
                "Investment Timeline",
                ["Short-term (< 1 year)", "Medium-term (1-3 years)", "Long-term (> 3 years)"],
                index=2,
            )
            investment_goals = st.multiselect(
                "Investment Goals",
                ["Wealth Creation", "Regular Income", "Capital Preservation", "Tax Savings", "Retirement Planning"],
                default=["Wealth Creation"],
            )

            max_stocks = st.slider(
                "Max Stocks to Analyze (smaller = faster)",
                min_value=1,
                max_value=6,
                value=3,
            )

            st.markdown("---")
            st.subheader("2️⃣ Target Selection")
            selected_sectors: list[str] = []
            target_symbols: list[str] = []

            if action == "buy":
                selected_sectors = st.multiselect(
                    "Preferred Sectors (multi-select)",
                    get_available_sectors(),
                    default=["Information Technology"],
                )
                custom_buy = st.text_input(
                    "Specific Stocks to Evaluate for Buy (optional, comma-separated)",
                    placeholder="e.g. INFY, TCS, AAPL",
                    help="Leave blank to analyze stocks from your selected sectors.",
                )
                if custom_buy.strip():
                    target_symbols = [s.strip() for s in custom_buy.split(",") if s.strip()]
            else:
                holding_options = [
                    f"{inv['symbol']} ({inv['name']})" for inv in st.session_state.user_investments
                ]
                selected_sell_holdings = st.multiselect(
                    "Select Portfolio Holdings to Evaluate for Sell",
                    holding_options,
                    default=holding_options,
                )
                target_symbols = [item.split(" ")[0] for item in selected_sell_holdings]
                extra_sell = st.text_input(
                    "Or Enter Other Stock Symbol(s) to Sell (optional, comma-separated)",
                    placeholder="e.g. SBIN, CIPLA",
                )
                if extra_sell.strip():
                    target_symbols.extend([s.strip() for s in extra_sell.split(",") if s.strip()])

        with col2:
            st.subheader("3️⃣ Portfolio Input (CSV or Manual)")

            input_tab_csv, input_tab_manual = st.tabs(["📄 Option 1: Upload CSV", "✍️ Option 2: Manual Add"])

            with input_tab_csv:
                sample_csv = "name,amount\nINFY,25000\nSBIN,15000\nCIPLA,10000\n"
                st.download_button(
                    "⬇️ Download Sample Portfolio CSV",
                    data=sample_csv,
                    file_name="sample_portfolio.csv",
                    mime="text/csv",
                )
                uploaded_file = st.file_uploader(
                    "Upload Portfolio CSV (2 columns: name, amount)",
                    type=["csv"],
                )
                csv_mode = st.radio(
                    "Import Mode",
                    ["Replace current portfolio", "Append to current portfolio"],
                    horizontal=True,
                )
                if uploaded_file is not None:
                    try:
                        parsed_holdings, csv_errors = parse_portfolio_csv(uploaded_file)
                        for err in csv_errors:
                            st.warning(err)
                        if parsed_holdings:
                            st.dataframe(pd.DataFrame(parsed_holdings), use_container_width=True)
                            if st.button("✅ Import CSV Holdings"):
                                if csv_mode.startswith("Replace"):
                                    st.session_state.user_investments = parsed_holdings
                                else:
                                    st.session_state.user_investments.extend(parsed_holdings)
                                st.success(f"Imported {len(parsed_holdings)} holdings from CSV.")
                                st.rerun()
                    except Exception as exc:
                        st.error(f"Failed to read CSV: {exc}")

            with input_tab_manual:
                quick_pick = st.selectbox(
                    "Quick-select Popular Stock (optional)",
                    [""] + [f"{sym} - {name}" for sym, name in stock_symbols.items()],
                )
                m_col1, m_col2 = st.columns([2, 1])
                with m_col1:
                    manual_name = st.text_input(
                        "Stock / Company Name or Symbol",
                        value=quick_pick.split(" - ")[0] if quick_pick else "",
                        placeholder="e.g., INFY, Reliance, AAPL",
                    )
                with m_col2:
                    manual_amount = st.number_input(
                        "Amount (₹)",
                        min_value=0,
                        value=10000,
                        step=1000,
                    )
                if st.button("➕ Add Holding"):
                    if manual_name.strip() and manual_amount > 0:
                        sym = resolve_symbol(manual_name)
                        st.session_state.user_investments.append({
                            "name": stock_symbols.get(sym, manual_name.strip()),
                            "symbol": sym,
                            "amount": float(manual_amount),
                        })
                        st.success(f"Added {sym} (₹{manual_amount:,.0f})")
                        st.rerun()
                    else:
                        st.error("Enter a valid stock name/symbol and amount > 0.")

            st.markdown("---")
            st.write("**Current Portfolio Holdings:**")
            if st.session_state.user_investments:
                for idx, inv in enumerate(st.session_state.user_investments):
                    p_col1, p_col2 = st.columns([4, 1])
                    with p_col1:
                        st.write(f"• **{inv['symbol']}** ({inv['name']}): ₹{inv['amount']:,.0f}")
                    with p_col2:
                        if st.button("🗑️", key=f"del_{idx}"):
                            st.session_state.user_investments.pop(idx)
                            st.rerun()
                total_inv = sum(float(i["amount"]) for i in st.session_state.user_investments)
                st.info(f"**Total Invested:** ₹{total_inv:,.0f}")
            else:
                st.info("No portfolio holdings added yet. Upload a CSV or add manually.")

        st.markdown("---")
        _, btn_col, _ = st.columns([1, 2, 1])
        with btn_col:
            if st.button("🚀 Run Full Analysis Pipeline", type="primary", use_container_width=True):
                if action == "sell" and not target_symbols and not st.session_state.user_investments:
                    st.error("In Sell mode, please add portfolio holdings or enter target symbols.")
                else:
                    with st.spinner("Running Stock Analysis → News Analysis → LLM Decision..."):
                        try:
                            server = MCPServer(
                                llm_api_key=api_key_override or None,
                                model_name=model_override or None,
                            )
                            request = {
                                "action": action,
                                "investments": st.session_state.user_investments,
                                "available_amount": available_amount,
                                "current_portfolio_value": current_portfolio_value,
                                "risk_tolerance": risk_tolerance.lower(),
                                "investment_timeline": investment_timeline,
                                "investment_goals": investment_goals,
                                "sectors": selected_sectors,
                                "target_symbols": target_symbols,
                                "max_stocks": max_stocks,
                            }
                            result = server.process_structured(request)
                            st.session_state.analysis_result = result
                            st.session_state.analysis_done = True
                            st.success("✅ Analysis complete! Open 'Structured Analysis' and 'Execution Logs' tabs.")
                        except Exception as exc:
                            st.error(f"❌ Pipeline failed: {exc}")
                            with st.expander("Traceback"):
                                st.code(traceback.format_exc())

    with tab2:
        if st.session_state.analysis_done and st.session_state.analysis_result:
            display_analysis_results(st.session_state.analysis_result)
        else:
            st.info("Run an analysis from the 'Portfolio & Buy/Sell' tab first.")

    with tab3:
        if st.session_state.analysis_done and st.session_state.analysis_result:
            display_execution_logs(st.session_state.analysis_result)
        else:
            st.info("Execution logs and extracted raw data will appear here after running an analysis.")


def display_analysis_results(result: dict) -> None:
    st.header("📊 Structured Investment Analysis")
    st.caption(
        f"Run Timestamp: {result.get('run_timestamp', 'N/A')} | "
        f"Duration: {result.get('duration_sec', 'N/A')}s | "
        f"{result.get('analysis_summary', '')}"
    )

    port_risk = result.get("portfolio_risk", {})
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Action Mode", result.get("action", "buy").upper())
    m2.metric("Portfolio Risk", str(port_risk.get("risk_level", "unknown")).upper())
    m3.metric("Annualized Volatility", f"{port_risk.get('portfolio_volatility_pct', 0)}%")
    m4.metric("Avg Correlation", f"{port_risk.get('avg_pairwise_correlation', 0)}")
    m5.metric("Max Drawdown", f"{port_risk.get('max_drawdown_pct', 0)}%")

    corr_matrix = port_risk.get("correlation_matrix", {})
    if corr_matrix:
        with st.expander("📉 Historical Return Correlation Matrix & Portfolio Risk Trace", expanded=False):
            st.dataframe(pd.DataFrame(corr_matrix), use_container_width=True)
            st.json(port_risk.get("trace", {}))

    recommendations = result.get("recommendations", [])
    if not recommendations:
        st.warning("No stock recommendations were generated.")
        return

    buy_recs = [r for r in recommendations if "Buy" in r.get("recommendation", "")]
    hold_recs = [r for r in recommendations if r.get("recommendation") == "Hold"]
    sell_recs = [r for r in recommendations if "Sell" in r.get("recommendation", "")]
    avoid_recs = [r for r in recommendations if r.get("recommendation") == "Avoid"]

    t_all, t_buy, t_hold, t_sell, t_avoid = st.tabs([
        f"📈 All ({len(recommendations)})",
        f"🟢 Buy ({len(buy_recs)})",
        f"🔵 Hold ({len(hold_recs)})",
        f"🟠 Sell ({len(sell_recs)})",
        f"🔴 Avoid ({len(avoid_recs)})",
    ])

    with t_all:
        summary_rows = []
        for r in recommendations:
            ind = r.get("technical", {}).get("indicators", {})
            summary_rows.append({
                "Symbol": r.get("symbol"),
                "Company": r.get("company"),
                "Intent": r.get("action_intent", "").upper(),
                "Decision": r.get("recommendation"),
                "Confidence": r.get("confidence"),
                "Close": ind.get("Close"),
                "RSI_14": ind.get("RSI_14"),
                "Tech Signal": r.get("technical_signal"),
                "News Sentiment": r.get("news_sentiment"),
                "Cand. Corr": r.get("risk", {}).get("candidate_correlation"),
            })
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)
        for r in recommendations:
            display_stock_card(r)

    with t_buy:
        for r in buy_recs:
            display_stock_card(r)
        if not buy_recs:
            st.info("No Buy recommendations.")

    with t_hold:
        for r in hold_recs:
            display_stock_card(r)
        if not hold_recs:
            st.info("No Hold recommendations.")

    with t_sell:
        for r in sell_recs:
            display_stock_card(r)
        if not sell_recs:
            st.info("No Sell recommendations.")

    with t_avoid:
        for r in avoid_recs:
            display_stock_card(r)
        if not avoid_recs:
            st.info("No Avoid recommendations.")


def display_stock_card(rec: dict) -> None:
    title = f"{rec.get('symbol')} ({rec.get('company')}) — {rec.get('recommendation')} [{rec.get('confidence')} Confidence]"
    with st.expander(title, expanded=False):
        st.markdown(f"**LLM Reasoning:** {rec.get('reasoning', '')}")
        if rec.get("action_plan"):
            st.markdown(f"**Action Plan:** {rec.get('action_plan')}")
        if rec.get("key_factors"):
            st.markdown("**Key Factors:** " + " | ".join(rec["key_factors"]))

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### 📈 Python Technical Indicators")
            tech = rec.get("technical", {})
            ind = tech.get("indicators", {})
            if ind:
                ind_df = pd.DataFrame([{"Indicator": k, "Value": v} for k, v in ind.items()])
                st.dataframe(ind_df, use_container_width=True, hide_index=True)
            if tech.get("signal_breakdown"):
                st.write("**Signal Breakdown:**", tech["signal_breakdown"])

        with c2:
            st.markdown("#### 📰 News Context Analysis")
            news = rec.get("news", {})
            st.write(f"**Sentiment:** {news.get('sentiment', 'neutral')} ({news.get('confidence', 'Low')})")
            st.write(f"**Summary:** {news.get('summary', '')}")
            if news.get("key_drivers"):
                st.write("**Key Drivers:**", news["key_drivers"])
            if news.get("risk_flags"):
                st.write("**Risk Flags:**", news["risk_flags"])
            articles = news.get("articles", [])
            if articles:
                art_df = pd.DataFrame([
                    {
                        "Title": a.get("title"),
                        "Publisher": a.get("publisher"),
                        "Published": a.get("published_at"),
                    }
                    for a in articles
                ])
                st.dataframe(art_df, use_container_width=True, hide_index=True)

        st.markdown("#### 🔍 Data Traceability")
        trace_rows = [
            {"Stage": "Technical Data", **rec.get("technical", {}).get("trace", {})},
            {"Stage": "News Fetch", **rec.get("news", {}).get("trace", {})},
            {"Stage": "News LLM", **rec.get("news", {}).get("llm_trace", {})},
            {"Stage": "Historical Risk", **rec.get("risk", {}).get("trace", {})},
            {"Stage": "LLM Decision", **rec.get("decision_trace", {})},
        ]
        st.dataframe(pd.DataFrame(trace_rows), use_container_width=True, hide_index=True)


def display_execution_logs(result: dict) -> None:
    st.header("🪵 Execution Logs & Extracted Data")
    logs = result.get("execution_logs", [])
    if not logs:
        st.info("No execution logs recorded.")
        return

    log_table = pd.DataFrame([
        {
            "Timestamp": e.get("timestamp"),
            "Level": e.get("level"),
            "Stage": e.get("stage"),
            "Symbol": e.get("symbol"),
            "Message": e.get("message"),
        }
        for e in logs
    ])
    st.dataframe(log_table, use_container_width=True, hide_index=True)

    st.subheader("Detailed Extracted Payloads")
    for idx, entry in enumerate(logs):
        if entry.get("data"):
            label = f"[{entry['timestamp']}] {entry['stage']} ({entry['symbol']}) — {entry['message']}"
            with st.expander(label, expanded=False):
                st.json(entry["data"])


if __name__ == "__main__":
    main()
