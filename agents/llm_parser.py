from typing import Dict, Optional
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from utils.config import get_gemini_api_key, get_gemini_model, now_iso
from utils.logger import RunLogCollector, get_logger
from utils.schemas import ParsedInputOutput

logger = get_logger("LLMParserAgent")


class LLMParserAgent:
    """Parses optional natural-language queries using LangChain + google-genai."""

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
                max_output_tokens=500,
            )

    def parse(self, user_input: str, run_logs: Optional[RunLogCollector] = None) -> Dict:
        if not self.llm:
            msg = "GEMINI_API_KEY not configured; returning empty parsed context."
            logger.warning(msg)
            if run_logs:
                run_logs.add("LLMParser", msg, level="WARNING")
            return {
                "action": "buy",
                "investments": [],
                "current_portfolio_value": None,
                "sector_interest": None,
                "target_symbols": [],
                "trace": {"source": "fallback", "fetched_at": now_iso()},
            }

        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "You extract structured portfolio and buy/sell intent from user text. "
                "Return only accurate values present in the text; use null when absent.",
            ),
            ("human", "User input:\n'''{user_input}'''"),
        ])

        try:
            chain = prompt | self.llm.with_structured_output(ParsedInputOutput)
            result: ParsedInputOutput = chain.invoke({"user_input": user_input})
            data = result.model_dump()
            data["trace"] = {
                "source": f"Gemini via LangChain ({self.model_name})",
                "fetched_at": now_iso(),
            }
            logger.info("Parsed natural language input via %s", self.model_name)
            if run_logs:
                run_logs.add("LLMParser", "Parsed natural language input", data=data)
            return data
        except Exception as e:
            logger.error("LLM parsing error: %s", e)
            if run_logs:
                run_logs.add("LLMParser", f"Parsing failed: {e}", level="ERROR")
            return {
                "action": "buy",
                "investments": [],
                "current_portfolio_value": None,
                "sector_interest": None,
                "target_symbols": [],
                "trace": {"source": "error_fallback", "fetched_at": now_iso()},
            }
