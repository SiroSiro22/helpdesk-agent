"""Cấu hình tập trung cho SiroTech Helpdesk Agent (paths, model routing, budgets, audit)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
POLICIES_DIR = DATA_DIR / "policies"
SKILLS_DIR = PROJECT_ROOT / "skills"
RUNS_DIR = PROJECT_ROOT / "runs"

ORDERS_FILE = DATA_DIR / "orders.json"
INVENTORY_FILE = DATA_DIR / "inventory.json"
TICKETS_FILE = DATA_DIR / "tickets.json"
MEMORY_FILE = DATA_DIR / "memory.json"
REFUNDS_FILE = DATA_DIR / "refunds.json"
HANDOFFS_FILE = DATA_DIR / "handoffs.json"
SESSIONS_DB_FILE = DATA_DIR / "runtime" / "sessions.db"

DEFAULT_BASE_URL = "https://api-fit.hcmus.edu.vn/v1"
DEFAULT_MODEL = "Qwen-27B"
DEFAULT_REFERENCE_DATE = "2026-12-18"
DEFAULT_AUDIT_LOG_FILE = RUNS_DIR / "audit.jsonl"


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    api_key: str
    base_url: str
    main_model: str
    fast_model: str
    trace_log_content: bool
    default_audit_log_file: Path
    reference_date: str
    tool_cache_ttl_seconds: float
    max_token_budget: int
    run_timeout_seconds: float
    max_history_turns: int
    use_fast_regex_classifier: bool
    use_mcp: bool


def get_settings(*, load_env_file: bool = True) -> Settings:
    """Đọc cấu hình runtime từ biến môi trường (tập trung một nơi duy nhất)."""
    if load_env_file:
        load_dotenv()

    api_key = (os.getenv("FITAI_API_KEY") or os.getenv("OPENAI_API_KEY") or "").strip()
    base_url = (os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL") or DEFAULT_BASE_URL).strip()
    main_model = (os.getenv("LLM_MODEL") or os.getenv("MODEL_NAME") or DEFAULT_MODEL).strip()
    fast_model = (os.getenv("LLM_FAST_MODEL") or main_model).strip()
    trace_log_content = _parse_bool(os.getenv("TRACE_LOG_CONTENT"), default=False)
    audit_path_raw = os.getenv("AUDIT_LOG_FILE", "").strip()
    audit_file = Path(audit_path_raw) if audit_path_raw else DEFAULT_AUDIT_LOG_FILE
    reference_date = (os.getenv("REFERENCE_DATE") or DEFAULT_REFERENCE_DATE).strip()
    tool_cache_ttl = float(os.getenv("TOOL_CACHE_TTL_SECONDS", "300"))
    max_token_budget = int(os.getenv("MAX_TOKEN_BUDGET", "32000"))
    run_timeout = float(os.getenv("RUN_TIMEOUT_SECONDS", "60"))
    max_history_turns = int(os.getenv("MAX_HISTORY_TURNS", "12"))
    use_fast_regex_classifier = _parse_bool(os.getenv("USE_FAST_REGEX_CLASSIFIER"), default=False)
    use_mcp = _parse_bool(os.getenv("MCP_ENABLED"), default=False)

    return Settings(
        api_key=api_key,
        base_url=base_url,
        main_model=main_model,
        fast_model=fast_model,
        trace_log_content=trace_log_content,
        default_audit_log_file=audit_file,
        reference_date=reference_date,
        tool_cache_ttl_seconds=tool_cache_ttl,
        max_token_budget=max_token_budget,
        run_timeout_seconds=run_timeout,
        max_history_turns=max_history_turns,
        use_fast_regex_classifier=use_fast_regex_classifier,
        use_mcp=use_mcp,
    )
