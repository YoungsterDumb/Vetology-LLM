import os
import json
import time
import logging
from abc import ABC, abstractmethod
from typing import List, Dict, Any

from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import google.generativeai as genai
from google.api_core import exceptions as google_exceptions

from src.config import (
    LLM_PROVIDER, OPENAI_API_KEY,
    MODEL_NAME, TARGET_CONDITIONS,
)

logger = logging.getLogger(__name__)


# ──────────────────────────── Prompt Config Loader ────────────────────────────

def _load_prompt_config() -> dict:
    """
    Load prompt configuration from prompt.json.
    Searches in the project root (one level up from src/).
    Falls back to empty dict if file not found.
    """
    # Look for prompt.json relative to this file (src/ -> project root)
    here = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(here, "..", "prompt.json")
    config_path = os.path.normpath(config_path)

    if not os.path.exists(config_path):
        logger.warning(f"prompt.json not found at {config_path}. Using default prompt.")
        return {}

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    logger.info(f"Loaded prompt config from {config_path}")
    return config


# Load once at module import time
_PROMPT_CONFIG = _load_prompt_config()

# ──────────────────────────── Prompt Builder ────────────────────────────

def build_batch_labeling_prompt(
    reports: List[Dict[str, str]],
    diseases: List[str],
) -> str:
    """
    Build a structured prompt for batch labeling using config from prompt.json.
    Each report is presented with separate Findings / Conclusion / Recommendation blocks.
    """
    cfg = _PROMPT_CONFIG
    labels = cfg.get("report_section_labels", {})
    empty_val = labels.get("empty_value", "N/A")

    num_reports = len(reports)

    # ── Build disease list ──
    disease_list = "\n".join(f"  - {d}" for d in diseases)

    # ── Build report blocks ──
    report_blocks = []
    for i, rpt in enumerate(reports, start=1):
        findings_label      = labels.get("findings",       "Findings")
        conclusion_label    = labels.get("conclusion",     "Conclusion")
        recommendation_label = labels.get("recommendation", "Recommendation")
        report_blocks.append(
            f"--- REPORT {i} ---\n"
            f"{findings_label:<14}: {rpt.get('findings') or empty_val}\n"
            f"{conclusion_label:<14}: {rpt.get('conclusion') or empty_val}\n"
            f"{recommendation_label:<14}: {rpt.get('recommendation') or empty_val}\n"
        )
    reports_text = "\n".join(report_blocks)

    # ── Pull config sections (with fallbacks) ──
    role = cfg.get("role", "You are an expert veterinary radiologist.")

    task_template = cfg.get("task", 
        'Classify EVERY condition as "Abnormal" or "Normal" for each of the {num_reports} report(s).')
    task = task_template.replace("{num_reports}", str(num_reports))

    rules_cfg = cfg.get("classification_rules", {})
    abnormal_bullets = "\n".join(f"   - {r}" for r in rules_cfg.get("mark_abnormal", []))
    normal_bullets   = "\n".join(f"   - {r}" for r in rules_cfg.get("mark_normal", []))
    edge_bullets     = "\n".join(f"   - {r}" for r in rules_cfg.get("edge_cases", []))

    fmt_cfg = cfg.get("output_format", {})
    fmt_instructions = "\n".join(
        f"{i+1}. {line.replace('{num_reports}', str(num_reports))}"
        for i, line in enumerate(fmt_cfg.get("instructions", []))
    )
    fmt_example = json.dumps(
        fmt_cfg.get("example", {"predictions": [{"condition_name": "Normal"}]}),
        indent=2
    )
    # Escape braces for f-string safety
    fmt_example_escaped = fmt_example.replace("{", "{{").replace("}", "}}")

    # ── Assemble final prompt ──
    prompt = f"""\
## ROLE
{role}

## TASK
{task}

## CONDITIONS TO EVALUATE
{disease_list}

## CLASSIFICATION RULES
1. Mark "Abnormal" if the report contains ANY of the following:
{abnormal_bullets}

2. Mark "Normal" if the report contains ANY of the following:
{normal_bullets}

3. Edge cases:
{edge_bullets}

## REPORTS
{reports_text}

## OUTPUT FORMAT
{fmt_instructions}

{fmt_example_escaped}
"""
    return prompt


class BaseLLMService(ABC):
    """Abstract base for LLM services."""

    def __init__(self, model_name: str):
        self.model_name = model_name

    @abstractmethod
    def _call_api(self, prompt: str) -> str:
        """Call the specific LLM API and return raw text."""
        ...

    def call_batch(self, reports: List[Dict[str, str]], diseases: List[str]) -> List[Dict]:
        """
        Build prompt, call API, parse JSON response.
        Returns a list of dicts (one per report), each mapping disease -> "Normal"/"Abnormal".
        """
        prompt = build_batch_labeling_prompt(reports, diseases)

        try:
            text = self._call_api(prompt).strip()

            # Strip markdown code fences if present
            if text.startswith("```"):
                text = text.replace("```json", "").replace("```", "").strip()

            results = json.loads(text)
            
            # Robust parsing: 
            # 1. If it's already a list, use it.
            # 2. If it's a dict, find the first value that is a list.
            if isinstance(results, dict):
                for val in results.values():
                    if isinstance(val, list):
                        results = val
                        break
            
            if not isinstance(results, list):
                logger.warning(f"Could not find results list in LLM response: {text[:200]}...")
                return []
                
            return results

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON response: {e}")
            return []
        except Exception as e:
            logger.error(f"LLM API error ({self.__class__.__name__}): {e}")
            return []




# ──────────────────────────── OpenAI ────────────────────────────

class OpenAIService(BaseLLMService):
    def __init__(self, model_name: str = MODEL_NAME):
        super().__init__(model_name)
        if not OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY not found in .env")
        from openai import OpenAI
        self.client = OpenAI(api_key=OPENAI_API_KEY, base_url = "https://api.key4u.shop/v1")

    @retry(
        wait=wait_exponential(multiplier=5, min=10, max=120),
        stop=stop_after_attempt(7),
    )
    def _call_api(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=4096,
            response_format={"type": "json_object"}
        )
        return response.choices[0].message.content


# ──────────────────────────── Factory ────────────────────────────

def get_llm_service() -> BaseLLMService:
    """Create the right LLM service based on LLM_PROVIDER env var."""
    provider = LLM_PROVIDER.lower()
    if provider == "gemini":
        return GeminiService()
    elif provider == "openai":
        return OpenAIService()
    else:
        raise ValueError(f"Unsupported LLM provider: '{provider}'. Use 'gemini' or 'openai'.")
