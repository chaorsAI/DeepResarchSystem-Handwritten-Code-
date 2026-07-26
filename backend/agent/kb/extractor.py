"""
从网络搜索摘要中提取事实。

使用LLM从搜索结果摘要中提取离散的、

可验证的事实。每个事实都带有
置信度评分，并链接到其来源 URL。

提取的事实随后存储在知识库（FactStore）中，可供未来的研究请求检索。
"""

from backend.agent.agent import Agent
from backend.agent.agent import Agent
from backend.agent.agent import Agent
from backend.agent.jsonUtils import JsonUtils
from backend.agent.kb.kb_prompts import EXTRACTION_INSTRUCTIONS

from __future__ import annotations
import json
from typing import Optional

from loguru import logger


# ── FactExtractor ─────────────────────────────────────────────────────────
class FactExtractor:
    """
    从搜索结果摘要中提取结构化事实。
    """

    def __init__(self, model_id="deepseek-v4-pro"):
        self.model_id = model_id

    def extract(self, summary: str, research_topic: str = "") -> list[dict]:
        """
        从单个搜索结果摘要中提取事实。

        Args:
            summary: 网页搜索结果文本（已由 LLM 进行摘要）
            research_topic: 用于提供上下文的整体研究主题

        Returns:
            List of {fact, source_url, confidence} dicts.
        """
        if not summary or len(summary) < 50:
            logger.debug("[KB-extractor] 摘要过短，省略提取")
            return []

        agent = Agent(model_id=self.model_id) if self.model_id else Agent()
        agent.set_step_prompt(EXTRACTION_INSTRUCTIONS)

        raw = agent.step(
            research_topic=research_topic or "(extracting facts)",
            summary=summary[:8000],  # truncate for safety
        )

        try:
            json_str = JsonUtils.extract_pattern(raw, pattern="json")
            facts = json.loads(json_str)
            if isinstance(facts, list):
                facts = self._validate(facts)
                logger.info(
                    f"[KB-extractor] extracted {len(facts)} facts "
                    f"from summary ({len(summary)} chars)"
                )
                return facts
        except json.JSONDecodeError as exc:
            logger.warning(
                f"[KB-extractor] JSON parse failed — LLM returned malformed JSON: {exc}"
            )
        except (ValueError, TypeError) as exc:
            logger.warning(
                f"[KB-extractor] data validation failed ({type(exc).__name__}): {exc}"
            )
        except Exception as exc:
            logger.warning(
                f"[KB-extractor] failed to parse facts ({type(exc).__name__}): {exc}"
            )

        return []

    @staticmethod
    def _validate(facts: list) -> list[dict]:
        """
        过滤和规整提取的facts.
        """
        valid = []
        for f in facts:
            if not isinstance(f, dict):
                continue
            fact_text = f.get("fact", "").strip()
            if not fact_text or len(fact_text) < 10:
                continue
            valid.append({
                "fact": fact_text,
                "source_url": f.get("source_url", ""),
                "confidence": min(1.0, max(0.0, float(f.get("confidence", 0.7)))),
                "category": f.get("category", "strategy"),
            })
            if len(valid) >= 10:
                break
        return valid
