# judger.py    Agent 评估员:LLM-as-Judge



from __future__ import annotations

from backend.agent.agent import Agent
from eval.judge_prompts import *

import json
import os
import re
import traceback
import types as _types
from typing import Any, Union, get_args, get_origin
from pydantic import BaseModel, Field, ValidationError
import sys as _sys

from loguru import logger

from backend.agent.configuration import get_judge_model_id

# judge 结构化输出的重试次数与输出 token 上限
# max_tokens 显式调大：citation 维度含 per_citation 明细，服务端默认上限
# （通常 4096）会静默截断 JSON，导致 "Expecting value" 类解析失败
_JUDGE_MAX_ATTEMPTS = 3
_JUDGE_MAX_TOKENS = 8192
# 部分解析失败时的兜底中性分（1-5）
_NEUTRAL_SCORE = 3
_PARSE_FAIL_REASON = "judge 输出解析失败，该维度按缺失处理"

# 统一追加到每个评分 prompt 末尾的 JSON 输出硬性契约
# LLM 在长 reason 文本中随手输出半角双引号/代码围栏是 JSON 解析失败的首要原因，
# 在 prompt 侧做格式约束属于第一层防御（解析修复与重试兜底属于后续防线）
_JSON_OUTPUT_CONTRACT = (
    "\n\n# JSON 输出硬性要求\n"
    "1. 只输出一个 JSON 对象本身：以 { 开头、以 } 结尾，"
    "禁止输出 ```json 围栏、注释或 JSON 前后的任何解释文字；\n"
    "2. 所有字符串值中一律禁止出现半角双引号（英文 \" 字符），"
    "引用原文时改用中文引号「」或书名号《》；\n"
    "3. reason/assessment/paragraph_summary 等说明性字段每条控制在 200 字以内，"
    "使用中文分号分点，禁止换行、禁止嵌套代码块；\n"
    "4. 必须完整输出本格式中的全部字段，数值字段只填数字，禁止省略字段。\n"
)


# ---------- Judger 结构化输出 ----------
# 打分类
class JudgeScore(BaseModel):
    score: int = Field(ge=1, le=5)
    reason: str

# E2E评分  对应 E2E_JUDGE_INSTRUCTIONS 标准
class E2EScore(BaseModel):
    factual_accuracy: JudgeScore        # 事实准确性
    information_coverage: JudgeScore    # 信息覆盖度
    logical_structure: JudgeScore       # 逻辑性
    timeliness: JudgeScore              # 时效性
    citation_quality: JudgeScore        # 引用质量
    overall_score: float                # 总分
    overall_assessment: str             # 整体评价
    hallucination_check: dict           # 幻觉检查

class PlanScore(BaseModel):
    requirement_coverage: JudgeScore
    question_clarity: JudgeScore
    structure_quality: JudgeScore
    overall_score: float
    missing_dimensions: list[str] = Field(default_factory=list)
    assessment: str


class QueryScore(BaseModel):
    coverage: JudgeScore
    independence: JudgeScore
    search_friendliness: JudgeScore
    overall_score: float
    missing_angles: list[str] = Field(default_factory=list)
    assessment: str


class SummarizationScore(BaseModel):
    factual_fidelity: JudgeScore
    key_info_extraction: JudgeScore
    source_attribution: JudgeScore
    overall_score: float
    hallucinations: list[str] = Field(default_factory=list)
    assessment: str


class CritiqueScore(BaseModel):
    sufficiency_judgment: JudgeScore
    gap_identification: JudgeScore
    follow_up_query_quality: JudgeScore
    overall_score: float
    is_sufficiency_correct: bool
    assessment: str


class CitationPerRef(BaseModel):
    """单条引用审计记录。"""
    url: str
    label: str = ""
    paragraph_summary: str = ""
    source_title: str = ""
    status: str = ""  # valid | weak | content_mismatch | url_not_found
    reason: str = ""


class CitationSummaryStats(BaseModel):
    valid_rate: float = 0.0
    most_common_issue: str = ""
    worst_offender_url: str = ""


class CitationScore(BaseModel):
    total_citations: int
    valid_citations: int
    weak_citations: int = 0
    invalid_citations: int
    per_citation: list[CitationPerRef] = Field(default_factory=list)
    citation_accuracy_score: int = Field(ge=1, le=5)
    summary_stats: CitationSummaryStats | None = None
    assessment: str


class PlanQueryAlignmentScore(BaseModel):
    coverage_consistency: JudgeScore
    plan_fidelity: JudgeScore
    structural_decomposition: JudgeScore
    overall_score: float
    covered_dimensions: list[str] = Field(default_factory=list)
    missed_dimensions: list[str] = Field(default_factory=list)
    cross_reference_table: list[dict] = Field(default_factory=list)
    assessment: str


class PlanReflectionScore(BaseModel):
    intent_recognition: JudgeScore
    feedback_incorporation: JudgeScore
    overall_score: float
    actual_behavior: str = ""
    assessment: str


def _safe_format(template: str, **kwargs) -> str:
    """
    解决极端边界场景：被替换的“值”里，恰好包含了“占位符”的字符串。

    使用两阶段标记方法，使得某个值中包含另一个键的占位符字符串
    （例如报告中包含字面文本 ``{research_topic}``）不会被意外替换。
    1. 将占位符替换为固定前缀+随机id 生成的 key
    2. 记录 新占位符 和对应 value 的 关系
    3. 再把 新占位符 替换成 value

    eg：
    research_topic = "2024年大模型监管政策"
    report = "国内监管趋严，需参考{research_topic}的国际对比部分，建议跟进欧盟AI法案。"
    # 注意：report里的{research_topic}是普通字符串，不是要替换的占位符！

    ❌直接替换：
    # 研究主题
    【2024年大模型监管政策】
    # 待评估的报告
    国内监管趋严，需参考【2024年大模型监管政策】的国际对比部分，建议跟进欧盟AI法案。

    ✅安全替换：
    # 研究主题
    【2024年大模型监管政策】

    # 待评估的报告
    国内监管趋严，需参考【{research_topic}】的国际对比部分，建议跟进欧盟AI法案。
    """
    import uuid as _uuid
    markers: dict[str, str] = {}
    for key, value in kwargs.items():
        marker = f"__FMT_{_uuid.uuid4().hex}__"
        template = template.replace("{" + key + "}", marker)
        markers[marker] = str(value)
    for marker, value in markers.items():
        template = template.replace(marker, value)
    return template


# ---------- judge JSON 解析辅助函数 ----------
def _extract_json_text(raw: str) -> str:
    """
    从 LLM 原始回复中提取 JSON 文本，提取策略依次降级：
      1. ```json 围栏块（取最长的一块，避免 reason 内嵌围栏导致非贪婪截断）
      2. 首个 { 到最后一个 } 的区间（无围栏或围栏不闭合时兜底）
      3. 原文 strip

    Args:
        raw: LLM 原始回复文本

    Returns:
        可供 json.loads 尝试解析的文本
    """
    fenced_blocks = re.findall(r"```(?:json)?\s*(.*?)```", raw, re.DOTALL)
    if fenced_blocks:
        return max(fenced_blocks, key=len).strip()

    # 无围栏（含 ```json 开头但被 max_tokens 截断、没有收尾 ``` 的场景）：
    # 取首个 { 到文本末尾。不能截到“最后一个 }”——截断输出中最后一个完整 }
    # 之后往往还挂着未写完的字段，截掉它们会丢失本该被补全修复的内容
    start = raw.find("{")
    if start != -1:
        return raw[start:].strip()

    return raw.strip()


def _repair_truncated_json(text: str) -> str | None:
    """
    尝试修复因输出长度截断而未闭合的 JSON。

    扫描字符串开闭状态与括号栈：若结尾停在未闭合的字符串/数组/对象内，
    依次补 `"`、`}`、`]`，并在直接拼接与先剔除尾部悬挂逗号两种形态中
    返回首个可解析结果。无法修复时返回 None。

    Args:
        text: 已提取但解析失败的 JSON 文本

    Returns:
        修复后可解析的 JSON 文本，或 None
    """
    candidate = text.strip()
    bracket_stack: list[str] = []
    in_string = False
    is_escaped = False

    for char in candidate:
        if in_string:
            if is_escaped:
                is_escaped = False
            elif char == "\\":
                is_escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "{[":
            bracket_stack.append("}" if char == "{" else "]")
        elif char in "}]" and bracket_stack and bracket_stack[-1] == char:
            bracket_stack.pop()

    suffix = ('"' if in_string else "") + "".join(reversed(bracket_stack))
    if not suffix:
        return None

    stripped = candidate.rstrip().rstrip(",")
    for repaired in (stripped + suffix, candidate + suffix):
        try:
            json.loads(repaired)
            return repaired
        except json.JSONDecodeError:
            continue
    return None


def _is_union_annotation(annotation: Any) -> bool:
    """
    判断类型注解是否为 Union。

    必须同时兼容两种写法：typing.Optional[X]/Union[X, Y] 的 origin 是
    typing.Union；而 X | None 新语法（PEP 604）在 Python 3.10+
    运行时的 origin 是 types.UnionType，仅比较 is Union 会漏判。

    Args:
        annotation: pydantic 字段上的类型注解

    Returns:
        注解是否为任一形式的 Union
    """
    origin = get_origin(annotation)
    return origin is Union or origin is _types.UnionType


def _default_value_for_annotation(annotation: Any) -> Any:
    """
    按 pydantic 字段注解生成缺失字段的兜底默认值。

    Args:
        annotation: 字段类型注解

    Returns:
        与类型对应的安全默认值（嵌套 BaseModel 递归填充）
    """
    # Optional 类型：取其非 None 实参；仅一个实参时（如 Optional[X]）用它继续判断
    if _is_union_annotation(annotation):
        args = [arg for arg in get_args(annotation) if arg is not type(None)]
        if len(args) == 1:
            annotation = args[0]

    if isinstance(annotation, type):
        if issubclass(annotation, JudgeScore):
            return JudgeScore(score=_NEUTRAL_SCORE, reason=_PARSE_FAIL_REASON)
        if issubclass(annotation, BaseModel):
            return _build_score_with_defaults(annotation, {})
        if annotation is float:
            return 0.0
        if annotation is int or annotation is bool:
            return 0 if annotation is int else False
        if annotation is str:
            return _PARSE_FAIL_REASON
        if annotation is dict:
            return {}

    # list[str] / list[dict] 等泛型容器一律以空列表兜底
    # 注意必须在 union 解包之后再判断（optional[list[X]] 已被替换为 list[X]）
    if get_origin(annotation) is list:
        return []
    return None


def _build_score_with_defaults(model_cls: type[BaseModel], data: dict) -> BaseModel | None:
    """
    用部分解析结果容错构造评分模型：合法字段保留，缺失字段补默认值。

    用于 judge 返回的 JSON 可解析但顶层字段不完整（3 次重试后仍缺键）
    的场景，避免单个维度评分对象构造失败拖垮整个组件评估。

    Args:
        model_cls: 目标 pydantic 评分模型类
        data: judge 已解析出的（可能不完整的）字典

    Returns:
        容错构造出的模型实例；连部分构造都失败时返回 None
    """
    if not isinstance(data, dict):
        return None

    allowed_fields = set(model_cls.model_fields.keys())
    cleaned: dict[str, Any] = {key: value for key, value in data.items() if key in allowed_fields}

    for field_name, field_info in model_cls.model_fields.items():
        if field_name in cleaned:
            annotation = field_info.annotation
            # 嵌套 BaseModel（如 JudgeScore）给的是 dict 时也可能缺键，
            # 需要对它递归执行同样的容错构造
            # candidate_types 归一为元组：Union/optional 取全部成员，
            # 普通类型包成一元组，下面用同一套循环处理
            candidate_types = (
                get_args(annotation)
                if _is_union_annotation(annotation)
                else (annotation,)
            )
            for nested_type in candidate_types:
                # 仅处理"真正的嵌套模型"成员；NoneType 等非 BaseModel
                # 候选（如 summary_stats: X | None 里的 None）跳过继续找，
                # 不能提前退出——否则写成 None | X 时会漏掉嵌套模型
                if not (
                    isinstance(nested_type, type)
                    and issubclass(nested_type, BaseModel)
                ):
                    continue
                if isinstance(cleaned[field_name], dict):
                    nested = _build_score_with_defaults(
                        nested_type, cleaned[field_name]
                    )
                    # 递归构造成功才替换；返回 None 时保留原值，
                    # 交给末尾 pydantic 统一处理，避免静默吞错
                    if nested is not None:
                        cleaned[field_name] = nested
                # 评分字段约定至多含一个 BaseModel 成员，找到即可停止
                break
            continue
        # 字段缺失：按类型注解补默认值；返回 None 表示该字段本身
        # 允许缺失（optional），保持缺省即可
        default_value = _default_value_for_annotation(field_info.annotation)
        if default_value is not None:
            cleaned[field_name] = default_value

    try:
        return model_cls(**cleaned)
    except ValidationError as exc:
        logger.warning(f"[Judge] {model_cls.__name__} 容错构造仍失败: {exc}")
        return None


# ---------- Judger 类 ----------
class Judger:
    """
    传入评分提示词调用 LLM 评价
    """
    def __init__(self, model_id: str | None = None):
        self.model = model_id or os.getenv("EVAL_MODEL", os.getenv("JUDGE_MODEL", ""))
        if not self.model:
            # 回退到可用模型列表中的最后一个模型
            self.model = get_judge_model_id()
        logger.info(f"Judge 已初始化，模型={self.model}")

    def _call(self, prompt: str) -> dict[str, Any]:
        """
        调用 LLM 评估并解析其 JSON 输出。

        分层防御：
          1. prompt 侧追加 JSON 输出硬性契约；
          2. 宽松提取 JSON 文本（围栏块/花括号区间兜底）；
          3. 解析失败时先尝试截断自动补全修复；
          4. 仍失败则把上次原始输出与具体解析错误回灌给模型，
             让其针对性修复（区别于旧版用同一 prompt 盲目重发）；
          5. 全部失败后返回空字典，由上层走容错构造，不允许炸掉评估。

        Args:
            prompt: 评分提示词（不含输出契约）

        Returns:
            解析出的评分字典；全部失败时返回 {}
        """
        judge_agent = Agent(model_id=self.model)
        base_prompt = prompt + _JSON_OUTPUT_CONTRACT
        repair_hint = ""
        last_raw = ""
        for attempt in range(_JUDGE_MAX_ATTEMPTS):
            try:
                raw = judge_agent(
                    base_prompt + repair_hint,
                    max_tokens=_JUDGE_MAX_TOKENS,
                )
                last_raw = raw
                json_str = _extract_json_text(raw)
                result = json.loads(json_str)
                _sys.stderr.write(
                    f"[judge] 第 {attempt + 1} 次尝试成功，"
                    f"解析出 {len(result)} 个顶层键\n"
                )
                return result
            except json.JSONDecodeError as exc:
                parse_error = (
                    f"{exc.msg}（line {exc.lineno} col {exc.colno}, char {exc.pos}）"
                )
                # 先尝试本地自动修复（典型场景：输出被 max_tokens 截断）
                repaired = _repair_truncated_json(_extract_json_text(last_raw))
                if repaired is not None:
                    try:
                        result = json.loads(repaired)
                        logger.warning("[judge] JSON 截断自动修复成功，无需重试")
                        return result
                    except json.JSONDecodeError:
                        pass

                # 将错误回灌，让模型针对性修复而非盲目重发同一 prompt
                repair_hint = (
                    "\n\n# 上一次输出的 JSON 无法解析\n"
                    f"解析错误：{parse_error}\n"
                    "请只输出修正后的完整 JSON 对象（以 { 开头、以 } 结尾，"
                    "无任何围栏和解释；字符串内引用一律使用中文引号「」）。"
                )
                _sys.stderr.write(
                    f"[judge] 第 {attempt + 1} 次尝试失败\n"
                    f"  raw[:500]: {last_raw[:500]}\n"
                    f"  错误: {parse_error}\n"
                )
            except Exception:
                _sys.stderr.write(
                    f"[judge] 第 {attempt + 1} 次尝试失败（非解析异常）\n"
                    f"  raw[:500]: {last_raw[:500]}\n"
                    f"  错误: {traceback.format_exc()}\n"
                )
                continue
        _sys.stderr.write("[judge] 全部尝试均失败，返回空字典交由上层容错处理\n")
        return {}

    def _coerce_score(
        self,
        model_cls: type[BaseModel],
        result: dict[str, Any],
        dimension: str,
    ) -> BaseModel | None:
        """
        将 judge 字典构造为结构化评分模型；字段不完整时容错构造。

        Args:
            model_cls: 目标评分模型类
            result: judge 返回的评分字典
            dimension: 维度名称（仅用于日志）

        Returns:
            评分模型实例；彻底无法构造时返回 None
        """
        if not result:
            logger.warning(f"[judge] {dimension} 维度无有效输出，按缺失字段容错构造")
            return _build_score_with_defaults(model_cls, {})
        try:
            return model_cls(**result)
        except ValidationError as exc:
            logger.warning(
                f"[judge] {dimension} 维度字段校验失败（{exc}），"
                "使用部分解析结果容错构造"
            )
            return _build_score_with_defaults(model_cls, result)

    # -- 端到端 --
    def evaluate_report(
        self, *, research_topic: str, search_sources: str, report: str
    ) -> E2EScore:
        prompt = _safe_format(E2E_JUDGE_INSTRUCTIONS,
            research_topic=research_topic,
            search_sources=search_sources,
            report=report,
        )
        result = self._call(prompt)
        return self._coerce_score(E2EScore, result, "e2e_report")

    # -- 组件级评估 --
    def evaluate_plan(self, *, research_topic: str, plan: str) -> PlanScore:
        """
        评估 计划 部分
        :param research_topic:
        :param plan:
        :return:
        """
        prompt = _safe_format(
            PLAN_JUDGE_INSTRUCTIONS,
            research_topic=research_topic,
            # 上下文截断，防止 LLM 出现严重的位置偏见。这里更好的方式是先进行摘要
            plan=plan[:8000]
        )
        result = self._call(prompt)
        return self._coerce_score(PlanScore, result, "plan")

    def evaluate_queries(
            self, *, research_topic: str, queries: list[str], reason: str
    ) -> QueryScore:
        """
        评估 查询 部分
        :param research_topic:
        :param queries:
        :param reason: 
        :return: 
        """
        prompt = _safe_format(
            QUERY_JUDGE_INSTRUCTIONS,
            research_topic=research_topic,
            queries=json.dumps(queries, ensure_ascii=False,indent=2),
            reason=reason
        )
        result = self._call(prompt)
        return self._coerce_score(QueryScore, result, "query")

    def evaluate_summarization(
            self, *, search_query: str, raw_search_results: str, summary: str
    ) -> SummarizationScore:
        """
        摘要 部分评估
        :param search_query:
        :param raw_search_results:
        :param summary:
        :return:
        """
        prompt = _safe_format(
            SUMMARIZATION_JUDGE_INSTRUCTIONS,
            search_query=search_query,
            raw_search_results=raw_search_results[:12000],
            summary=summary[:8000]
        )
        result = self._call(prompt)
        return self._coerce_score(SummarizationScore, result, "summarization")

    def evaluate_critique(
            self,
            *,
            research_topic: str,
            summaries: str,
            is_sufficient: bool,
            knowledge_gap: str,
            follow_up_queries: list[str],
    ) -> CritiqueScore:
        """
        反思审计 部分评估
        :param research_topic:
        :param summaries:
        :param is_sufficient:
        :param knowledge_gap:
        :param follow_up_queries:
        :return:
        """
        prompt = _safe_format(
            CRITIQUE_JUDGE_INSTRUCTIONS,
            research_topic=research_topic,
            summaries=summaries[:12000],
            is_sufficient=is_sufficient,
            knowledge_gap=knowledge_gap,
            follow_up_queries=json.dumps(follow_up_queries, ensure_ascii=False),
        )
        result = self._call(prompt)
        return self._coerce_score(CritiqueScore, result, "critique")

    def evaluate_citations(self, *, sources: str, report: str) -> CitationScore:
        """
        引用 部分评估
        :param sources:
        :param report:
        :return:
        """
        prompt = _safe_format(
            CITATION_JUDGE_INSTRUCTIONS,
            sources=sources[:12000],
            report=report[:12000],
        )
        result = self._call(prompt)
        return self._coerce_score(CitationScore, result, "citation")

    def evaluate_plan_query_alignment(
            self, *, plan: str, queries: list[str]
    ) -> PlanQueryAlignmentScore:
        """
        计划/查询 对齐性评估
        :param plan:
        :param queries:
        :return:
        """
        prompt = _safe_format(
            PLAN_QUERY_ALIGNMENT_JUDGE_INSTRUCTIONS,
            plan=plan[:8000],
            queries=json.dumps(queries, ensure_ascii=False, indent=2),
        )
        result = self._call(prompt)
        return self._coerce_score(PlanQueryAlignmentScore, result, "plan_query_alignment")

    def evaluate_plan_reflection(
            self, *,
            original_plan: str,
            user_feedback: str,
            new_plan: str,
            actual_behavior: str,
            expected_intent: str
    ) -> PlanReflectionScore:
        """
        计划反思/需求澄清 部分评估
        :param original_plan:
        :param user_feedback:
        :param new_plan:
        :param actual_behavior:
        :param expected_intent:
        :return:
        """
        prompt = _safe_format(
            PLAN_REFLECTION_JUDGE_INSTRUCTIONS,
            original_plan=original_plan[:8000],
            user_feedback=user_feedback,
            new_plan=new_plan[:8000] if new_plan else "(未发生重新计划，系统判断用户已确认并直接继续执行)",
            actual_behavior=actual_behavior,
            expected_intent=expected_intent,
        )
        result = self._call(prompt)
        return self._coerce_score(PlanReflectionScore, result, "plan_reflection")

