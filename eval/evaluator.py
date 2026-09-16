# evaluator.py    Agent 评估 编排器

from __future__ import annotations

from backend.agent.graph import builder as main_builder
from eval.judger import *
from eval.hook_context import HookContext
from backend.agent import agent

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List
# infra/hook_protocol.py
from abc import ABC, abstractmethod
from contextlib import AbstractContextManager
from contextlib import ExitStack

from loguru import logger

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

# ---------- 数据类 ----------
@dataclass
class TopicCfg:
    """
    每个主题的评估运行配置。
    """
    topic: str                              # 研究主题。Agent 的入口，也是 judge 的核心
    initial_search_query_count: int = 5     # 搜索主题数量
    max_research_loops: int = 3             # 调研的最大循环次数
    user_feedback: str | None = None        # 用户反馈。用于模拟 HITL
    expected_intent: str | None = None      # 预期内容。用于模拟 HITL

@dataclass
class E2EResult:
    """
    端到端评估结果
    """
    topic: str
    report: str = ""
    sources: str = ""  # JSON 序列化的 sources_gathered
    score: E2EScore | None = None
    error: str | None = None

@dataclass
class ComponentResult:
    topic: str
    plan_score: PlanScore | None = None
    plan_query_alignment_score: PlanQueryAlignmentScore | None = None
    query_score: QueryScore | None = None
    summarization_scores: list[SummarizationScore] = field(default_factory=list)
    critique_score: CritiqueScore | None = None
    citation_score: CitationScore | None = None
    plan_reflection_score: PlanReflectionScore | None = None
    error: str | None = None

@dataclass
class EvalReport:
    """
    评估报告
    """
    timestamp: str
    e2e_results: list[E2EResult] = field(default_factory=list)
    component_results: list[ComponentResult] = field(default_factory=list)


class CaptureHook(ABC):
    """
    捕获钩子的抽象基类（接口）
    """
    @abstractmethod
    def get_context(self) -> AbstractContextManager:
        """
        返回一个上下文管理器，用于 with 语句
        """
        pass

# 具体的 WebSearchCapture 适配器
class WebSearchCapture:
    """
    业务实体：负责捕获搜索结果。
    通过 monkey-patch 注入 WebSearchAgent 的线程局部捕获容器。
    它只是一个普通的 Python 类，不依赖任何 Hook 框架。
    """

    def __init__(self):
        self.raw_results: List[Dict[str, Any]] = []

    def get_context(self) -> AbstractContextManager:
        """
        实现协议：返回一个激活 HookContext 的上下文管理器

        注意：_web_search 节点实际调用的是 WebSearchAgent.astep（异步入口），
        MCPAgent.step 从未被调用，因此 patch 目标必须是 "astep"
        """
        return HookContext(
            target=(agent.WebSearchAgent, "astep"),
            post_hook=self.post_hook_handler
        )

    def post_hook_handler(self, result: Any, args: tuple, kwargs: dict) -> Any:
        """
        符合 HookContext 约定的回调函数。
        注意：这个方法之所以叫 handler，是因为它是被动调用的。
        HookContext 约定了参数签名 (result, args, kwargs)。
        """
        # astep 定义为 astep(self, prompt, **kwargs)，但调用方使用
        # astep(prompt=..., count=...) 关键字传参，prompt 需要从 kwargs 兜底提取
        prompt = kwargs.get("prompt")
        if prompt is None and len(args) > 1:
            prompt = args[1]
        if prompt is None:
            return result

        # astep 是 async def：调用仅创建 coroutine，真正的搜索在调用方随后的
        # asyncio.run() 中执行。裸 coroutine 不支持 done callback，
        # 因此用捕获型协程包装：await 原协程 → 记录结果 → 透传返回值，
        # 对调用方完全透明（asyncio.run 拿到的仍是同一份 pages）
        if asyncio.iscoroutine(result):
            # 注意：必须先把原始协程存入独立变量再定义闭包，
            # 否则下方 result = _capturing() 重赋值后闭包自我 await
            original_coro = result

            async def _capturing():
                pages = await original_coro
                if pages is not None:
                    self.raw_results.append({
                        "query": prompt,
                        "pages": pages
                    })
                return pages
            result = _capturing()
        elif result is not None:
            # 同步返回路径（如缓存命中等潜在场景）直接捕获
            self.raw_results.append({
                "query": prompt,
                "pages": result
            })
        return result  # 必须返回 result，这是 Hook 契约的一部分

    def get_raw_pages_by_query(self, query: str) -> List[Any]:
        """
        按查询词检索捕获的原始搜索网页列表。因为一个 query 会因为 knowledge_gap 而多次搜索，所以是 list

        匹配策略依次降级：精确匹配 → 去空白归一化匹配 → 子串互含匹配。
        兼容 LLM 生成的查询词与实际发送的 prompt 之间存在微小格式差异的情况。

        Args:
            query: 搜索查询词

        Returns:
            该查询对应的 pages 列表（每次捕获一个条目，按捕获顺序排列）
        """
        if not query:
            return []

        hits = [r["pages"] for r in self.raw_results if r["query"] == query]
        if hits:
            return hits

        # 去空白归一化匹配
        normalized = "".join(str(query).split())
        hits = [
            r["pages"] for r in self.raw_results
            if "".join(str(r["query"]).split()) == normalized
        ]
        if hits:
            return hits

        return [
            r["pages"] for r in self.raw_results
            if str(query) in str(r["query"]) or str(r["query"]) in str(query)
        ]

    def get_last(self) -> Dict[str, Any] | None:
        return self.raw_results[-1] if self.raw_results else None

# ---------- 评估编排器 ----------
class Evaluator:
    """
    评估编排器
    """
    def __init__(self, judge_model_id: str | None = None):
        self.judger = Judger(model_id=judge_model_id)

    # --- 端到端 ---
    def run_e2e(self, topics: list[TopicCfg]) -> list[E2EResult]:
        """
        对每个主题运行完整的 agent 并对最终报告进行评分。
        """
        results: list[E2EResult] = []
        for i, cfg in enumerate(topics):
            logger.info(f"端到端 [{i + 1}/{len(topics)}] 主题={cfg.topic[:80]}...")
            try:
                # 调用 研究 Agent
                result = self._invoke_search_agent(cfg)
                if result.error:
                    results.append(result)
                    continue

                # 调用真正的 LLM 评估器
                result.score = self.judger.evaluate_report(
                    research_topic=cfg.topic,
                    search_sources=result.sources,
                    report=result.report,
                )
                results.append(result)
                logger.info(
                    f"  总评分={result.score.overall_score if result.score else '无'}"
                )
            except Exception as exc:
                logger.error(f"端到端评估失败 '{cfg.topic[:60]}': {exc}")
                results.append(E2EResult(topic=cfg.topic, error=str(exc)))
        return results

    # --- 组件级 ---
    def run_components(self, topics: list[TopicCfg]) -> list[ComponentResult]:
        """
        对每个主题独立评估各个 agent 节点。
        """
        results: list[ComponentResult] = []
        for i, cfg in enumerate(topics):
            logger.info(f"组件级 [{i + 1}/{len(topics)}] 主题={cfg.topic[:80]}...")
            try:
                results.append(self._eval_components(cfg))
            except Exception as exc:
                logger.error(f"组件级评估失败 '{cfg.topic[:60]}': {exc}")
                results.append(ComponentResult(topic=cfg.topic, error=str(exc)))
        return results

    def _eval_components(self, cfg: TopicCfg) -> ComponentResult:
        result = ComponentResult(topic=cfg.topic)

        # 1. 实例化业务捕获器
        capture = WebSearchCapture()

        # 2. 调用 Agent，注入钩子
        agent_result = self._invoke_search_agent_feedback(
            cfg,
            capture_hooks=[capture]  # 注入插座
        )

        plan_a = agent_result["plan_a"]
        plan_b = agent_result["plan_b"]
        actual_behavior = agent_result["actual_behavior"]
        phase2 = agent_result["phase2_state"]

        effective_plan = plan_b if plan_b else plan_a

        def _safe_judge(evaluate_call, dimension_name: str):
            """
            单维度 judge 调用隔离：一个维度失败不得炸掉整个主题评估。

            Args:
                evaluate_call: 无参可调用对象，内部执行具体维度的 judge 评分
                dimension_name: 维度名称，用于失败日志

            Returns:
                评分结果；维度异常时返回 None，其余维度继续评估
            """
            try:
                return evaluate_call()
            except Exception as exc:
                logger.warning(
                    f"[组件评估] {dimension_name} 维度评估异常，已跳过该维度: {exc}"
                )
                return None

        # --- 评估计划 ---
        if effective_plan:
            result.plan_score = _safe_judge(
                lambda: self.judger.evaluate_plan(
                    research_topic=cfg.topic,
                    plan=effective_plan,
                ),
                "plan",
            )

        # --- 评估计划反思 ---
        if cfg.user_feedback and cfg.expected_intent:
            result.plan_reflection_score = _safe_judge(
                lambda: self.judger.evaluate_plan_reflection(
                    original_plan=plan_a,
                    user_feedback=cfg.user_feedback,
                    new_plan=plan_b,
                    actual_behavior=actual_behavior,
                    expected_intent=cfg.expected_intent,
                ),
                "plan_reflection",
            )

        # --- 评估搜索查询 ---
        search_queries = phase2.get("search_query", [])
        query_list = list(search_queries) if isinstance(search_queries, list) else []

        if query_list:
            result.query_score = _safe_judge(
                lambda: self.judger.evaluate_queries(
                    research_topic=cfg.topic,
                    queries=query_list,
                    reason="（内部推理未捕获；参见计划上下文）",
                ),
                "query",
            )

            if effective_plan:
                result.plan_query_alignment_score = _safe_judge(
                    lambda: self.judger.evaluate_plan_query_alignment(
                        plan=effective_plan, queries=query_list
                    ),
                    "plan_query_alignment",
                )

        # --- 评估摘要保真度（核心改进：按 Query 关联）---
        web_search_results = phase2.get("web_search_result", [])
        summary_list = web_search_results if isinstance(web_search_results, list) else [web_search_results]

        for query_index, (query, summary) in enumerate(zip(query_list, summary_list)):
            if not query or not summary:
                continue

            # 通过业务键（Query）精确获取数据，不再依赖脆弱的索引
            raw_pages_list = capture.get_raw_pages_by_query(query)
            if not raw_pages_list:
                logger.warning(f"[组件评估] 未捕获到 query 对应的原始搜索页: {query}")
                continue

            # 通常一个 query 对应一次搜索，取首个结果
            raw_pages = raw_pages_list[0]

            score = _safe_judge(
                lambda q=query, pages=raw_pages, s=summary: self.judger.evaluate_summarization(
                    search_query=q,
                    raw_search_results=json.dumps(pages, ensure_ascii=False, indent=2),
                    summary=str(s),
                ),
                f"summarization#{query_index + 1}",
            )
            if score:
                result.summarization_scores.append(score)

        # --- 评估反思 ---
        is_sufficient = phase2.get("is_sufficient")
        if is_sufficient is not None:
            result.critique_score = _safe_judge(
                lambda: self.judger.evaluate_critique(
                    research_topic=cfg.topic,
                    summaries="\n---\n".join(str(s) for s in summary_list),
                    is_sufficient=bool(is_sufficient),
                    knowledge_gap=phase2.get("knowledge_gap", ""),
                    follow_up_queries=phase2.get("follow_up_queries", []),
                ),
                "critique",
            )

        # --- 评估引用 ---
        report = agent_result["report"]
        if report:
            sources = agent_result["sources"]
            if sources and sources != "[]":
                result.citation_score = _safe_judge(
                    lambda: self.judger.evaluate_citations(
                        sources=sources, report=report
                    ),
                    "citation",
                )

        return result


    def _invoke_search_agent(self, cfg: TopicCfg, capture_hooks: List[CaptureHook] | None = None) -> E2EResult:
        """
        运行 研究 agent。

        当设置了 *cfg.user_feedback* 时，计划确认阶段通过 LLM 意图识别路径
        进行测试；否则使用现有的自动确认行为。
        """
        try:
            result = self._invoke_search_agent_feedback(cfg, capture_hooks)
            return E2EResult(
                topic=cfg.topic,
                report=result["report"],
                sources=result["sources"],
            )
        except Exception as exc:
            logger.error(f"Agent 调用失败: {exc}")
            return E2EResult(topic=cfg.topic, error=str(exc))

    def _invoke_search_agent_feedback(
            self,
            cfg: TopicCfg,
            capture_hooks: List[CaptureHook] | None = None  # 钩子插槽
    ) -> dict:
        """调用 agent（走主图完整流程），在计划确认阶段模拟用户反馈。

        适配主图的 LangGraph interrupt 机制：
          1. 首次 invoke → generate_plan → 在确认节点 interrupt 暂停，得到 plan_a
          2. Command(resume=...) 注入用户反馈恢复执行：
             - 反馈为 confirm 类 → 计划确认，直接进入研究（direct_proceed）
             - 反馈为调整建议 → 重生成计划后再次 interrupt 暂停，得到 plan_b
          3. 再次 Command(resume="confirm") 恢复，进入研究阶段

        使用 MemorySaver checkpointer（单进程内存即可），无需外部 Redis。
        支持注入捕获钩子以拦截内部调用（如搜索）。

        返回一个包含以下键的字典：
            plan_a、plan_b、actual_behavior、report、sources、phase1_state、phase2_state
        """
        config = {
            "configurable": {
                "thread_id": f"eval-{hash(cfg.topic + (cfg.user_feedback or '')) & 0xFFFF}",
                "number_of_initial_queries": cfg.initial_search_query_count,
                "max_research_loops": cfg.max_research_loops,
            }
        }

        # 每次评估独立编译图 + 独立 checkpointer，避免跨主题状态串扰
        hitl_graph = main_builder.compile(checkpointer=MemorySaver())

        # 准备上下文栈（用于管理多个钩子）
        stack = ExitStack()

        try:
            # 如果传入了钩子，在进入主逻辑前全部激活（需覆盖整个研究阶段）
            if capture_hooks:
                for hook in capture_hooks:
                    stack.enter_context(hook.get_context())

            # ---- 阶段 1：触发计划生成，interrupt 暂停等待确认 ----
            phase1_state = hitl_graph.invoke(
                {
                    "messages": [HumanMessage(content=cfg.topic)],
                    "initial_search_query_count": cfg.initial_search_query_count,
                    "max_research_loops": cfg.max_research_loops,
                    "research_loop_count": 0,
                    "number_of_ran_queries": 0,
                },
                config=config,
            )
            plan_a = phase1_state.get("plan", "")

            # ---- 阶段 2：注入用户反馈恢复执行 ----
            # 代码级硬约束：主图仅 resume 值为 "confirm" 才继续，其余文本触发重规划
            resume_value = cfg.user_feedback if cfg.user_feedback is not None else "confirm"
            phase2_state = hitl_graph.invoke(Command(resume=resume_value), config=config)

            if phase2_state.get("__interrupt__"):
                # 反馈触发重规划：interrupt 再次暂停，plan_b 为重新生成的计划
                actual_behavior = "replan_then_proceed"
                plan_b = phase2_state.get("plan", "")
                # ---- 阶段 3：确认重规划后的新计划（恢复执行进入研究） ----
                phase2_state = hitl_graph.invoke(Command(resume="confirm"), config=config)
            else:
                plan_b = ""
                if cfg.user_feedback is None:
                    actual_behavior = "direct_proceed"
                elif str(cfg.user_feedback).strip() == "confirm":
                    actual_behavior = "direct_proceed"
                else:
                    # 反馈非 confirm 但未触发重规划（理论仅在边界情况下出现）
                    actual_behavior = "llm_proceed"
        finally:
            # 确保无论成功或异常，所有钩子都被正确关闭（Unpatch）
            stack.close()

        # 提取最终报告：优先 report_draft（polish 产物），其次最后一条长 AIMessage
        report = phase2_state.get("report_draft") or ""
        if not report:
            messages = phase2_state.get("messages", [])
            for msg in reversed(messages):
                if isinstance(msg, AIMessage) and msg.content and len(msg.content) > 200:
                    report = msg.content
                    break

        sources = json.dumps(
            phase2_state.get("sources_gathered", []),
            ensure_ascii=False,
            indent=2,
        )

        return {
            "plan_a": plan_a,
            "plan_b": plan_b,
            "actual_behavior": actual_behavior,
            "report": report,
            "sources": sources,
            "phase1_state": phase1_state,
            "phase2_state": phase2_state,
        }


# ---------- 报告格式化 ----------
def format_eval_report(report: EvalReport) -> str:
    """
    渲染一份人类可读的评估摘要。
    """
    lines = ["=" * 72, "  DeepResearch Agent 评估报告", "=" * 72, ""]

    # 端到端摘要
    if report.e2e_results:
        lines.append("--- 端到端报告得分 ---")
        lines.append("")
        scores = []
        for r in report.e2e_results:
            if r.score:
                scores.append(r.score)
                lines.append(f"  主题: {r.topic[:80]}")
                lines.append(f"    总评分: {r.score.overall_score:.1f}/5")
                lines.append(f"    事实准确性: {r.score.factual_accuracy.score}/5")
                lines.append(f"    信息覆盖度: {r.score.information_coverage.score}/5")
                lines.append(f"    逻辑结构:   {r.score.logical_structure.score}/5")
                lines.append(f"    时效性:     {r.score.timeliness.score}/5")
                lines.append(f"    引用质量:   {r.score.citation_quality.score}/5")
                lines.append(
                    f"    幻觉:       {'有' if r.score.hallucination_check.get('has_hallucinations') else '无'}"
                )
                lines.append("")
            elif r.error:
                lines.append(f"  主题: {r.topic[:80]}  错误: {r.error[:120]}")
                lines.append("")

        if scores:
            avg = sum(s.overall_score for s in scores) / len(scores)
            lines.append(f"  ** 平均总评分: {avg:.1f}/5 (n={len(scores)}) **")
            lines.append("")

    return "\n".join(lines)

# 保存报告
def save_eval_report(report: EvalReport, path: str = "eval_report.json") -> None:
    """
    将完整评估数据保存为 JSON 文件以供进一步分析。
    """

    def _serialize(obj):
        if hasattr(obj, "model_dump"):
            return obj.model_dump()
        if hasattr(obj, "__dict__"):
            return obj.__dict__
        return str(obj)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, default=_serialize, ensure_ascii=False, indent=2)
    logger.info(f"完整评估报告已保存至 {path}")