#reasearch_graph.py    ResearchAgent 子图
"""
封装了核心研究循环：

1. generate_queries — 将主题分解为搜索查询

2. web_search（并行扇出）— 搜索并汇总每个查询

3. critique — 评估信息是否充分；如有必要，则循环返回步骤 (1)

当评估认为信息充分或达到 max_research_loops 时，循环终止。
"""

from __future__ import annotations
import json
from dotenv import load_dotenv
import asyncio
import time

from loguru import logger
from IPython.display import Image, display

from backend.agent.agent import Agent, JsonAgent, WebSearchAgent
from backend.agent.configuration import Configuration
from backend.agent.jsonUtils import JsonUtils
from backend.agent.prompts import (
    query_writer_instructions,
    reflection_instructions,
    web_searcher_instructions,
)
from backend.agent.utils import (
    get_current_date
)
from backend.agent.state import OverallState, QueryGenerationState, WebSearchState, ReflectionState
from backend.agent.tools_and_schemas import Reflection, SearchQueryList
from backend.agent.utils import get_research_topic, resolve_urls
from backend.agent.constant import *
from backend.agent.kb import FactStore, FactExtractor
from backend.agent.kb.lifecycle import (
    FRESHNESS_MAX_AGE,
    KBLifecycleMode,
    get_mode,
    should_decay,
    should_filter,
    should_tag,
    should_warn,
)
from backend.agent.exceptions import (
    KBConnectionError,
    KBEmbeddingError,
    KBEmbeddingFatalError,
    KBConfigError,
    is_transient,
    is_permanent,
)

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send


# ── KB 单例（延迟初始化，在代理运行之间共享） ──────────────
_kb_store: FactStore | None = None
_kb_extractor: FactExtractor | None = None

_GENERATE_QUERIES = "generate_queries"
_WEB_SEARCH = "web_search"
_CRITIQUE = "critique"

def _get_kb_extractor() -> FactExtractor:
    """
    获取 KB 事实生成器
    :return:
    """
    global _kb_extractor
    if _kb_extractor is None:
        _kb_extractor = FactExtractor()
    return _kb_extractor

def _get_kb_store() -> FactStore | None:
    """
    获取 KB 事实存储器
    :return:
    """
    global _kb_store
    if _kb_store is None:
        try:
            _kb_store = FactStore()
            logger.info("[KB] FactStor 连接到 Milvus")
        except (KBConnectionError, KBConfigError) as exc:
            logger.warning(f"[KB] FactStore 初始化失败（KB 不可用，将静默降级）: {exc}")
            _kb_store = False  # type: ignore — sentinel
        except Exception as exc:
            logger.warning(f"[KB] FactStore 初始化失败（未知错误，将静默降级）: {exc}")
            _kb_store = False  # type: ignore — sentinel
    return _kb_store if _kb_store is not False else None


def _generate_search(state : OverallState, config : RunnableConfig) -> QueryGenerationState :
    """
    基于用户 的自然语言请求，拆解出搜索关键字
    使用LLM为用户的问题创建优化的网络搜索查询，用于网络研究。
    :param state:
    :param config:
    :return:

    核心流程：
    1. 配置传入
    2. 大模型拆解：提示词构造、大模型通信、格式化输出
    3. 结果传递
    """

    logger.info(f"LangGraph节点开始运行.....，配置：[{config}]")
    configuration = Configuration.runnable_config(config)
    if state.get("initial_search_query_count") is None:
        state["initial_search_query_count"] = configuration.number_of_initial_queries

    # ── KB/知识库检索 ──────────────────────────────────────────────
    known_facts_text = ""
    try:
        store = _get_kb_store()
        if store:
            mode = get_mode()
            topic = get_research_topic(state["messages"])
            freshness = state.get("fresh_level", "medium")
            max_age = FRESHNESS_MAX_AGE.get(freshness, 30) if should_filter(mode) else None
            decay = should_decay(mode)
            use_lifecycle = mode == KBLifecycleMode.LIFECYCLE

            # 命中缓存
            hits = store.query(
                topic, top_k=20, min_confidence=0.6,
                max_age_days=max_age,
                decay=decay,
                lifecycle_mode=use_lifecycle,
            )
            if hits:
                facts_lines = []
                for h in hits:
                    line = f"- [{h['confidence']:.0%}] {h['fact']}"
                    # 添加时效性标签
                    if should_tag(mode):
                        age_days = h.get("age_days", (time.time() - h["created_at"]) / 86400)
                        age_tag = (
                            "🕐 刚刚" if age_days < 1 else
                            f"{age_days:.0f}天前" if age_days < 30 else
                            f"{age_days / 30:.0f}个月前"
                        )
                        line += f" ({age_tag}, 来源: {h['source_url'][:60]})"
                    else:
                        line += f" (来源: {h['source_url'][:60]})"
                    facts_lines.append(line)
                # 提示词加强处理：是否需要鼓励重新验证
                if should_warn(mode):
                    header = "\n## 📚 知识库中已有的相关事实\n"
                    footer = "\n\n⚠️ 标记较早的事实可能已过时，请优先搜索获取最新信息。"
                else:
                    header = "\n## 知识库中已有的相关事实（请勿重复搜索这些内容）\n"
                    footer = ""
                known_facts_text = header + "\n".join(facts_lines) + footer
                logger.info(f"[KB] 检索到 {len(hits)} 个facts 用作查询生成上下文")
    except (KBConnectionError, KBEmbeddingError) as exc:
        logger.warning(f"[KB] retrieval skipped（瞬时错误，下次可能恢复）: {exc}")
    except (KBConfigError, KBEmbeddingFatalError) as exc:
        logger.error(f"[KB] retrieval skipped（永久错误，需人工修复）: {exc}")
    except Exception as exc:
        logger.warning(f"[KB] retrieval skipped（未知错误）: {exc}")
    logger.info(f"[ResearchAgent] _generate_queries使用模型: {configuration.query_generator_model}")

    agent = JsonAgent(model_id=configuration.query_generator_model, keys=SearchQueryList)
    agent.set_step_prompt(query_writer_instructions)
    result = agent.step(
        current_date=get_current_date(),
        research_topic=get_research_topic(state["messages"]),
        number_queries=state["initial_search_query_count"],
        research_proposal=state.get("plan", ""),     # 这里加了人类确定的研究计划
        known_facts = known_facts_text      # KB 记忆传入提示词模板
    )

    # 异常处理
    if not isinstance(result, SearchQueryList):
        logger.warning(
            f"[ResearchAgent] 查询生成模型调用失败（返回类型={type(result).__name__}），"
            f"使用研究主题作为默认查询"
        )
        return {
            "search_query": [get_research_topic(state["messages"])],
            "initial_search_query_count": state["initial_search_query_count"],
        }

    logger.info(f"[ResearchAgent] 生成 {len(result.query)} 个查询: {result.query}")

    return {"search_query": result.query,
            "initial_search_query_count": state["initial_search_query_count"]}

def _fan_out_to_web_search(state: QueryGenerationState) -> list[Send]:
    """Fan-out: 每个查询调用一次 web_search。"""
    return [
        Send(WEB_SEARCH_NODE, {"search_query": q, "id": int(idx)})
        for idx, q in enumerate(state["search_query"])
    ]

def _web_search(state: WebSearchState, config: RunnableConfig) -> OverallState:
    """
    网络搜索节点
    Args:
        state: 包含搜索查询和研究循环计数的当前图状态
        config: 可运行配置，包括搜索API设置

    Returns:
        包含状态更新的字典，包括sources_gathered、research_loop_count和web_search_results
    """
    logger.info(f"开始网络搜索......")
    # 配置
    configurable = Configuration.runnable_config(config)
    web_searcher = WebSearchAgent()

    # 执行搜索                              count=10)
    # asyncio.run() 会创建一个新的事件循环，运行协程，关闭循环。
    response = asyncio.run(
        web_searcher.astep(prompt=state["search_query"],
                           count=10)
    )

    # 检查搜索结果是否为空或None
    if not response or response is None:
        logger.error(f"网络搜索返回为空: {state['search_query']}")
        return {
            "sources_gathered": [],
            "search_query": [state["search_query"]],
            "web_search_result": [f"未找到关于 '{state['search_query']}' 的搜索结果"],
        }

    # 长URL到短URL的映射：节省Token上下文长度
    # https://search.com/id/0 - 3 代替
    # 再最终报告中再替换回原始URL，保障引用准确性
    long2shorts = resolve_urls(response, state["id"])
    sources_gathered = [
        {"short_url": long2shorts[item["url"]], "value": item["url"], "label": item["title"]} for item in
        response]
    web_search_result = [
        {"snippet": item["snippet"], "title": item["title"], "url": long2shorts[item["url"]]} for item in
        response]
    web_search_result = json.dumps(web_search_result, ensure_ascii=False, indent=4)

    agent = Agent(model_id=configurable.query_generator_model)
    agent.set_step_prompt(web_searcher_instructions)
    summary = agent.step(
        query=state["search_query"],
        current_date=get_current_date(),
        web_search_result=web_search_result
    )
    # LLM 调用失败或返回空时，extract_pattern 会抛 TypeError；此处兜底用原始搜索结果
    if not summary:
        logger.warning(f"[ResearchAgent] web_searcher LLM 返回为空，使用原始搜索结果作为摘要")
        summary = web_search_result
    else:
        summary = JsonUtils.extract_pattern(summary, pattern="text")
        # extract_pattern 未匹配时返回 None，再次兜底
        if not summary:
            summary = web_search_result

    logger.info(f"搜索标题: {state['search_query']}")
    logger.debug(f"网络搜索结果: {summary}")

    # ── KB/知识库 存储 ────────────────────────────────────────────────
    try:
        store = _get_kb_store()
        if store:
            extractor = _get_kb_extractor()
            topic = get_research_topic(state.get("messages", []))
            facts = extractor.extract(summary, research_topic=topic)
            if facts:
                # 将短链接还原为真实 URL，避免 KB 中存储不可解析的过期引用
                short2long = {v: k for k, v in long2shorts.items()}
                for f in facts:
                    f["source_url"] = short2long.get(f["source_url"], f["source_url"])
                    f["research_topic"] = topic
                store.add_facts(facts)
    except (KBConnectionError, KBEmbeddingError) as exc:
        logger.warning(f"[KB] 跳过存储（瞬时错误）: {exc}")
    except (KBConfigError, KBEmbeddingFatalError) as exc:
        logger.error(f"[KB] 跳过存储（永久错误，需人工修复）: {exc}")
    except Exception as exc:
        logger.warning(f"[KB] 跳过存储（未知错误）: {exc}")

    return {
        "sources_gathered": sources_gathered,
        "search_query": [state["search_query"]],
        "web_search_result": [summary],
    }

def _critique(state: OverallState, config: RunnableConfig) -> ReflectionState:
    """
    识别知识差距并生成潜在后续查询的节点

    分析当前摘要以识别需要进一步研究的领域，并生成潜在的后续查询。
    使用结构化 输出来提取JSON格式的后续查询。

    :param state: 当前图状态
    :param config: 运行配置
    :return: 包含状态更新的字典，包括search_query键，包含生成的后续查询
    """

    logger.info(f"反思分析识别知识差距并生成潜在后续查询的节点工作......")
    configurable = Configuration.from_runnable_config(config)
    # 增加研究循环计数并获取推理模型
    state["research_loop_count"] = state.get("research_loop_count", 0) + 1
    reasoning_model = state.get("reasoning_model", configurable.reflection_model)
    logger.info(f"critique反思节点模型：{reasoning_model}")

    # 格式化输出
    agent = JsonAgent(model_id=reasoning_model, keys=Reflection)
    agent.set_step_prompt(reflection_instructions)
    result = agent.step(
        ccurrent_date=get_current_date(),
        number_queries=state["initial_search_query_count"],
        research_topic=get_research_topic(state["messages"]),
        summaries="\n\n---\n\n".join(state["web_search_result"]),
        research_proposal=state.get("plan", "")
    )

    logger.info(f"反思分析：{result}")
    return {
        "is_sufficient": result.is_sufficient,
        "knowledge_gap": result.knowledge_gap,
        "follow_up_queries": result.follow_up_queries,
        "research_loop_count": state["research_loop_count"],
        "number_of_ran_queries": len(state["search_query"]),
        "max_research_loops": state.get("max_research_loops", configurable.max_research_loops),
    }

def _route_after_critique(state: OverallState, config: RunnableConfig):
    """
    critique 完成后的执行路有
    :param state:
    :param config:
    :return:
    """

    configuration = Configuration.runnable_config(config)
    max_loops = state.get("max_research_loops") or configuration.max_research_loops
    if state["is_sufficient"] or state["research_loop_count"] >= max_loops:
        logger.info(f"[ResearchAgent] 退出循环，已执行 {state['research_loop_count']} 次")
        return END
    else:
        logger.info(f"[ResearchAgent] 继续循环 ({state['research_loop_count']}/{max_loops})")
        return [
            Send(WEB_SEARCH_NODE,
                 {"search_query":query, "id":state["number_of_ran_queries"] + int(idx)})
            for idx, query in enumerate(state["follow_up_queries"])
        ]

_builder = StateGraph(OverallState, context_schema=Configuration)

_builder.add_node(GENERATE_SEARCH_NODE, _generate_search)
_builder.add_node(WEB_SEARCH_NODE, _web_search)
_builder.add_node(CRITIQUE_NODE, _critique)

_builder.add_edge(START, GENERATE_SEARCH_NODE)
_builder.add_conditional_edges(GENERATE_SEARCH_NODE, _fan_out_to_web_search, [WEB_SEARCH_NODE])
_builder.add_edge(WEB_SEARCH_NODE, CRITIQUE_NODE)
_builder.add_conditional_edges(CRITIQUE_NODE, _route_after_critique, [WEB_SEARCH_NODE, END])

research_agent_graph = _builder.compile(name=SUB_RESEARCH_AGENT)

# display(Image(research_agent_graph.get_graph().draw_mermaid_png(output_file_path="../graph_images/ResearchAgent子图.png")))







