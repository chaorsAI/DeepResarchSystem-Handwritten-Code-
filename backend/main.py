"""DeepResearch 命令行 demo

默认走主图完整流程：计划生成 → HITL 人工确认 → 研究子图 → 写作子图。

用法:
    # 完整流程（默认），生成计划后暂停，等待你在终端输入 confirm/reject/调整建议
    uv run python backend/main.py

    # 指定研究主题与循环次数
    uv run python backend/main.py --topic "2026年全球AI芯片市场趋势" --max-loops 3

    # 快速调试路径：跳过主图 HITL，直连研究/写作子图
    uv run python backend/main.py --topic "2026年全球AI芯片市场趋势" --max-loops 3 --fast
"""

from __future__ import annotations

import sys
import pathlib
from typing import Any

# 让 `backend.agent.*` 这类绝对路径导入在直接运行脚本时也能被解析
# 否则 Python 只把 `backend/` 加入 sys.path，无法找到 `backend` 包本身
_PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from langchain_core.messages import HumanMessage
from loguru import logger

from backend.agent.configuration import Configuration
from backend.agent.sub_graph import research_agent_graph, writer_agent_graph


# ── 辅助函数 ──────────────────────────────────────────────────────────
def _build_initial_state(topic: str, max_loops: int) -> dict[str, Any]:
    """构造子图入口所需的最小 OverallState 片段。

    Args:
        topic: 用户研究主题
        max_loops: 研究循环上限

    Returns:
        OverallState 子集，包含 messages、plan、循环控制字段
    """
    return {
        "messages": [HumanMessage(content=topic)],
        # 直接将用户主题作为已确认的研究计划，跳过主图 HITL 计划确认环节
        "plan": f"针对以下研究主题进行多轮搜索与综合分析：{topic}",
        "initial_search_query_count": 3,
        "max_research_loops": max_loops,
        "research_loop_count": 0,
        "number_of_ran_queries": 0,
    }


def _run_research(topic: str, max_loops: int) -> dict[str, Any]:
    """运行 ResearchAgent 子图，返回研究产物。

    Args:
        topic: 研究主题
        max_loops: 最大研究循环次数

    Returns:
        包含 web_search_result、sources_gathered、search_query 的 OverallState 片段
    """
    logger.info(f"[Demo] ResearchAgent 启动，主题: {topic}，max_loops={max_loops}")
    config = {"configurable": {"thread_id": "demo-research"}}
    result = research_agent_graph.invoke(_build_initial_state(topic, max_loops), config=config)

    logger.info(
        f"[Demo] ResearchAgent 完成，"
        f"收集 {len(result.get('web_search_result', []))} 条搜索摘要，"
        f"{len(result.get('sources_gathered', []))} 个来源"
    )
    return result


def _run_hitl(topic: str, max_loops: int) -> tuple[str, list]:
    """以 HITL 交互模式运行主图：生成计划 → 用户确认 → 研究与写作。

    使用 LangGraph 官方 interrupt 机制：首次 invoke 在计划确认节点暂停，
    终端打印计划并等待用户输入，Command(resume=...) 恢复执行。
    checkpointer 使用 MemorySaver（单进程内存即可），无需外部 Redis。

    Args:
        topic: 研究主题
        max_loops: 最大研究循环次数

    Returns:
        (最终报告文本, 引用来源列表)
    """
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.types import Command

    from backend.agent.graph import builder as main_builder

    hitl_graph = main_builder.compile(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "demo-hitl"}}

    logger.info(f"[Demo][HITL] 首次调用，主题: {topic}，max_loops={max_loops}")
    result = hitl_graph.invoke(
        {
            "messages": [HumanMessage(content=topic)],
            "initial_search_query_count": 3,
            "max_research_loops": max_loops,
            "research_loop_count": 0,
            "number_of_ran_queries": 0,
        },
        config=config,
    )

    # 循环处理 interrupt：打印计划 → 等待用户输入 → 恢复执行
    # 用户可能连续多轮调整计划，直至 confirm 才进入研究阶段
    while isinstance(result, dict) and result.get("__interrupt__"):
        payload = result["__interrupt__"][0].value
        print("\n" + "-" * 60)
        print("🧭 研究计划（HITL 确认）")
        print("-" * 60)
        print(payload.get("current_plan", ""))
        print("-" * 60)
        user_input = input(
            "请输入 confirm 确认 / reject 拒绝 / 或直接描述调整建议: "
        ).strip()
        result = hitl_graph.invoke(Command(resume=user_input), config=config)

    report = result.get("report_draft") or ""
    if not report:
        final_messages = result.get("messages", [])
        report = final_messages[-1].content if final_messages else ""
    sources = result.get("sources_gathered", [])
    logger.info(
        f"[Demo][HITL] 完成，报告长度: {len(report)} 字，来源: {len(sources)} 个"
    )
    return report, sources


def _run_writer(research_state: dict[str, Any]) -> str:
    """运行 WriterAgent 子图，返回最终研究报告。

    Args:
        research_state: ResearchAgent 的输出状态

    Returns:
        润色完成的研究报告文本
    """
    logger.info("[Demo] WriterAgent 启动")
    # 复用 research 的状态作为 writer 的输入，避免重新构造
    writer_input = {
        "messages": research_state["messages"],
        "web_search_result": research_state.get("web_search_result", []),
        "sources_gathered": research_state.get("sources_gathered", []),
        "plan": research_state.get("plan", ""),
    }
    config = {"configurable": {"thread_id": "demo-writer"}}
    result = writer_agent_graph.invoke(writer_input, config=config)

    final_messages = result.get("messages", [])
    if not final_messages:
        logger.warning("[Demo] WriterAgent 未输出最终消息")
        return ""

    report = final_messages[-1].content
    logger.info(f"[Demo] WriterAgent 完成，报告长度: {len(report)} 字")
    return report


def _parse_args() -> tuple[str, int, bool]:
    """解析命令行参数。

    Returns:
        (topic, max_loops, is_fast_mode) 三元组
    """
    import argparse

    parser = argparse.ArgumentParser(description="DeepResearch 多智能体 CLI demo")
    parser.add_argument(
        "--topic",
        default="2026年全球AI芯片市场趋势",
        help="研究主题，默认为示例主题",
    )
    parser.add_argument(
        "--max-loops",
        type=int,
        default=3,
        help="最大研究循环次数，默认 3",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="快速调试模式：跳过主图 HITL 计划确认，直连研究/写作子图",
    )
    args = parser.parse_args()
    return args.topic, args.max_loops, args.fast


def main() -> None:
    """demo 主入口：默认走主图完整流程（含 HITL 计划确认），--fast 走调试快速路径"""
    topic, max_loops, is_fast_mode = _parse_args()
    mode = "快速调试" if is_fast_mode else "完整流程（HITL）"
    logger.info(f"[Demo] 开始运行，主题: {topic}，模式: {mode}")

    # 预热配置，验证 .env 已正确加载
    _ = Configuration.runnable_config(None)

    if is_fast_mode:
        research_state = _run_research(topic, max_loops)
        report = _run_writer(research_state)
        sources = research_state.get("sources_gathered", [])
    else:
        report, sources = _run_hitl(topic, max_loops)

    # 终端输出分隔线 + 报告正文
    print("\n" + "=" * 60)
    print("📋 最终研究报告")
    print("=" * 60)
    print(report)
    print("=" * 60)
    print(f"📚 引用来源: {len(sources)} 个")
    print("=" * 60)


if __name__ == "__main__":
    main()
