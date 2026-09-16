# graph.py    Langgraph 图核心定义-主智能体定义

"""DeepResearch多智能体
由三个子智能体组成：
1. 计划阶段（主图，包含人机交互）
2. 研究智能体（子图）— 查询 → 搜索 → 评估循环
3. 写作智能体（子图）— 提纲 → 草稿 → 引用和润色
原有的单体图重构，每个阶段都成为一个自包含、可独立测试的子图。
"""

from backend.agent.constant import *
from backend.agent.state import *
from backend.agent.configuration import *
from backend.agent.prompts import (
    answer_instructions,
    plan_instructions
)
from backend.agent.utils import (
    get_current_date,
    get_research_topic
)
from backend.agent.agent import Agent
from backend.agent.jsonUtils import *
from backend.agent.sub_graph import (
    research_agent_graph,
    writer_agent_graph
)

import os
from loguru import logger
from IPython.display import Image, display

from langgraph.graph import StateGraph, START, END
from langchain_core.runnables import RunnableConfig
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Send, interrupt

######---Agent 图定义 ---######
# ---节点事件定义
def generate_plan(state: OverallState, config: RunnableConfig) -> OverallState:
    """
    生成研究计划的节点

    基于用户的问题和需求，使用LLM生成一个详细的研究计划。

    Args:
        state: 包含用户问题的当前图状态
        config: 可运行配置，包括LLM提供商设置

    Returns:
        包含计划状态更新的字典，包括plan和plan_status键
    """

    logger.info("[Plan] 正在生成计划...")
    if state.get("plan_status", "unconfirmed") != "unconfirmed":
        return {}

    configurable = Configuration.from_runnable_config(config)
    agent = Agent(model_id=configurable.query_generator_model)
    agent.set_step_prompt(plan_instructions)

    # 历史计划与用户反馈（重规划时由 search_replan 写入 plan_messages），供重新生成时参考
    plan_history = [msg.content for msg in (state.get("plan_messages") or [])]
    research_topic = get_research_topic(state["messages"])
    if plan_history:
        research_topic = f"{research_topic}\n\n历史计划与用户反馈：\n" + "\n".join(plan_history)

    response = agent.step(
        current_date=get_current_date(),
        research_topic=research_topic,
        research_proposal=state.get("plan", "")
    )
    response = JsonUtils.extract_pattern(response, pattern="markdown")
    logger.info(state)
    logger.info(response)

    return {"messages": [AIMessage(content=response)],
            "plan": response,
            "plan_status": "unconfirmed",
            "plan_messages": [AIMessage(content=response)]}

def evaluate_plan(state: OverallState, config: RunnableConfig) -> ReflectionState:
    """
    评估研究计划，条件路由到下一节点。

    路由规则（代码级硬约束，不依赖关键词匹配/LLM 意图识别）：
    - plan_status 为 unconfirmed → 前往计划确认节点（interrupt 等待用户反馈）
    - plan 为空 → 前往重规划节点
    - 其余（计划已确认）→ 进入研究子图

    Args:
        state: 包含计划信息的当前图状态
        config: 可运行配置

    Returns:
        字符串字面量，指示下一个要访问的节点
    """
    plan = state.get("plan", None)
    if state.get("plan_status", "unconfirmed") == "unconfirmed":
        logger.info("等待用户确认...")
        return AWAITING_PLAN_CONFIRMATION

    if not plan:
        logger.info("没有计划需要评估。")
        return SEARCH_REPLAN

    logger.info("计划已确认，进入研究子图。")
    return RESEARCH_AGENT_NODE

def final_answer(state: OverallState, config: RunnableConfig):
    """
    创建结构良好的研究报告，包含适当的引用。
    :param state: 当前状态
    :param config: 运行配置
    :return:包含状态更新的字典，包括running_summary键，包含格式化的最终摘要和源
    """

    logger.info("最终答案准备生成........")
    configurable = Configuration.from_runnable_config(config)
    reasoning_model = state.get("reasoning_model") or configurable.answer_model
    logger.info(f"final_answer最终答案节点模型：{reasoning_model}")

    # 格式化提示
    agent = Agent(model_id=reasoning_model)
    agent.set_step_prompt(answer_instructions)
    content = agent.step(
        current_date=get_current_date(),
        research_topic=get_research_topic(state["messages"]),
        summaries="\n---\n\n".join(state["web_search_result"]),
        research_proposal=state.get("plan", "")
    )

    # 用原始URL替换短URL，并将所有使用的URL添加到sources_gathered
    unique_sources = []
    for source in state["sources_gathered"]:
        if source["short_url"] in content:
            content = content.replace(
                source["short_url"], source["value"]
            )
            unique_sources.append(source)

    logger.info(f"最终确定答案：{content}")
    return {
        "messages": [AIMessage(content=content)],
        "sources_gathered": unique_sources,
    }

# ---条件边事件
def send_to_web_search(state: QueryGenerationState):
    """
    为每个搜索查询生成n个网络研究节点，实现并行搜索。

    Args:
        state: 包含搜索查询的查询生成状态

    Returns:
        发送到web_search节点的消息列表
    """
    logger.info(f"准备发送请求给网络搜索节点......")
    return [
        Send(WEB_SEARCH_NODE, {"search_query": search_query, "id": int(idx)})
        for idx, search_query in enumerate(state["search_query"])
    ]

def route_evaluate(state: OverallState, config: RunnableConfig) -> OverallState:
    """
    确定 critique 后下一步的路由函数

    通过决定是否继续收集信息状态"is_sufficient"或基于配置的最大research循环次数来最终确定摘要，
    从而控制research循环。
    :param state: 当前图状态
    :param config: 运行配置
    :return: 全量状态，指示下一个要访问的节点（"web_research"或"finalize_summary"）
    """

    logger.info("准备评估当前研究......")
    configurable = Configuration.from_runnable_config(config)
    max_research_loops = (
        state.get("max_research_loops")
        if state.get("max_research_loops") is not None
        else configurable.max_research_loops
    )

    logger.info(state)
    logger.info(f"最大研究循环数: {max_research_loops}")
    logger.info(f"当前已研究次数: {state['research_loop_count']}")
    if state["is_sufficient"] or state["research_loop_count"] >= max_research_loops:
        return FINAL_ANSWER_NODE
    else:
        return [
            Send(
                WEB_SEARCH_NODE,
                {
                    "search_query": follow_up_query,
                    "id": state["number_of_ran_queries"] + int(idx),
                },
            )
            for idx, follow_up_query in enumerate(state["follow_up_queries"])
        ]


# ---图构建
builder = StateGraph(OverallState, context_schema=Configuration)

# 图节点
builder.add_node(GENERATE_PLAN_NODE, generate_plan)

# 人类干预：Human-in-the-loop
# 采用 LangGraph 官方 interrupt 机制：执行到此处暂停并持久化状态，
# 用户通过 Command(resume=...) 恢复，返回值即用户输入，写入 user_feedback
def awaiting_plan_confirmation(state: OverallState):
    """
    计划确认节点：中断执行等待用户反馈。

    interrupt 的入参透传给调用方（CLI/前端）渲染确认界面，
    Command(resume=...) 的值作为用户反馈返回。

    Args:
        state: 包含计划信息的当前图状态

    Returns:
        包含 user_feedback 的状态更新
    """
    feedback = interrupt({
        "type": "plan_confirm",
        "current_plan": state.get("plan", ""),
        "prompt": "请确认当前执行计划：输入 confirm 继续；输入 reject 或直接描述调整建议，将重新生成计划",
    })
    return {"user_feedback": feedback}

# 重规划节点：消化用户反馈，决定确认继续还是重新生成计划
def search_replan(state: OverallState):
    """
    基于用户真实反馈决策（代码级硬约束：仅 resume 值为 confirm 才继续）。

    - confirm → 计划标记为已确认，下游 evaluate_plan 直接路由到研究子图
    - 其他（reject 或调整建议文本）→ 清空旧计划，反馈写入 plan_messages，
      触发 generate_plan 吸收反馈重新生成

    Args:
        state: 包含 user_feedback 的当前图状态

    Returns:
        计划状态更新字典
    """
    feedback = str(state.get("user_feedback", "")).strip()
    if feedback == "confirm":
        logger.info("用户已确认计划。")
        return {"plan_status": "confirmed"}

    logger.info(f"用户反馈调整计划: {feedback[:80]}")
    return {
        "plan": "",
        "plan_status": "unconfirmed",
        "plan_messages": [HumanMessage(content=f"用户对计划的反馈：{feedback}")],
    }

builder.add_node(AWAITING_PLAN_CONFIRMATION, awaiting_plan_confirmation)
builder.add_node(SEARCH_REPLAN, search_replan)

# 子图节点
builder.add_node(RESEARCH_AGENT_NODE, research_agent_graph)
builder.add_node(WRITER_AGENT_NODE, writer_agent_graph)

# 边定义
builder.add_edge(START, GENERATE_PLAN_NODE)
# 条件边：人类干预是否认可研究计划
builder.add_conditional_edges(GENERATE_PLAN_NODE, evaluate_plan, [RESEARCH_AGENT_NODE, SEARCH_REPLAN, AWAITING_PLAN_CONFIRMATION])
# 计划确认节点统一转入重规划节点：由 search_replan 消化 user_feedback 后决定确认继续或重新生成
builder.add_edge(AWAITING_PLAN_CONFIRMATION, SEARCH_REPLAN)
# 重新生成计划
builder.add_edge(SEARCH_REPLAN, GENERATE_PLAN_NODE)
# 子话题并行搜索
builder.add_edge(RESEARCH_AGENT_NODE, WRITER_AGENT_NODE)
builder.add_edge(WRITER_AGENT_NODE, END)

# 图编译
graph = builder.compile(name=DEEP_RESEARCH_AGENT)

# 使用基于 __file__ 的绝对路径，避免依赖当前工作目录
_GRAPH_IMAGES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "graph_images")
os.makedirs(_GRAPH_IMAGES_DIR, exist_ok=True)
display(Image(graph.get_graph().draw_mermaid_png(output_file_path=os.path.join(_GRAPH_IMAGES_DIR, "MAS_plan.png"))))