# DeepResearchSystem

基于 LangGraph 的 Agentic RAG（Retrieval-Augmented Generation）系统，旨在实现从“研究主题”到“结构化研究报告”的全自动生成。

## ✨ 核心特性

- **多智能体架构**：系统由一个主图（编排调度）和两个子图（Research & Writer）组成，模块间解耦且可独立测试。
- **结构化需求澄清**：通过多轮对话引导，将用户的模糊需求转化为定义清晰、范围明确、可执行的“研究计划”。
- **Human-in-the-loop (HITL)**：在研究启动前，用户可对生成的“研究计划”进行确认或反馈修改。
- **并行检索与反思**：支持多查询并发搜索；内置反思（Critique）机制，动态评估信息充分性，循环迭代直至收集到足够信息。
- **智能报告撰写**：采用“提纲 -> 草稿 -> 审稿 -> 润色”的迭代写作流程，确保报告结构清晰、内容详实且经过自检。
- **事实记忆**：内置知识库（Milvus），自动存储检索到的事实，支持跨会话复用，有效避免重复搜索。

## 🏗️ 架构概览

```mermaid
flowchart TD
    S([START]) --> GP[generate_plan<br/>生成研究计划]
    GP --> EP{evaluate_plan<br/>计划评估}
    EP -->|用户确认| RAN[research_agent_node<br/>进入研究子图]
    EP -->|用户修改| SR[search_replan<br/>重新规划]
    EP -->|等待确认| APC[awaiting_confirmation<br/>等待人工确认]
    SR --> GP
    APC -.-> EP
    RAN --> WAN[writer_agent_node<br/>进入写作子图]
    WAN --> E([END])

    subgraph Research Agent Subgraph
        GS[generate_queries<br/>生成搜索查询]
        WS[web_search<br/>并行搜索]
        CR[critique<br/>反思评估]
        GS -- "fan-out" --> WS
        WS --> CR
        CR -- "信息不足" --> WS
        CR -- "信息充足" --> END_Research([End])
    end
    
    subgraph Writer Agent Subgraph
        OL[outline_node<br/>生成大纲]
        DR[draft_node<br/>撰写草稿]
        RV[review_node<br/>审稿反馈]
        PL[polish_node<br/>润色终稿]
        OL --> DR
        DR --> RV
        RV -- "未就绪" --> DR
        RV -- "就绪/达上限" --> PL
        PL --> END_Writer([End])
    end
```

## 🚀 快速开始

### 环境要求

- **Python**: 3.11+
- **包管理器**: [uv](https://docs.astral.sh/uv/)
- **LLM 服务**: 兼容 OpenAI API 的大语言模型服务

### 安装依赖

```bash
# 1. 克隆仓库
git clone <repository-url>
cd DeepResarchSystem

# 2. 安装依赖
uv sync
```

### 配置环境变量

复制 `env.example` 为 `.env`，并填入必要的 API 密钥：

```bash
cp env.example .env
```

需要配置的关键变量：
- `LLM_API_KEY`: **必填**。大语言模型的 API Key。
- `LLM_BASE_URL`: **必填**。大语言模型服务的 API 端点。
- `MCP_APP_ID`: **可选**。如果使用阿里百炼 MCP WebSearch 服务。

### 运行评估（推荐）

项目内置了一套评估框架，可以快速验证系统是否正常工作。

```bash
# 运行端到端评估（默认测试用例）
python -m eval.run_eval --mode e2e

# 针对单个主题进行快速测试
python -m eval.run_eval --mode e2e --topic "你的研究主题，例如：2025年全球AI芯片市场趋势"
```

### 代码调用示例

您也可以直接通过 Python 代码调用主图：

```python
from langchain_core.messages import HumanMessage
from backend.agent.graph import graph

# 定义研究主题
research_topic = "2025年全球AI芯片市场趋势"

# 首次调用：生成研究计划并等待用户确认
# （注：当前实现支持手动确认和硬编码关键词确认）
initial_input = {"messages": [HumanMessage(content=research_topic)]}

# 模拟用户确认计划
# （在实际应用中，此处应接入前端的确认交互）
confirmed_input = {"messages": [HumanMessage(content="需求确认")]}

# 执行完整流程
# 为了保持会话状态，需要提供一个唯一的 thread_id
config = {"configurable": {"thread_id": "unique-session-id"}}

# 注意：当前 HITL 机制依赖 Redis checkpointer 来保持状态。
# 确保 .env 中配置了有效的 Redis URL，或者后续在 langgraph.json 中配置。
# graph.invoke(initial_input, config=config)
# graph.invoke(confirmed_input, config=config)

# 如果想直接跳过 HITL，可以修改主图逻辑或使用评估框架
```

## 📂 项目结构

```
DeepResarchSystem/
├── backend/
│   └── agent/
│       ├── agent.py                 # Agent 类体系实现
│       ├── graph.py                 # 主图定义 (Main Graph)
│       ├── state.py                 # 状态管理 (State Definition)
│       ├── prompts.py               # 所有 Prompt 模板
│       ├── configuration.py         # 配置管理
│       ├── tools_and_schemas.py     # 工具和 Schema 定义
│       ├── sub_graph/               # 子图
│       │   ├── reasearch_graph.py   # 研究子图 (Research Agent)
│       │   └── writer_graph.py      # 写作子图 (Writer Agent)
│       └── kb/                      # 知识库模块
│           └── ...
├── eval/                            # 评估框架
│   └── ...
├── pyproject.toml
└── README.md
```

## 📚 文档

- [设计规范 (DEV_SPEC.md)](./DEV_SPEC.md)：详细的架构设计、数据流和任务迭代计划。
- [工程规范 (CONTRIBUTING.md)](./CONTRIBUTING.md)：开发约定、代码风格和协作流程。
- [评估框架说明 (eval/ReadMe.md)](./eval/ReadMe.md)：评估维度、方法和报告解读。
