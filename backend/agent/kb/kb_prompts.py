
EXTRACTION_INSTRUCTIONS = """# 任务说明
你是一个知识提取专家。从给定的搜索摘要中提取出离散的、可验证的事实陈述。

# Instruction
1. 每条 fact 必须是一个独立的、可验证的陈述（一句话），避免复合句
2. 每条 fact 标注来源 URL（从摘要中的 [来源名](url) 格式提取）
3. 每条 fact 标注 confidence（0.0-1.0）：
   - 0.9-1.0：摘要明确引用具体数据/事件
   - 0.7-0.8：摘要中有较明确的表述
   - 0.5-0.6：摘要中隐含但未直接说明
4. 标注每条 fact 的 category（事实时效性类别）：
   - market_data: 市场份额、价格、排名、增长率、营收数据
   - product_info: 产品功能、规格、版本、发布信息
   - strategy: 公司战略、投资方向、合作、收购
   - technology: 技术原理、架构定义、标准、协议
   - historical: 历史事件、里程碑、已发生的事实
5. 不要提取过于泛泛的陈述（如"这是一个重要市场"）
6. 每条 fact 控制在 80 字以内
7. 最多提取 10 条 fact

# 输出格式
```json
[
  {
    "fact": "2025年Q1全球AI编程助手市场规模达到15亿美元",
    "source_url": "https://xxxx.com/xxxx",
    "confidence": 0.9,
    "category": "market_data"
  },
  {
    "fact": "GitHub Copilot 占据AI编程助手市场约35%的份额",
    "source_url": "https://xxxx.com/xxxx",
    "confidence": 0.8,
    "category": "market_data"
  }
]
```

# 研究主题（用于上下文理解）
{research_topic}

# 搜索摘要
{summary}

# 输出"""