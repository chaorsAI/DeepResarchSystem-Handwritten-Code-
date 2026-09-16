from openai import OpenAI

import os

# LLM调用类
class OpenAICompatibleLLM:

    def __init__(self, model_id=""):
        self.model_id = model_id

    def generate_response(self, query, max_tokens: int | None = None):
        """
        调用 Openai 兼容接口获取回复。

        Args:
            query: 用户提示词
            max_tokens: 输出 token 上限；不传则使用服务端默认值。
                judge 等结构化输出场景需要显式调大，避免长 JSON 被静默截断。
        """
        client = OpenAI(
            api_key = os.getenv('LLM_API_KEY'),
            base_url = os.getenv('LLM_BASE_URL'),
        )

        request_kwargs: dict = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": query}
            ],
            "extra_body": {"enable_thinking": False},
        }
        if max_tokens is not None:
            request_kwargs["max_tokens"] = max_tokens

        response = client.chat.completions.create(**request_kwargs)
        return response.choices[0].message.content