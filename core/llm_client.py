"""
LLM API 集成模块 - 支持 DashScope (Qwen) 和 OpenAI-compatible 接口
"""
import os
import re
import json
import warnings
from typing import Optional

warnings.filterwarnings("ignore")

# 优先使用 DashScope
try:
    import dashscope
    from dashscope import Generation
    DASHSCOPE_AVAILABLE = True
except ImportError:
    DASHSCOPE_AVAILABLE = False

# OpenAI SDK 作为备选
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False


class LLMClient:
    """统一 LLM 客户端，支持 DashScope (Qwen) 和 OpenAI-compatible API."""

    def __init__(self, model: str = "qwen-plus", api_key: Optional[str] = None,
                 base_url: Optional[str] = None):
        self.model = model
        self.api_key = api_key or os.environ.get("DASHSCOPE_API_KEY") or os.environ.get("OPENAI_API_KEY")

        if not self.api_key:
            raise ValueError("需要设置 API Key: DASHSCOPE_API_KEY 或 OPENAI_API_KEY 环境变量")

        # 判断使用哪个客户端
        if DASHSCOPE_AVAILABLE and ("qwen" in model.lower() or base_url is None):
            self.client_type = "dashscope"
            dashscope.api_key = self.api_key
        elif OPENAI_AVAILABLE:
            self.client_type = "openai"
            self.openai_client = OpenAI(
                api_key=self.api_key,
                base_url=base_url or "https://api.openai.com/v1",
            )
        else:
            raise ImportError("请安装 dashscope 或 openai 库")

    def chat(self, messages: list[dict], temperature: float = 0.3,
             max_retries: int = 3) -> str:
        """
        发送对话请求，返回纯文本内容。
        messages: [{"role": "system"|"user"|"assistant", "content": "..."}]
        """
        last_error = None

        for attempt in range(max_retries):
            try:
                if self.client_type == "dashscope":
                    return self._chat_dashscope(messages, temperature)
                else:
                    return self._chat_openai(messages, temperature)
            except Exception as e:
                last_error = e
                if attempt < max_retries - 1:
                    import time
                    time.sleep(2 ** attempt)

        raise RuntimeError(f"LLM 调用失败（{max_retries} 次尝试）: {last_error}")

    def _chat_dashscope(self, messages: list[dict], temperature: float) -> str:
        """DashScope API 调用."""
        response = Generation.call(
            model=self.model,
            messages=messages,
            temperature=temperature,
            result_format="message",
        )

        if response.status_code != 200:
            raise RuntimeError(f"DashScope API 错误: {response.code} - {response.message}")

        return response.output.choices[0].message.content

    def _chat_openai(self, messages: list[dict], temperature: float) -> str:
        """OpenAI-compatible API 调用."""
        response = self.openai_client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
        )
        return response.choices[0].message.content

    def extract_json(self, text: str) -> dict:
        """从 LLM 输出中提取 JSON（支持多种格式）。"""
        # 尝试从 ```json ``` 代码块中提取
        patterns = [
            r'```json\s*(.*?)\s*```',
            r'```\s*(.*?)\s*```',
            r'\{.*\}',
        ]

        for pattern in patterns:
            matches = re.findall(pattern, text, re.DOTALL)
            if matches:
                # 找到最长的匹配（通常是完整 JSON）
                candidate = max(matches, key=len)
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    continue

        # 尝试全局 JSON 解析
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            raise ValueError(f"无法从 LLM 输出中解析 JSON:\n{text[:500]}")

    def extract_code(self, text: str) -> str:
        """从 LLM 输出中提取 Python 代码。"""
        patterns = [
            r'```python\s*(.*?)\s*```',
            r'```\s*(.*?)\s*```',
        ]

        for pattern in patterns:
            matches = re.findall(pattern, text, re.DOTALL)
            if matches:
                return max(matches, key=len).strip()

        # 如果没有代码块，假设整个输出都是代码
        if text.startswith("import ") or text.startswith("import\n"):
            return text.strip()

        raise ValueError(f"无法从 LLM 输出中提取 Python 代码:\n{text[:500]}")
