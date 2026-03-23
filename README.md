# NL2GemPy - Natural Language to GemPy Geological Modeling

自然语言 + CSV 数据 → 自动生成 GemPy 三维地质模型

## 环境要求

- Python 3.10+
- Gemini-Pro API (via DashScope) 或 OpenAI-compatible API
- GemPy 2.x

## 安装

```bash
pip install -r requirements.txt
```

## 快速开始

```bash
export DASHSCOPE_API_KEY="your-api-key"
python app.py
```

访问 http://localhost:7860

## 项目结构

```
nl2gempy/
├── app.py                 # Gradio Web UI 入口
├── core/
│   ├── csv_parser.py      # CSV 解析（contact + orientation）
│   ├── geo_parser.py      # NL → 中间 JSON（LLM 调用）
│   ├── code_generator.py  # JSON → GemPy 代码（LLM 调用）
│   ├── executor.py        # 代码执行 + 错误重试
│   └── prompts.py         # Prompt 模板
├── examples/              # few-shot 示例
└── requirements.txt
```
