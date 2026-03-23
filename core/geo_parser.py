"""
地质解析模块 - NL → Geological JSON
"""
import json
from core.llm_client import LLMClient
from core.prompts import build_geo_parser_prompt


def parse_geological_relations(
    nl_text: str,
    csv_summary: str,
    llm_client: LLMClient
) -> dict:
    """
    将自然语言 + CSV 摘要解析为地质关系 JSON。

    Args:
        nl_text: 用户自然语言描述
        csv_summary: CSV 数据摘要（由 csv_parser 生成）
        llm_client: LLM 客户端实例

    Returns:
        结构化地质关系字典
    """
    prompt = build_geo_parser_prompt(nl_text, csv_summary)
    raw_output = llm_client.chat(prompt, temperature=0.2)

    geo_json = llm_client.extract_json(raw_output)

    # 验证必需字段
    required = ["surfaces", "stacks", "extent", "resolution"]
    for field in required:
        if field not in geo_json:
            raise ValueError(f"LLM 输出 JSON 缺少必需字段: {field}")

    return geo_json
