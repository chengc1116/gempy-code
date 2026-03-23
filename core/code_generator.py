"""
GemPy 代码生成模块 - Geological JSON → Python Code
"""
import pandas as pd
from pathlib import Path
from core.llm_client import LLMClient
from core.prompts import build_code_generator_prompt


def generate_gempy_code(
    geo_json: dict,
    csv_data: dict,
    llm_client: LLMClient
) -> str:
    """
    从地质关系 JSON 生成可执行的 GemPy Python 代码。

    Args:
        geo_json: 地质关系 JSON（由 geo_parser 生成）
        csv_data: CSV 解析数据（由 csv_parser 生成）
        llm_client: LLM 客户端实例

    Returns:
        完整的 Python 代码字符串
    """
    # 生成 CSV 片段用于 prompt（限制行数避免 token 过多）
    contact_df = pd.DataFrame(csv_data['contacts'])
    orientation_df = pd.DataFrame(csv_data['orientations'])

    contact_snippet = contact_df.head(20).to_string(index=False)
    orientation_snippet = orientation_df.head(20).to_string(index=False)

    # 导入 csv_parser 中的摘要函数
    from core.csv_parser import csvs_to_summary
    csv_summary = csvs_to_summary(csv_data)

    prompt = build_code_generator_prompt(
        geo_json,
        csv_summary,
        contact_snippet,
        orientation_snippet
    )

    raw_output = llm_client.chat(prompt, temperature=0.2)
    code = llm_client.extract_code(raw_output)

    return code
