"""
NL2GemPy 端到端测试脚本
逐步验证：CSV解析 → LLM连接 → 地质解析 → 代码生成
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from core.csv_parser import read_all_csvs, csvs_to_summary
from core.llm_client import LLMClient
from core.geo_parser import parse_geological_relations
from core.code_generator import generate_gempy_code


API_KEY = None  # 从环境变量读取

def test_step(name: str, fn, *args, **kwargs):
    """执行单个测试步骤."""
    print(f"\n{'='*60}")
    print(f"  STEP: {name}")
    print('='*60)
    try:
        result = fn(*args, **kwargs)
        print(f"  ✅ 通过")
        return result
    except Exception as e:
        print(f"  ❌ 失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    print("NL2GemPy 端到端测试")

    # ── Step 1: CSV 解析 ────────────────────────────────────────────────
    contact_path = Path(__file__).parent / "test_data" / "contacts_test.csv"
    orientation_path = Path(__file__).parent / "test_data" / "orientations_test.csv"

    csv_data = test_step(
        "CSV 解析",
        lambda: read_all_csvs(contact_path, orientation_path)
    )
    if csv_data is None:
        return

    csv_summary = csvs_to_summary(csv_data)
    print(f"\n  📊 数据摘要:\n{csv_summary}")

    # ── Step 2: LLM 连接测试 ────────────────────────────────────────────
    api_key = API_KEY
    if not api_key:
        import os
        api_key = os.environ.get("DASHSCOPE_API_KEY")

    if not api_key:
        print("\n  ⚠️  跳过 LLM 测试: 未设置 DASHSCOPE_API_KEY")
        print("  请设置环境变量: $env:DASHSCOPE_API_KEY='your-key'")
        return

    llm = test_step("LLM 初始化",
        lambda: LLMClient(model="qwen-plus", api_key=api_key))

    # ── Step 3: NL → 地质 JSON ──────────────────────────────────────────
    nl_text = (
        "这是一个简单的三层地层结构。最上层是第四系砂岩，中层是新近系泥岩，"
        "底部是基底花岗岩。砂岩和泥岩为整合接触关系，泥岩与花岗岩为侵蚀接触。"
    )

    geo_json = test_step(
        "NL → 地质关系 JSON 解析",
        lambda: parse_geological_relations(nl_text, csv_summary, llm)
    )
    if geo_json:
        import json
        print(f"\n  🗺️ 解析结果:\n{json.dumps(geo_json, ensure_ascii=False, indent=2)}")

    # ── Step 4: 生成 GemPy 代码 ─────────────────────────────────────────
    gempy_code = test_step(
        "JSON → GemPy 代码生成",
        lambda: generate_gempy_code(geo_json, csv_data, llm)
    )
    if gempy_code:
        print(f"\n  📄 生成代码（前 500 字符）:\n{gempy_code[:500]}...")

        # 保存生成的代码
        output_path = Path(__file__).parent / "test_output" / "generated_model.py"
        output_path.parent.mkdir(exist_ok=True)
        output_path.write_text(gempy_code, encoding="utf-8")
        print(f"\n  💾 代码已保存到: {output_path}")

    print("\n" + "="*60)
    print("  测试完成！")
    print("="*60)


if __name__ == "__main__":
    main()
