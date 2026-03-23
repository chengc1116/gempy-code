"""
NL2GemPy - Gradio Web UI 主入口
自然语言 + CSV 数据 → 自动生成 GemPy 三维地质模型
"""
import os
import sys
import tempfile
import traceback
from pathlib import Path

import gradio as gr
import pandas as pd

# 添加项目根目录到 path
sys.path.insert(0, str(Path(__file__).parent))

from core.csv_parser import read_contact_csv, read_orientation_csv, read_all_csvs, csvs_to_summary
from core.llm_client import LLMClient
from core.geo_parser import parse_geological_relations
from core.code_generator import generate_gempy_code
from core.executor import execute_with_retry


# ─── 全局状态 ────────────────────────────────────────────────────────────────
_llm_client: LLMClient | None = None


def get_llm_client(model_name: str, api_key: str) -> LLMClient:
    """获取或创建 LLM 客户端."""
    global _llm_client
    try:
        _llm_client = LLMClient(model=model_name, api_key=api_key)
        return _llm_client
    except Exception as e:
        raise gr.Error(f"LLM 初始化失败: {e}")


def run_pipeline(
    nl_text: str,
    contact_file,
    orientation_file,
    model_name: str,
    api_key: str,
    max_retries: int,
):
    """
    完整流水线：解析 → 生成 → 执行 → 返回结果
    """
    if not nl_text.strip():
        raise gr.Error("请输入自然语言描述")
    if contact_file is None or orientation_file is None:
        raise gr.Error("请同时上传 Contact CSV 和 Orientation CSV")

    # 保存上传的 CSV 到临时文件
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="wb") as cf:
        cf.write(contact_file)
        contact_path = Path(cf.name)

    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="wb") as of:
        of.write(orientation_file)
        orientation_path = Path(of.name)

    try:
        # ── Step 1: 初始化 LLM ──────────────────────────────────────────────
        llm = get_llm_client(model_name, api_key)
        yield ("🔄 初始化 LLM 客户端...", None, None, None, None)

        # ── Step 2: 解析 CSV ────────────────────────────────────────────────
        yield ("🔄 解析 CSV 数据...", None, None, None, None)

        try:
            csv_data = read_all_csvs(contact_path, orientation_path)
            csv_summary = csvs_to_summary(csv_data)
        except Exception as e:
            raise gr.Error(f"CSV 解析失败: {e}")

        # ── Step 3: NL → 地质关系 JSON ─────────────────────────────────────
        yield ("🔄 解析地质关系...", None, None, None, None)

        try:
            geo_json = parse_geological_relations(nl_text, csv_summary, llm)
        except Exception as e:
            raise gr.Error(f"地质关系解析失败: {e}")

        import json
        geo_json_str = json.dumps(geo_json, ensure_ascii=False, indent=2)

        # ── Step 4: 生成 GemPy 代码 ─────────────────────────────────────────
        yield ("🔄 生成 GemPy 代码...", None, None, None, None)

        try:
            gempy_code = generate_gempy_code(geo_json, csv_data, llm)
        except Exception as e:
            raise gr.Error(f"代码生成失败: {e}")

        # ── Step 5: 执行代码 ────────────────────────────────────────────────
        yield ("🔄 执行 GemPy 模型（可能需要 1-2 分钟）...", None, None, None, None)

        result = execute_with_retry(
            gempy_code,
            contact_path,
            orientation_path,
            llm,
            max_retries=max_retries,
        )

        if not result.success:
            yield (
                f"❌ 执行失败\n\n**错误信息**:\n```\n{result.error_msg[:800]}\n```",
                gempy_code,
                geo_json_str,
                None,
                None,
            )
        else:
            yield (
                "✅ 建模完成！",
                result.code,
                geo_json_str,
                result.plot_base64 if result.plot_base64 else None,
                result.model_path,
            )

    finally:
        # 清理临时文件
        try:
            contact_path.unlink(missing_ok=True)
            orientation_path.unlink(missing_ok=True)
        except Exception:
            pass


# ─── Gradio UI ─────────────────────────────────────────────────────────────────
CSS = """
#title {text-align: center; font-size: 2.2em; font-weight: bold; margin-bottom: 0.2em;}
#subtitle {text-align: center; color: #666; margin-bottom: 1.5em;}
#status-box {min-height: 60px;}
.model-card {border: 1px solid #ddd; border-radius: 8px; padding: 12px; margin-top: 10px;}
"""

with gr.Blocks(title="NL2GemPy", css=CSS) as demo:
    gr.Markdown('<div id="title">NL2GemPy</div>')
    gr.Markdown('<div id="subtitle">自然语言 + CSV → 自动生成 GemPy 三维地质模型</div>')

    with gr.Row():
        with gr.Column(scale=1):
            # ── 左侧：输入 ─────────────────────────────────────────────────
            gr.Markdown("### 📥 输入")

            with gr.Group():
                nl_input = gr.Textbox(
                    label="自然语言描述",
                    placeholder="例如：上层是第四系砂砾石，下层是白垩系泥岩，最底部是基底花岗岩。有一条正断层从NE向SW切割。",
                    lines=5,
                    info="描述地层关系、岩性、断层等地质信息",
                )

                contact_input = gr.File(
                    label="Contact CSV（X, Y, Z, formation）",
                    file_types=[".csv"],
                    type="binary",
                )

                orientation_input = gr.File(
                    label="Orientation CSV（X, Y, Z, dip, azimuth, polarity, formation）",
                    file_types=[".csv"],
                    type="binary",
                )

            with gr.Group():
                gr.Markdown("### ⚙️ 配置")

                model_input = gr.Dropdown(
                    label="LLM 模型",
                    choices=[
                        "qwen-plus",
                        "qwen-turbo",
                        "qwen-max",
                        "qwen-max-longcontext",
                        "qwen-2.5-72b-instruct",
                        "gpt-4o",
                        "gpt-4o-mini",
                    ],
                    value="qwen-plus",
                    info="建议使用 qwen-plus 或 qwen-max",
                )

                api_key_input = gr.Textbox(
                    label="API Key",
                    type="password",
                    placeholder="输入 API Key，或设置 DASHSCOPE_API_KEY 环境变量",
                    info="阿里云 DashScope API Key",
                )

                retries_input = gr.Slider(
                    label="最大重试次数",
                    minimum=0,
                    maximum=5,
                    value=3,
                    step=1,
                    info="代码执行失败时的最大修复尝试次数",
                )

            run_btn = gr.Button("🚀 生成模型", variant="primary", size="lg")

        with gr.Column(scale=1):
            # ── 右侧：输出 ─────────────────────────────────────────────────
            gr.Markdown("### 📤 输出")

            status_output = gr.Markdown("### 📊 状态", elem_id="status-box")

            with gr.Tabs():
                with gr.TabItem("📄 生成的代码"):
                    code_output = gr.Code(
                        label="GemPy Python 代码",
                        language="python",
                        lines=20,
                    )

                with gr.TabItem("🗺️ 地质关系"):
                    json_output = gr.Code(
                        label="解析后的地质关系 JSON",
                        language="json",
                        lines=15,
                    )

                with gr.TabItem("🖼️ 模型可视化"):
                    plot_output = gr.Image(
                        label="三维地质模型",
                        type="numpy",
                    )

                with gr.TabItem("📥 下载"):
                    download_code = gr.File(label="下载生成的代码 (.py)")
                    download_model = gr.File(label="下载模型文件 (.pickle)")

    # ── 运行流水线 ──────────────────────────────────────────────────────────
    run_btn.click(
        fn=run_pipeline,
        inputs=[nl_input, contact_input, orientation_input,
                model_input, api_key_input, retries_input],
        outputs=[status_output, code_output, json_output, plot_output, download_model],
        show_progress="full",
    )

    # 代码变化时同步到下载区
    code_output.change(
        fn=lambda code: code,
        inputs=[code_output],
        outputs=[download_code],
    )

# ─── 启动 ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
    )
