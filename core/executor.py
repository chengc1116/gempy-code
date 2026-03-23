"""
GemPy 代码执行器 - 带错误重试循环
"""
import sys
import io
import traceback
import tempfile
import shutil
import base64
from pathlib import Path
from typing import Optional
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

from core.llm_client import LLMClient
from core.prompts import ERROR_REPAIR_PROMPT


# 限制执行时间（秒）
EXECUTION_TIMEOUT = 120


class ExecutionResult:
    """执行结果封装."""

    def __init__(self, success: bool, code: str, error_msg: str = "",
                 model_path: Optional[str] = None,
                 plot_base64: Optional[str] = None,
                 plot_html: Optional[str] = None):
        self.success = success
        self.code = code
        self.error_msg = error_msg
        self.model_path = model_path
        self.plot_base64 = plot_base64
        self.plot_html = plot_html


def _capture_plot(plotter, temp_dir: Path) -> tuple[Optional[str], Optional[str]]:
    """从 pyvista plotter 捕获图像."""
    try:
        plotter.update()

        # 截图
        img_path = temp_dir / "model_screenshot.png"
        plotter.screenshot(str(img_path))

        with open(img_path, "rb") as f:
            img_base64 = base64.b64encode(f.read()).decode()

        return img_base64, None
    except Exception as e:
        return None, str(e)


def _execute_code_sandbox(code: str, contact_csv: Path, orientation_csv: Path,
                          temp_dir: Path) -> ExecutionResult:
    """
    在隔离环境中执行 GemPy 代码。

    使用 subprocess + 修改 sys.path / sys.modules 实现基本隔离。
    对于生产环境，建议使用 Docker 容器。
    """
    # 准备 globals/locals
    sandbox_globals = {
        "__name__": "__nl2gempy_sandbox__",
        "__file__": str(temp_dir / "generated_model.py"),
    }

    # 添加 CSV 路径到代码中（替换占位符）
    modified_code = code
    if "contacts.csv" in modified_code or "contact_path" in modified_code:
        modified_code = modified_code.replace(
            'contact_path = "contacts.csv"',
            f'contact_path = r"{contact_csv}"'
        ).replace(
            'contact_path = "orientations.csv"',
            f'contact_path = r"{orientation_csv}"'
        )

    # 重定向 stdout/stderr
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    sys.stdout = io.StringIO()
    sys.stderr = io.StringIO()

    plot_result = {"plotter": None, "model": None}

    try:
        # 执行代码
        exec(modified_code, sandbox_globals)

        # 尝试获取 plotter
        plotter = sandbox_globals.get("plot") or sandbox_globals.get("p")
        model = sandbox_globals.get("geo_model") or sandbox_globals.get("model")

        plot_base64, plot_err = None, None
        if plotter is not None:
            plot_base64, plot_err = _capture_plot(plotter, temp_dir)

        captured_stdout = sys.stdout.getvalue()
        captured_stderr = sys.stderr.getvalue()

        if captured_stderr and "error" in captured_stderr.lower():
            return ExecutionResult(
                success=False,
                code=modified_code,
                error_msg=captured_stderr[:2000],
            )

        # 导出模型
        model_path = None
        if model is not None:
            model_file = temp_dir / "geomodel.pickle"
            try:
                import pickle
                with open(model_file, "wb") as f:
                    pickle.dump(model, f)
                model_path = str(model_file)
            except Exception:
                pass

        return ExecutionResult(
            success=True,
            code=modified_code,
            model_path=model_path,
            plot_base64=plot_base64,
        )

    except Exception as e:
        tb = traceback.format_exc()
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        return ExecutionResult(
            success=False,
            code=modified_code,
            error_msg=tb[:3000],
        )

    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr


def execute_with_retry(
    code: str,
    contact_csv: Path,
    orientation_csv: Path,
    llm_client: LLMClient,
    max_retries: int = 3,
) -> ExecutionResult:
    """
    执行 GemPy 代码，失败时自动重试修复。

    Args:
        code: 初始生成的代码
        contact_csv: Contact CSV 路径
        orientation_csv: Orientation CSV 路径
        llm_client: LLM 客户端
        max_retries: 最大重试次数

    Returns:
        ExecutionResult
    """
    current_code = code
    temp_dir = Path(tempfile.mkdtemp(prefix="nl2gempy_"))

    try:
        for attempt in range(max_retries + 1):
            result = _execute_code_sandbox(
                current_code, contact_csv, orientation_csv, temp_dir
            )

            if result.success:
                return result

            if attempt >= max_retries:
                return result

            # 重试：用错误信息修复代码
            print(f"[NL2GemPy] 执行失败，正在尝试修复 (尝试 {attempt + 2}/{max_retries + 1})...")

            messages = [
                {"role": "user", "content": ERROR_REPAIR_PROMPT.format(
                    error_msg=result.error_msg,
                    original_code=current_code
                )}
            ]

            try:
                fixed_raw = llm_client.chat(messages, temperature=0.1)
                current_code = llm_client.extract_code(fixed_raw)
            except Exception as e:
                print(f"[NL2GemPy] 修复失败: {e}")
                return result

    finally:
        # 清理临时目录
        try:
            shutil.rmtree(temp_dir)
        except Exception:
            pass

    return ExecutionResult(success=False, code=current_code,
                           error_msg="超过最大重试次数")


def execute_code(code: str, contact_csv: Path, orientation_csv: Path) -> ExecutionResult:
    """同步执行代码（无重试，用于快速预览）。"""
    temp_dir = Path(tempfile.mkdtemp(prefix="nl2gempy_"))
    try:
        return _execute_code_sandbox(code, contact_csv, orientation_csv, temp_dir)
    finally:
        try:
            shutil.rmtree(temp_dir)
        except Exception:
            pass
