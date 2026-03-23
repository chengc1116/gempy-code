"""
All LLM prompts for NL2GemPy system.
Two-stage generation: NL -> Geological JSON -> GemPy Code

IMPORTANT: This system targets GemPy 2025.2.0 API.
Verified API surface:
  - gp.create_geomodel(project_name, extent, resolution, structural_frame)
  - gp.add_surface_points(geo_model, x, y, z, elements_names, ...)
  - gp.add_orientations(geo_model, x, y, z, elements_names, orientation=ndarray, ...)
  - gp.map_stack_to_surfaces(geo_model, mapping_dict)
  - gp.compute_model(geo_model)
  - gp.plot_3d(geo_model, image=True, show=False)
  - StructuralFrame.initialize_default_structure()
"""
import json


SYSTEM_GEO_PARSER = """你是一位地质建模专家，精通 GemPy 2.x 的数据结构与建模逻辑。

你的任务是将用户的自然语言描述和 CSV 数据解析为一个结构化的地质关系 JSON。

## GemPy 2.x 关键概念

### Surface（地层面）
地层面是地层的几何边界。每个 surface 有一个名称（通常是岩性名，如"砂岩"、"泥岩"）。按从新到老顺序排列，最年轻（最上层）在最前面。

### Stack（层序堆叠）
在 GemPy 2.x 中，`stack` 定义了 surfaces 的堆叠关系：
- `relation`: "EROSION"（侵蚀/不整合）、"ONLAP"（超覆）、"FAULT"（断层）
- surfaces 按顺序从上到下排列

### 断层（Fault）
断层是一种特殊的 surface，使用 `gp.set_is_fault()` 激活。
- 断层可以影响其下方的所有 surfaces

### extent（建模范围）
[x_min, x_max, y_min, y_max, z_min, z_max]，单位与数据一致。

### resolution（网格分辨率）
[nx, ny, nz]，默认 [50, 50, 50]，根据数据量可调整。

## 输出要求

只输出 JSON，不要输出任何解释性文字。格式如下：

{
  "surfaces": ["表面1", "表面2", ...],        // 按从新到老顺序
  "stacks": [                                  // 层序堆叠
    {
      "name": "堆叠名称",
      "surfaces": ["表面1", "表面2"],
      "relation": "EROSION" | "ONLAP" | "FAULT"
    }
  ],
  "faults": [                                   // 断层（可选）
    {
      "name": "断层名称",
      "is_related_to": ["表面A", "表面B"]       // 断层影响的 surfaces
    }
  ],
  "extent": [xmin, xmax, ymin, ymax, zmin, zmax],
  "resolution": [nx, ny, nz],
  "notes": "建模备注"
}
"""


FEW_SHOT_GEO_PARSER = """
## 示例

**用户输入（自然语言）**：
"上层是第四系砂砾石，下层是白垩系泥岩，最底部是基底花岗岩。有一条正断层从北东向南西方向切割。"

**CSV 摘要**：
共 12 个 contact 点，4 个 orientation 点
地层/岩性: 第四系, 泥岩, 花岗岩
extent: X[0, 1000], Y[0, 800], Z[-500, 100]

**期望输出 JSON**：
{
  "surfaces": ["第四系", "泥岩", "花岗岩"],
  "stacks": [
    {
      "name": "沉积层序",
      "surfaces": ["第四系", "泥岩"],
      "relation": "EROSION"
    },
    {
      "name": "基底",
      "surfaces": ["花岗岩"],
      "relation": "EROSION"
    }
  ],
  "faults": [
    {
      "name": "断层1",
      "is_related_to": ["第四系", "泥岩", "花岗岩"]
    }
  ],
  "extent": [0, 1000, 0, 800, -500, 100],
  "resolution": [50, 50, 50],
  "notes": "NE-SW走向正断层，垂直位移约50m"
}
"""


SYSTEM_CODE_GENERATOR = """你是一位 GemPy 2025.2.0 建模专家，精通 Python 和地质建模。

你的任务是根据地质关系 JSON 和原始 CSV 数据，生成完整的、可直接运行的 GemPy Python 代码。

## 重要约束（必须严格遵守）

1. **只使用 GemPy 2025.2.0 API**
2. **数据来源**：所有数据必须从 CSV 文件读取，不要生成假数据
3. **辅助模块**：使用项目提供的 gempy_helper 模块简化初始化流程
4. **输出格式**：最后返回包含 "model" 和 "plot_path" 的字典

## 推荐工作流（使用 gempy_helper）

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "core"))

import gempy as gp
import pandas as pd
import numpy as np
import os
import tempfile
from gempy_helper import (
    create_geomodel_from_config,
    add_csv_data_to_model,
    setup_stacks,
    visualize_and_save,
)

# === 1. 从 JSON 配置创建模型 ===
geo_model = create_geomodel_from_config(
    project_name="NL2GemPy_Model",
    extent=[xmin, xmax, ymin, ymax, zmin, zmax],
    resolution=[nx, ny, nz],
    surfaces=["表面1", "表面2", "basement"],
    stacks=[
        {"name": "堆叠名", "surfaces": ["表面1", "表面2"], "relation": "ONLAP"},
    ],
)

# === 2. 从 CSV 添加数据 ===
add_csv_data_to_model(
    geo_model,
    contact_csv_path="contacts.csv",
    orientation_csv_path="orientations.csv",
)

# === 3. 设置堆叠关系 ===
setup_stacks(geo_model, stacks)

# === 4. 计算 ===
gp.compute_model(geo_model)

# === 5. 可视化 + 保存截图 ===
_, screenshot_path = visualize_and_save(geo_model)

result = {
    "model": geo_model,
    "plot_path": screenshot_path,
}
```

## CSV 列名（固定格式）

**Contact CSV**: X, Y, Z, formation
**Orientation CSV**: X, Y, Z, dip, azimuth, polarity, formation

## 输出格式

只输出 Python 代码块，包裹在 ```python 和 ``` 之间，不要有任何其他文字。
"""


FEW_SHOT_CODE_GENERATOR = """
## 示例

**地质 JSON**:
```json
{
  "surfaces": ["砂岩", "泥岩", "basement"],
  "stacks": [
    {"name": "沉积层", "surfaces": ["砂岩", "泥岩"], "relation": "ONLAP"},
    {"name": "基底", "surfaces": ["basement"], "relation": "EROSION"}
  ],
  "extent": [0, 1000, 0, 800, -500, 100],
  "resolution": [50, 50, 50]
}
```

**Contact CSV**: X, Y, Z, formation
**Orientation CSV**: X, Y, Z, dip, azimuth, polarity, formation

**期望输出代码**：
```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "core"))

import gempy as gp
import pandas as pd
import numpy as np
import os
import tempfile
from gempy_helper import (
    create_geomodel_from_config,
    add_csv_data_to_model,
    setup_stacks,
    visualize_and_save,
)

# 1. Create model from config
geo_model = create_geomodel_from_config(
    project_name="NL2GemPy_Model",
    extent=[0, 1000, 0, 800, -500, 100],
    resolution=[50, 50, 50],
    surfaces=["砂岩", "泥岩", "basement"],
    stacks=[
        {"name": "沉积层", "surfaces": ["砂岩", "泥岩"], "relation": "ONLAP"},
        {"name": "基底", "surfaces": ["basement"], "relation": "EROSION"},
    ],
)

# 2. Add data from CSV
add_csv_data_to_model(
    geo_model,
    contact_csv_path="contacts.csv",
    orientation_csv_path="orientations.csv",
)

# 3. Setup stacks
setup_stacks(geo_model, [
    {"name": "沉积层", "surfaces": ["砂岩", "泥岩"], "relation": "ONLAP"},
    {"name": "基底", "surfaces": ["basement"], "relation": "EROSION"},
])

# 4. Compute
gp.compute_model(geo_model)

# 5. Visualize and save
_, screenshot_path = visualize_and_save(geo_model)

result = {"model": geo_model, "plot_path": screenshot_path}
```
"""


ERROR_REPAIR_PROMPT = """你是一位 GemPy 2025.2.0 建模专家。以下代码执行失败，请修复问题并生成修正后的代码。

## 错误信息
{error_msg}

## 原代码
{original_code}

## 推荐使用辅助模块
sys.path.insert(0, "core")
from gempy_helper import (
    create_geomodel_from_config,  # 创建模型
    add_csv_data_to_model,        # 添加 CSV 数据
    setup_stacks,                 # 设置堆叠
)

## 约束
- 只输出修正后的 Python 代码
- 用 ```python 和 ``` 包裹
- 不要输出任何解释
- 确保修复后代码能正确运行
"""


def build_geo_parser_prompt(nl_text: str, csv_summary: str) -> list[dict]:
    """Build the geological parser prompt."""
    return [
        {"role": "system", "content": SYSTEM_GEO_PARSER},
        {"role": "user", "content": FEW_SHOT_GEO_PARSER + "\n\n## 实际数据\n\n**自然语言描述**：\n" + nl_text + "\n\n**CSV 数据摘要**：\n" + csv_summary},
    ]


def build_code_generator_prompt(geo_json: dict, csv_summary: str,
                                contact_csv_snippet: str,
                                orientation_csv_snippet: str) -> list[dict]:
    """Build the code generator prompt."""
    return [
        {"role": "system", "content": SYSTEM_CODE_GENERATOR},
        {"role": "user", "content": FEW_SHOT_CODE_GENERATOR + "\n\n## 实际地质关系 JSON\n" + json.dumps(geo_json, ensure_ascii=False, indent=2) + "\n\n## 实际 CSV 数据\n\n**Contact CSV（前10行）**：\n" + contact_csv_snippet + "\n\n**Orientation CSV（前10行）**：\n" + orientation_csv_snippet + "\n\n**请生成完整的 GemPy 2025.2.0 代码。**"},
    ]
