"""
GemPy 2025.2.0 辅助函数
处理 StructuralFrame 的初始化，降低 LLM 生成代码的复杂度
"""
import gempy as gp
import numpy as np
from typing import Dict, List, Any
from gempy_viewer import plot_3d
from gempy.core.data.structural_frame import StructuralFrame, ColorsGenerator
from gempy.core.data.structural_group import StructuralGroup
from gempy.core.data.structural_element import StructuralElement
from gempy.core.data.surface_points import SurfacePointsTable
from gempy.core.data.orientations import OrientationsTable
from gempy.core.data import StackRelationType


def _str_to_relation(relation: str) -> StackRelationType:
    """Convert string relation to StackRelationType enum."""
    mapping = {
        'EROSION': StackRelationType.ERODE,
        'ERODE': StackRelationType.ERODE,
        'ONLAP': StackRelationType.ONLAP,
        'FAULT': StackRelationType.FAULT,
        'BASEMENT': StackRelationType.BASEMENT,
    }
    return mapping.get(relation.upper(), StackRelationType.ERODE)


def create_structural_frame(surfaces: List[str], stacks: List[Dict]) -> StructuralFrame:
    """
    根据 surfaces 和 stacks 配置创建 StructuralFrame。

    Args:
        surfaces: 所有 surface 名称列表
        stacks: stack 列表，每个包含 name, surfaces, relation

    Returns:
        初始化好的 StructuralFrame
    """
    from gempy.core.data.structural_frame import ColorsGenerator

    color_gen = ColorsGenerator()
    elements_map: Dict[str, StructuralElement] = {}

    for name in surfaces:
        sp = SurfacePointsTable.initialize_empty()
        ori = OrientationsTable.initialize_empty()
        color = next(color_gen)
        elem = StructuralElement(
            name=name,
            surface_points=sp,
            orientations=ori,
            is_active=True,
            color=color,
        )
        elements_map[name] = elem

    # Build groups
    groups: List[StructuralGroup] = []
    n_groups = len(stacks)

    for stack in stacks:
        group_surfaces = stack['surfaces']
        relation = _str_to_relation(stack.get('relation', 'EROSION'))

        group_elements = [elements_map[s] for s in group_surfaces if s in elements_map]
        group = StructuralGroup(
            name=stack['name'],
            elements=group_elements,
            structural_relation=relation,
        )
        groups.append(group)

    # Create StructuralFrame
    color_gen = ColorsGenerator()
    sf = StructuralFrame(structural_groups=groups, color_gen=color_gen)
    return sf


def create_geomodel_from_config(
    project_name: str,
    extent: List[float],
    resolution: List[int],
    surfaces: List[str],
    stacks: List[Dict],
) -> Any:
    """
    根据配置字典创建完整的 GeoModel。

    Args:
        project_name: 模型名称
        extent: [xmin, xmax, ymin, ymax, zmin, zmax]
        resolution: [nx, ny, nz]
        surfaces: 所有 surface 名称
        stacks: stack 配置列表

    Returns:
        初始化好的 GeoModel
    """
    sf = create_structural_frame(surfaces, stacks)
    geo_model = gp.create_geomodel(
        project_name=project_name,
        extent=extent,
        resolution=resolution,
        structural_frame=sf,
    )
    return geo_model


def dip_azimuth_polarity_to_pole_vector(
    dip: np.ndarray, azimuth: np.ndarray, polarity: np.ndarray
) -> np.ndarray:
    """
    Convert dip/azimuth/polarity to pole vector (G_x, G_y, G_z).

    - dip: angle from horizontal (0-90)
    - azimuth: direction of dip (0-360, clockwise from N)
    - polarity: 1 = normal, -1 = inverted

    Returns:
        Array of shape (n, 3) with pole vector components
    """
    # Convert to radians
    dip_rad = np.deg2rad(dip)
    az_rad = np.deg2rad(azimuth)

    # Calculate pole vector (normal to the plane)
    # G_x = sin(dip) * sin(azimuth)
    # G_y = sin(dip) * cos(azimuth)
    # G_z = cos(dip)
    G_x = np.sin(dip_rad) * np.sin(az_rad) * polarity
    G_y = np.sin(dip_rad) * np.cos(az_rad) * polarity
    G_z = np.cos(dip_rad) * polarity

    return np.column_stack([G_x, G_y, G_z])


def add_csv_data_to_model(geo_model, contact_csv_path: str, orientation_csv_path: str):
    """
    从 CSV 文件读取数据并添加到 GeoModel。

    Contact CSV: X, Y, Z, formation
    Orientation CSV: X, Y, Z, dip, azimuth, polarity, formation
    """
    import pandas as pd

    contacts = pd.read_csv(contact_csv_path)
    orientations = pd.read_csv(orientation_csv_path)

    # Add surface points
    gp.add_surface_points(
        geo_model,
        x=contacts['X'].values.astype(float),
        y=contacts['Y'].values.astype(float),
        z=contacts['Z'].values.astype(float),
        elements_names=contacts['formation'].values,
    )

    # Add orientations (convert dip/azimuth/polarity to pole vector)
    pole_vectors = dip_azimuth_polarity_to_pole_vector(
        orientations['dip'].values.astype(float),
        orientations['azimuth'].values.astype(float),
        orientations['polarity'].values.astype(float),
    )

    gp.add_orientations(
        geo_model,
        x=orientations['X'].values.astype(float),
        y=orientations['Y'].values.astype(float),
        z=orientations['Z'].values.astype(float),
        elements_names=orientations['formation'].values,
        pole_vector=pole_vectors,
    )


def setup_stacks(geo_model, stacks: List[Dict]):
    """
    设置 stack 与 surface 的映射关系。
    """
    mapping = {}
    for stack in stacks:
        mapping[stack['name']] = stack['surfaces']

    gp.map_stack_to_surfaces(geo_model, mapping_object=mapping, set_series=True)


def visualize_and_save(geo_model, output_path: str = None):
    """
    生成 3D 可视化并保存截图（支持无头环境）。

    Args:
        geo_model: 已计算完毕的 GeoModel
        output_path: 截图保存路径，默认 temp 目录

    Returns:
        plotter 对象（GemPyToVista）, 截图路径
    """
    import os, tempfile, pyvista as pv

    if output_path is None:
        output_path = os.path.join(tempfile.gettempdir(), "gempy_model.png")

    plotter = plot_3d(
        geo_model,
        plotter_type='basic',
        image=True,
        show=False,
        kwargs_plotter={'off_screen': True},
    )

    pv.global_theme.window_size = [1200, 800]
    plotter.p.screenshot(output_path)
    plotter.p.close()

    return plotter, output_path
