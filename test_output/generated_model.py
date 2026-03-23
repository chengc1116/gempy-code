import gempy as gp
import pandas as pd
import numpy as np
import pyvista as pv
import tempfile
import os

contact_path = "contacts.csv"
orientation_path = "orientations.csv"

# Read CSV
contacts = pd.read_csv(contact_path)
orientations = pd.read_csv(orientation_path)

# Create model
from gempy.core.data.structural_frame import StructuralFrame
sf = StructuralFrame.initialize_default_structure()

geo_model = gp.create_geomodel(
    project_name="NL2GemPy_Model",
    extent=[-80.0, 880.0, -80.0, 880.0, -397.0, 47.0],
    resolution=[50, 50, 50],
    structural_frame=sf,
)

# Add surface points
gp.add_surface_points(
    geo_model,
    x=contacts['X'].values.astype(float),
    y=contacts['Y'].values.astype(float),
    z=contacts['Z'].values.astype(float),
    elements_names=contacts['formation'].values,
)

# Add orientations: [dip, azimuth, polarity] per row
orientation_array = np.column_stack([
    orientations['dip'].values,
    orientations['azimuth'].values,
    orientations['polarity'].values,
])
gp.add_orientations(
    geo_model,
    x=orientations['X'].values.astype(float),
    y=orientations['Y'].values.astype(float),
    z=orientations['Z'].values.astype(float),
    elements_names=orientations['formation'].values,
    orientation=orientation_array.astype(float),
)

# Map stacks to surfaces
gp.map_stack_to_surfaces(
    geo_model,
    mapping_object={
        "sedimentary_sequence": ["sandstone", "shale"],
        "basement_contact": ["basement"],
    },
    set_series=True,
)

# Compute
gp.compute_model(geo_model)

# Visualize and save screenshot
plotter = gp.plot_3d(
    geo_model,
    plotter_type='basic',
    image=True,
    show=False,
    kwargs_pyvista_bounds={'color': 'black', 'show_edges': True},
)

# Use pyvista to save screenshot
screenshot_path = os.path.join(tempfile.gettempdir(), "gempy_model_screenshot.png")
plotter.p.show(auto_close=False)
pv.global_theme.window_size = [1200, 800]
plotter.p.screenshot(screenshot_path)
plotter.p.close()

result = {
    "model": geo_model,
    "plot_path": screenshot_path,
}