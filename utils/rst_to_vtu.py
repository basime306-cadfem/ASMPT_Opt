import ansys.dpf.core as dpf
from pathlib import Path
import numpy as np
import pyvista as pv


def conver_rst_to_vtu(rst_path: Path, export_vtu_path: Path, file_name: str,
                      named_selection: str = "NS_FORCE_FACES") -> Path:
    """
    Extract displacement (XYZ + total magnitude) from *rst_path* scoped to
    *named_selection*, attach to the full mesh grid, and save a .vtu file.

    Returns the path to the saved .vtu file.
    """
    # 1. Load model and mesh
    model = dpf.Model(rst_path)
    mesh  = model.metadata.meshed_region

    # 2. Named-selection scoping (for result extraction only)
    scoping       = model.metadata.named_selection(named_selection)
    scoped_node_ids = set(scoping.ids)

    # 3. Extract displacement for ALL nodes (full field)
    disp_op    = model.results.displacement()
    full_field = disp_op.outputs.fields_container()[0]

    # 4. Build node_id → displacement lookup
    field_node_ids = full_field.scoping.ids   # (N_all,)
    field_data     = full_field.data           # (N_all, 3)
    node_to_disp   = dict(zip(field_node_ids, field_data))

    # 5. Ordered node IDs from the full mesh
    all_node_ids = mesh.nodes.scoping.ids     # (N_all,)

    # 6. Map displacement – scoped nodes only, zero elsewhere
    n_nodes     = len(all_node_ids)
    disp_mapped = np.zeros((n_nodes, 3), dtype=np.float64)

    for i, nid in enumerate(all_node_ids):
        if nid in scoped_node_ids and nid in node_to_disp:
            disp_mapped[i] = node_to_disp[nid]

    total_deformation = np.linalg.norm(disp_mapped, axis=1)

    # 7. Attach to full mesh grid and save
    grid = mesh.grid
    grid.point_data["Displacement_XYZ"]  = disp_mapped
    grid.point_data["Total_Deformation"] = total_deformation

    file_name_ext = file_name + ".vtu"          # fixed: was `file` (undefined)
    vtu_full_path = export_vtu_path / file_name_ext
    grid.save(vtu_full_path)

    return vtu_full_path
