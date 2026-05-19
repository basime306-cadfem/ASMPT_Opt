from ansys.geometry.core import launch_modeler_with_spaceclaim
from ansys.geometry.core.misc import Distance, UNITS
from ansys.geometry.core.math import UNITVECTOR3D_X, UNITVECTOR3D_Y, UNITVECTOR3D_Z
from typing import List
import math
import gmsh
from pathlib import Path
import shutil
import meshio


def launch_modeler():
    return launch_modeler_with_spaceclaim()


def open_design(modeler, path_scdoc: Path):
    return modeler.open_file(path_scdoc)


# ---------------------------------------------------------------------------
# Internal face-detection helpers
# ---------------------------------------------------------------------------

def _detect_bolt_faces(design, radius_mm: float, height_mm: float, tol: float = 0.05):
    target_area = 2 * math.pi * radius_mm * height_mm
    bolt_faces = []
    for body in design.bodies:
        for face in body.faces:
            face_area = face.area.to("mm**2").magnitude
            if abs(face_area - target_area) < tol:
                bolt_faces.append(face)
    return bolt_faces


def _detect_force_faces(design, target_area: float = 18.5329, tol: float = 0.05):
    force_face = []
    for body in design.bodies:
        for face in body.faces:
            face_area = face.area.to("mm**2").magnitude
            if abs(face_area - target_area) < tol:
                force_face.append(face)
    return force_face


def _detect_left_faces(design, y_limit: float = 0.027):
    selected_faces = []
    for body in design.bodies:
        for face in body.faces:
            fbbox = face.bounding_box
            if fbbox.max_corner.y.magnitude < y_limit:
                selected_faces.append(face)
    return selected_faces


def _detect_right_faces(design, y_low_limit: float = 0.035, y_up_limit: float = 0.063,
                        area_limit: float = 1.6e-6):
    selected_faces = []
    for body in design.bodies:
        for face in body.faces:
            fbbox = face.bounding_box
            ymin = fbbox.min_corner.y.magnitude
            ymax = fbbox.max_corner.y.magnitude
            area = face.area.magnitude
            if ymin > y_low_limit and ymax < y_up_limit and area > area_limit:
                selected_faces.append(face)
    return selected_faces


# ---------------------------------------------------------------------------
# Public geometry-modification helpers
# ---------------------------------------------------------------------------

def change_diameter(modeler, hole_dia_mm: float, faces: List):
    hole_radius_mm = hole_dia_mm / 2.0
    for face in faces:
        modeler.geometry_commands.offset_faces_set_radius(
            face, Distance(hole_radius_mm, UNITS.mm)
        )


def change_bolt_face_Z(design, modeler, hole_offset_mm: float, faces: List,
                       direction=UNITVECTOR3D_Z):
    ns = design.create_named_selection("tmp_bolt_faces", faces=faces)
    modeler.geometry_commands.move_translate(
        ns, direction, Distance(hole_offset_mm, UNITS.mm)
    )
    design.delete_named_selection("tmp_bolt_faces")


def change_width(design, modeler, width_mm: float):
    left_faces = _detect_left_faces(design=design)
    ns_left = design.create_named_selection("temp_left_face", left_faces)
    right_faces = _detect_right_faces(design=design)
    ns_right = design.create_named_selection("temp_right_faces", right_faces)
    modeler.geometry_commands.move_translate(
        ns_left, UNITVECTOR3D_Y, Distance(-width_mm, UNITS.mm)
    )
    design.delete_named_selection("temp_left_face")

    modeler.geometry_commands.move_translate(
        ns_right, UNITVECTOR3D_Y, Distance(width_mm, UNITS.mm)
    )
    design.delete_named_selection("temp_right_faces")


# ---------------------------------------------------------------------------
# Main entry point used by the pipeline
# ---------------------------------------------------------------------------
def _close_all_open_documents(modeler):
    """Close ALL documents still open in the modeler to ensure a clean state.

    SpaceClaim can hold multiple open documents simultaneously. The previous
    implementation only closed the single 'active' design, leaving any other
    open documents (e.g. from a prior generate_geometry() call inside
    run_full_simulation()) in a dirty in-memory state. This caused
    _detect_bolt_faces() to see already-modified geometry on the very next
    generate_inference_geometry() call, so no faces matched the original
    radius/height and RuntimeError was raised.

    The fix: loop until get_active_design() returns None, closing every
    document one by one.
    """
    max_attempts = 2  # guard against an infinite loop
    for _ in range(max_attempts):
        try:
            design = modeler.get_active_design()
            if design is None:
                break
            design.close()
        except Exception:
            break

def generate_geometry(modeler, base_scdoc: Path,
                      plate_thickness_mm: float, bolt_radius_mm: float,
                      hole_dia_mm: float, hole_offset_mm: float, width_mm: float,
                      export_path: Path, file_name: str) -> Path:
    
    _close_all_open_documents(modeler=modeler)
    design = open_design(modeler, base_scdoc)

    bolt_faces = _detect_bolt_faces(design, radius_mm=bolt_radius_mm,
                                    height_mm=plate_thickness_mm)
    if not bolt_faces:
        raise RuntimeError(
            f"No bolt faces found (radius={bolt_radius_mm} mm, "
            f"height={plate_thickness_mm} mm). "
            "Check CURRENT_BOLT_RADIUS_MM / CURRENT_PLATE_T_MM."
        )
    force_faces = _detect_force_faces(design)

    change_diameter(modeler=modeler, hole_dia_mm=hole_dia_mm, faces=bolt_faces)
    change_bolt_face_Z(modeler=modeler, design=design,
                       hole_offset_mm=hole_offset_mm, faces=bolt_faces)
    change_width(design=design, modeler=modeler, width_mm=width_mm)

    bodies = design.get_all_bodies()
    design.create_named_selection("NS_MAIN_BODY", bodies=bodies)
    design.create_named_selection("NS_BOLT_FACES", faces=bolt_faces)
    design.create_named_selection("NS_FORCE_FACES", faces=force_faces)

    full_path = export_path / file_name
    design.save(str(full_path))
    design.close()

    return full_path

# ---------------------------------------------------------------------------
# STEP export + gmsh STL  (used for inference/confident-candidate geometry)
# ---------------------------------------------------------------------------

def export_stl_via_step(design, export_path: Path, file_name: str) -> Path:
    step_dir  = export_path / "step"
    step_dir.mkdir(parents=True, exist_ok=True)

    design.export_to_step(str(step_dir))

    step_files = list(step_dir.glob("*.stp")) + list(step_dir.glob("*.step"))
    if not step_files:
        raise FileNotFoundError(f"No STEP file found in {step_dir} after export.")
    step_path = step_files[0]

    file = file_name
    stl_path = export_path / ("mesh_candidate" + ".stl")

    gmsh.initialize(interruptible=False)
    try:
        gmsh.open(str(step_path))
        gmsh.model.mesh.generate(3)
        gmsh.write(str(stl_path))
    finally:
        gmsh.finalize()

    return stl_path


def generate_inference_geometry(modeler, base_scdoc: Path,
                                plate_thickness_mm: float, bolt_radius_mm: float,
                                hole_dia_mm: float, hole_offset_mm: float,
                                width_mm: float,
                                export_path: Path, file_name: str) -> Path:
    export_path.mkdir(parents=True, exist_ok=True)

    # Close any documents still open in the modeler from a previous iteration
    # before opening a fresh copy of the base geometry.
    # NOTE: the original code did `design.close()` here but `design` is not
    # yet defined at this point, so the NameError was silently swallowed by
    # `except Exception: pass` — meaning the previous document was never
    # actually closed, leaving the modeler in a dirty state on iteration 2+.
    
    #Additional Fix
    
    tmp_scdoc = export_path / "_tmp_inference_base.scdocx"
    shutil.copy2(base_scdoc, tmp_scdoc)

    _close_all_open_documents(modeler=modeler)

    design = open_design(modeler, tmp_scdoc)

    bolt_faces = _detect_bolt_faces(design, radius_mm=bolt_radius_mm,
                                    height_mm=plate_thickness_mm)
    if not bolt_faces:
        raise RuntimeError(
            f"No bolt faces found for inference geometry "
            f"(radius={bolt_radius_mm} mm, height={plate_thickness_mm} mm)."
        )

    change_diameter(modeler=modeler, hole_dia_mm=hole_dia_mm, faces=bolt_faces)
    change_bolt_face_Z(modeler=modeler, design=design,
                       hole_offset_mm=hole_offset_mm, faces=bolt_faces)
    change_width(design=design, modeler=modeler, width_mm=width_mm)

    stl_path = export_stl_via_step(design, export_path, file_name)

    design.close()
    _close_all_open_documents(modeler=modeler)

    try:
        tmp_scdoc.unlink()
    except Exception:
        pass

    return stl_path


def export_vtu_via_step(design, export_path: Path, file_name: str) -> Path:

    # -------------------------------------------------
    # Export STEP
    # -------------------------------------------------
    step_dir = export_path / "step"
    step_dir.mkdir(parents=True, exist_ok=True)

    design.export_to_step(str(step_dir))

    step_files = list(step_dir.glob("*.stp")) + list(step_dir.glob("*.step"))

    if not step_files:
        raise FileNotFoundError(
            f"No STEP file found in {step_dir} after export."
        )

    step_path = step_files[0]

    # -------------------------------------------------
    # Output paths
    # -------------------------------------------------
    msh_path = export_path / "mesh_candidate.msh"
    vtu_path = export_path / "mesh_candidate.vtu"

    # -------------------------------------------------
    # Generate volumetric tetra mesh
    # -------------------------------------------------
    gmsh.initialize(interruptible=False)

    try:
        gmsh.open(str(step_path))

        # 3D tetrahedral mesh
        gmsh.model.mesh.generate(3)

        # Save Gmsh mesh
        gmsh.write(str(msh_path))

    finally:
        gmsh.finalize()

    # -------------------------------------------------
    # Convert MSH -> VTU
    # -------------------------------------------------
    mesh = meshio.read(str(msh_path))

    meshio.write(
        str(vtu_path),
        mesh,
        binary=True
    )

    return vtu_path