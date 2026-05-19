# optimizer_pipeline.py

"""
Integrated Bayesian Optimisation Pipeline
=========================================
Refactored for Streamlit / Flask integration.
"""

# ===========================================================================
# Imports
# ===========================================================================
import json
import gmsh
import numpy as np
import pandas as pd

from pathlib import Path
from dataclasses import dataclass

import pyvista as pv

# Stochos
from stochos.bayesian_optimization import bayesian_opt
from stochos.dimgp import (
    dimgp_graph_regr,
    dimgp_regr,
    read_vtk,
    pam_regr,
    save_model_graph,
)

# Components
from components.spaceclaim import (
    launch_modeler,
    generate_geometry,
    generate_inference_geometry,
)

from components.mechanical import (
    create_app,
    reset_app,
    setup_mechanical,
)

from utils.rst_to_vtu import conver_rst_to_vtu
from utils.find_rst import find_rst_files


# ===========================================================================
# Config
# ===========================================================================

@dataclass
class OptimizationConfig:

    base_scdocx: Path
    work_dir: Path

    current_bolt_radius_mm: float
    current_plate_t_mm: float

    min_hole_diameter_mm: float
    max_hole_diameter_mm: float

    min_bolt_offset_mm: float
    max_bolt_offset_mm: float

    min_width_plate_mm: float
    max_width_plate_mm: float

    n_initial_samples: int

    max_bo_iters: int = 10
    n_points_per_iter: int = 1
    confidence_threshold: float = 0.75
    pam_stop_target: float = 0.97

    # Advanced optimization controls
    acq_func: str = "LVar"
    local_optimization: bool = True
    pop_size: int = 100
    n_iters: int = 1000


# ===========================================================================
# KPI
# ===========================================================================

def extract_kpi(y_nodal: np.ndarray) -> float:

    if y_nodal.ndim == 2:
        norms = np.linalg.norm(y_nodal, axis=1)
    else:
        norms = np.abs(y_nodal)

    return float(np.max(norms))


def kpi_from_true_fields(Y_fields: list) -> np.ndarray:

    return np.array([
        extract_kpi(y)
        for y in Y_fields
    ]).reshape(-1, 1)


# ===========================================================================
# Geometry
# ===========================================================================

def _run_geometry(
    modeler,
    config: OptimizationConfig,
    params: np.ndarray,
    run_dir: Path,
):

    hole_diam, hole_offset, width = (
        float(params[0]),
        float(params[1]),
        float(params[2]),
    )

    run_dir.mkdir(parents=True, exist_ok=True)

    return generate_geometry(
        modeler=modeler,
        base_scdoc=config.base_scdocx,
        plate_thickness_mm=config.current_plate_t_mm,
        bolt_radius_mm=config.current_bolt_radius_mm,
        hole_dia_mm=hole_diam,
        hole_offset_mm=hole_offset,
        width_mm=width,
        export_path=run_dir,
        file_name="geometry.scdocx",
    )


def _run_fea(app, scdoc_path: Path, run_dir: Path):
    """
    Resets app to the correct directory and runs the FEA.
    """
    reset_app(app, globals(), work_dir=run_dir)

    setup_mechanical(
        app,
        scdoc_path=scdoc_path,
        export_path=run_dir,
    )

    rst_files = find_rst_files(run_dir)
    if not rst_files:
        raise FileNotFoundError(f"No .rst found in {run_dir}. Check Mechanical solver logs.")

    return rst_files[0]


def _extract_vtu(
    rst_path: Path,
    run_dir: Path,
):

    return conver_rst_to_vtu(
        rst_path=rst_path,
        export_vtu_path=run_dir,
        file_name="volume",
        named_selection="NS_FORCE_FACES",
    )


def run_full_simulation(
    modeler,
    app,
    config: OptimizationConfig,
    params: np.ndarray,
    run_dir: Path,
    log_callback=None,
):

    hole_diam, hole_offset, width = (
        float(params[0]),
        float(params[1]),
        float(params[2]),
    )

    message = (
        f"[SIM] "
        f"diam={hole_diam:.3f} "
        f"offset={hole_offset:.3f} "
        f"width={width:.3f}"
    )

    print(message)

    if log_callback:
        log_callback(message)

    scdoc_path = _run_geometry(
        modeler,
        config,
        params,
        run_dir,
    )

    rst_path = _run_fea(
        app,
        scdoc_path,
        run_dir,
    )

    vtu_path = _extract_vtu(
        rst_path,
        run_dir,
    )

    with open(run_dir / "params.json", "w") as f:

        json.dump(
            {
                "hole_diameter": hole_diam,
                "hole_offset": hole_offset,
                "width": width,
            },
            f,
            indent=2,
        )

    return vtu_path


# ===========================================================================
# Validation
# ===========================================================================

def run_validation(
    config: OptimizationConfig,
    best_params: np.ndarray,
    app=None,
    log_callback=None,
):
    def log(msg):
        print(msg)
        if log_callback:
            log_callback(msg)

    val_dir = config.work_dir / "validation"
    val_dir.mkdir(parents=True, exist_ok=True)

    hole_diam   = float(best_params[0])
    hole_offset = float(best_params[1])
    width       = float(best_params[2])

    label = f"{hole_diam:.4f}_{hole_offset:.4f}_{width:.4f}"
    run_dir = val_dir / label

    if app is None:
        app = create_app()

    reset_app(app, globals(), work_dir=run_dir)

    log("Launching SpaceClaim for validation...")
    modeler = launch_modeler()

    log(f"[VALIDATION] diam={hole_diam:.3f} offset={hole_offset:.3f} width={width:.3f}")

    scdoc_path = _run_geometry(modeler, config, best_params, run_dir)

    setup_mechanical(app=app, scdoc_path=scdoc_path, export_path=run_dir)

    analysis    = app.Model.Analyses[0]
    camera      = app.Graphics.Camera
    solution    = analysis.Solution

    deformation = solution.AddTotalDeformation()
    stress      = solution.AddEquivalentStress()

    solution.Solve(True)

    deformation_img = run_dir / "total_deformation.png"
    app.Tree.Activate([deformation])
    camera.SetFit()
    app.helpers.export_image(deformation, deformation_img)

    stress_img = run_dir / "stress.png"
    app.Tree.Activate([stress])
    camera.SetFit()
    app.helpers.export_image(stress, stress_img)

    try:
        max_deformation = deformation.Maximum.Value
        max_stress      = stress.Maximum.Value
    except Exception:
        max_deformation = None
        max_stress      = None

    try:
        modeler.close()
    except Exception:
        pass

    return {
        "deformation_img": str(deformation_img),
        "stress_img":      str(stress_img),
        "max_deformation": max_deformation,
        "max_stress":      max_stress,
        "run_dir":         str(run_dir),
    }


# ===========================================================================
# VTU
# ===========================================================================

def read_vtu_result(vtu_path: Path):

    grid = pv.read(str(vtu_path))
    pts  = grid.points
    disp = grid.point_data["Displacement_XYZ"]

    return pts, disp


# ===========================================================================
# gmsh helper
# ===========================================================================

def generate_mesh_coords_from_params(
    modeler,
    config: OptimizationConfig,
    x_new: np.ndarray,
    geo_dir: Path,
    label: str,
    log_callback=None,
):

    geo_dir.mkdir(parents=True, exist_ok=True)

    stl_path = generate_inference_geometry(
        modeler=modeler,
        base_scdoc=config.base_scdocx,
        plate_thickness_mm=config.current_plate_t_mm,
        bolt_radius_mm=config.current_bolt_radius_mm,
        hole_dia_mm=float(x_new[0]),
        hole_offset_mm=float(x_new[1]),
        width_mm=float(x_new[2]),
        export_path=geo_dir,
        file_name=label,
    )

    stl_grid = pv.read(str(stl_path))
    coords   = stl_grid.points

    message = f"[GMSH] {coords.shape[0]} nodes generated"
    print(message)

    if log_callback:
        log_callback(message)

    return coords


# ===========================================================================
# Objective
# ===========================================================================

def objectives(x, models):

    objs = []
    lcbs = []

    for m in models:

        y_pred, l_cb, _ = m.predict(x, CI=0.6827)

        objs.append(y_pred.ravel())
        lcbs.append(l_cb.ravel())

    return objs, lcbs


# ===========================================================================
# MAIN PIPELINE
# ===========================================================================

def run_optimization(
    config: OptimizationConfig,
    progress_callback=None,
    log_callback=None,
):

    # ==========================================================
    # LOGGER
    # ==========================================================

    def log(message):
        print(message)
        if log_callback:
            log_callback(str(message))

    # ==========================================================
    # PROGRESS
    # ==========================================================

    def update_progress(message, percent):
        log(message)
        if progress_callback:
            progress_callback(message, percent)

    # ==========================================================
    # Setup
    # ==========================================================

    update_progress("Preparing working directories...", 2)

    graph_model_dir  = config.work_dir / "graph_model_weights"
    scalar_model_dir = config.work_dir / "scalar_model_weights"

    config.work_dir.mkdir(parents=True, exist_ok=True)
    graph_model_dir.mkdir(parents=True, exist_ok=True)
    scalar_model_dir.mkdir(parents=True, exist_ok=True)

    param_names = ["hole_diameter", "hole_offset", "width"]

    param_bounds = [
        [config.min_hole_diameter_mm,  config.max_hole_diameter_mm],
        [config.min_bolt_offset_mm,    config.max_bolt_offset_mm],
        [config.min_width_plate_mm,    config.max_width_plate_mm],
    ]

    param_types = ["c", "c", "c"]

    # ==========================================================
    # DOE
    # ==========================================================

    update_progress("Generating DOE samples...", 5)

    def _placeholder_obj(x, models):
        objs = []
        lcbs = []
        for m in models:
            yp, lc, _ = m.predict(x, CI=0.6827)
            objs.append(yp.ravel())
            lcbs.append(lc.ravel())
        return objs, lcbs

    doe_helper = bayesian_opt(
        bounds=param_bounds,
        types=param_types,
        obj_func=_placeholder_obj,
        acq_func="LVar",
    )

    doe_params = doe_helper.get_start_doe(config.n_initial_samples)

    df_doe = pd.DataFrame(doe_params, columns=param_names)
    df_doe.to_excel(str(config.work_dir / "doe_initial_points.xlsx"), index=False)

    # ==========================================================
    # Launch apps
    # ==========================================================

    update_progress("Launching SpaceClaim...", 10)
    modeler = launch_modeler()

    update_progress("Launching Mechanical...", 15)
    app = create_app()

    # ==========================================================
    # Initial simulations
    # ==========================================================

    update_progress("Running DOE simulations...", 20)

    initial_vtus = []

    for i, params in enumerate(doe_params):

        progress = 20 + int(((i + 1) / len(doe_params)) * 20)
        update_progress(f"DOE Simulation {i+1}/{len(doe_params)}", progress)

        label   = f"{params[0]:.4f}_{params[1]:.4f}_{params[2]:.4f}"
        run_dir = config.work_dir / "initial" / label

        vtu_path = run_full_simulation(
            modeler=modeler,
            app=app,
            config=config,
            params=params,
            run_dir=run_dir,
            log_callback=log_callback,
        )

        initial_vtus.append(vtu_path)

    # ==========================================================
    # Close modeler after DOE — fresh session for BO
    # ==========================================================

    log("Closing SpaceClaim after DOE simulations...")
    try:
        modeler.close()
        log(f"[INFO] modeler.close() failed: {e}")
    except Exception as e:
        log(f"[WARNING] modeler.close() failed: {e}")

    # ==========================================================
    # Read VTU
    # ==========================================================

    update_progress("Loading VTU results...", 45)

    initial_data_path = str(config.work_dir / "initial")

    (
        X_coords_all,
        Y_fields_raw,
        _,
        _,
        _,
        _,
        subdirs,
        _,
        _,
    ) = read_vtk(
        initial_data_path,
        pv_fname=["volume.vtu"],
        output_fnames=["Displacement_XYZ"],
        boundary_condition_fname="params.json",
        refine_downsampling=False,
        downsample_to_N="automatic",
    )

    X_global_list = []

    for sub in subdirs:
        params_file = Path(initial_data_path) / sub[0] / "params.json"
        with open(params_file) as f:
            p = json.load(f)
        X_global_list.append([p["hole_diameter"], p["hole_offset"], p["width"]])

    X_global_all  = np.array(X_global_list)
    X_coords_list = list(X_coords_all)
    Y_fields_list = list(Y_fields_raw)

    # ==========================================================
    # Train graph model
    # ==========================================================

    update_progress("Training graph model...", 55)

    graph_model = dimgp_graph_regr()

    graph_model.fit(
        X_coords=X_coords_list,
        Y=Y_fields_list,
        X_global_feat=X_global_all,
        max_epochs=500,
        max_epochs_genc=1000,
        max_epochs_glob_enc=1000,
        noise=False,
        keep_training_data=True,
        working_dir=str(graph_model_dir),
    )

    save_model_graph(graph_model, str(graph_model_dir))

    # ==========================================================
    # KPI
    # ==========================================================

    update_progress("Extracting KPIs...", 65)

    y_kpi_all    = kpi_from_true_fields(Y_fields_list)
    X_scalar_all = X_global_all.copy()

    # ==========================================================
    # Scalar model — initial full fit (done once here, then
    # updated incrementally inside the BO loop via fit_update)
    # ==========================================================

    update_progress("Training scalar surrogate...", 70)

    scalar_model = dimgp_regr()

    scalar_model.fit(
        X_scalar_all,
        y_kpi_all,
        noise=False,
        working_dir=str(scalar_model_dir),
    )

    # ==========================================================
    # BO
    # ==========================================================

    update_progress("Starting BO optimization...", 75)

    log("Launching fresh SpaceClaim for BO iterations...")
    modeler = launch_modeler()
    log("Launching fresh SpaceClaim for SIM...")
    #launching seperate modular for sim
    modeler_sim = launch_modeler()

    opt_obj = bayesian_opt(
        bounds=param_bounds,
        types=param_types,
        obj_func=objectives,
        acq_func=config.acq_func,
        pop_size=config.pop_size,
        n_iters=config.n_iters,
    )

    n_simulations_run  = config.n_initial_samples
    n_predictions_used = 0

    for bo_iter in range(config.max_bo_iters):

        iter_progress = 75 + int(((bo_iter + 1) / config.max_bo_iters) * 15)
        update_progress(
            f"BO Iteration {bo_iter+1}/{config.max_bo_iters}",
            iter_progress,
        )

        # ----------------------------------------------------------
        # FIX: scalar_model is NO LONGER cold-retrained here.
        # It is now kept alive across iterations and updated
        # incrementally with fit_update() after each real FEA,
        # exactly mirroring what the graph model does.
        # ----------------------------------------------------------

        pam_val = pam_regr(X_scalar_all, y_kpi_all, scalar_model)

        if pam_val[0] >= config.pam_stop_target:
            log(f"PAM target reached: {pam_val[0]:.4f}")
            break

        y_bo = [y_kpi_all]

        x_nexts, y_nexts, fitness = opt_obj.next_sample(
            models=[scalar_model],
            X=X_scalar_all,
            Y=y_bo,
            n_points_per_iter=config.n_points_per_iter,
            local_optimization=config.local_optimization,
        )

        for x_new in x_nexts:

            label   = f"{x_new[0]:.4f}_{x_new[1]:.4f}_{x_new[2]:.4f}"
            run_dir = config.work_dir / "bo" / f"iter{bo_iter+1}" / label

            x_new_coords = generate_mesh_coords_from_params(
                modeler=modeler,
                config=config,
                x_new=x_new,
                geo_dir=run_dir,
                label=label,
                log_callback=log_callback,
            )

            preds_with_ci = graph_model.predict(
                X_coords=[x_new_coords],
                X_global_feat=x_new.reshape(1, -1),
                CI=0.95,
            )

            conf_scores = graph_model.confidence_score(preds_with_ci)
            conf        = conf_scores[0]

            adaptive_threshold = (
                config.confidence_threshold
                + max(0.0, (0.90 - pam_val[0])) * 0.5
            )

            force_simulation = pam_val[0] < 0.85

            log(
                f"[PAM] {pam_val[0]:.4f} | "
                f"[CONFIDENCE] {conf:.4f} | "
                f"[ADAPTIVE_THRESHOLD] {adaptive_threshold:.4f} | "
                f"[FORCE_SIM] {force_simulation}"
            )

            if conf < adaptive_threshold or force_simulation:

                


                log("[ACTION] Running real FEA simulation")

                vtu_path = run_full_simulation(
                    modeler=modeler_sim,
                    app=app,
                    config=config,
                    params=x_new,
                    run_dir=run_dir,
                    log_callback=log_callback,
                )


                pts, disp = read_vtu_result(vtu_path)

                # --- Graph model incremental update (unchanged) ---
                graph_model.fit_update(
                    X_coords=[pts],
                    Y=[disp],
                    X_global_feat=x_new.reshape(1, -1),
                    max_epochs=10,
                    max_epochs_genc=50,
                    working_dir=str(graph_model_dir),
                )

                save_model_graph(graph_model, str(graph_model_dir))

                new_kpi = kpi_from_true_fields([disp])

                # --- FIX: Scalar model incremental update to match ---
                scalar_model.fit_update(
                    x_new.reshape(1, -1),
                    new_kpi,
                    working_dir=str(scalar_model_dir),
                )

                n_simulations_run += 1

            else:

                log("[ACTION] Using graph prediction")

                pred_kpi = extract_kpi(preds_with_ci[0][0])
                new_kpi  = np.array([[pred_kpi]])

                n_predictions_used += 1

            X_scalar_all = np.vstack([X_scalar_all, x_new.reshape(1, -1)])
            y_kpi_all    = np.vstack([y_kpi_all, new_kpi])
    try:
        modeler_sim.close()
    except Exception as e:
        log(f"[WAR] sim moduler did not closed due to {e}")
        pass
    # ==========================================================
    # Final
    # ==========================================================

    update_progress("Generating final results...", 95)

    scalar_model_final = dimgp_regr()

    scalar_model_final.fit(
        X_scalar_all,
        y_kpi_all,
        noise=False,
        working_dir=str(scalar_model_dir),
    )

    pam_final = pam_regr(X_scalar_all, y_kpi_all, scalar_model_final)

    best_idx   = int(np.argmin(y_kpi_all))
    best_params = X_scalar_all[best_idx]
    best_kpi    = float(y_kpi_all[best_idx])

    results_df        = pd.DataFrame(X_scalar_all, columns=param_names)
    results_df["KPI"] = y_kpi_all.ravel()

    results_path = config.work_dir / "results_all.xlsx"
    results_df.to_excel(str(results_path), index=False)

    update_progress("Optimization completed!", 100)

    # ==========================================================
    # Final logs
    # ==========================================================

    log("=" * 60)
    log("FINAL RESULTS")
    log(f"Best KPI:             {best_kpi:.6f}")
    log(f"Final PAM:            {pam_final[0]:.4f}")
    log(f"Total Simulations:    {n_simulations_run}")
    log(f"Predictions Used:     {n_predictions_used}")
    log("=" * 60)

    # ==========================================================
    # Return
    # ==========================================================

    return {
        "best_params":        best_params,
        "best_kpi":           best_kpi,
        "pam_final":          pam_final[0],
        "n_simulations_run":  n_simulations_run,
        "n_predictions_used": n_predictions_used,
        "results_excel":      str(results_path),
    }