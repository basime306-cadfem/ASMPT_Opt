import queue
import threading
from pathlib import Path

import streamlit as st

from optimization_pipeline import (
    OptimizationConfig,
    run_optimization,
    run_validation,
)

# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="AI-Driven Simulation Optimization App",
    layout="wide",
)

st.title("AI-Driven Simulation Optimization")

# ==========================================================
# SESSION STATE
# ==========================================================

if "running" not in st.session_state:
    st.session_state.running = False

if "working_directory_path" not in st.session_state:
    st.session_state.working_directory_path = ""

# ==========================================================
# FOLDER PICKER HELPER
# ==========================================================

def _pick_folder(result_queue: queue.Queue) -> None:
    """Open a native OS folder-picker dialog via tkinter.

    Runs in a background thread so it does not block Streamlit's
    main thread.  The selected path (or empty string on cancel /
    error) is pushed onto *result_queue*.
    """
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()                         # hide the empty root window
        root.wm_attributes("-topmost", True)    # bring dialog to front
        folder = filedialog.askdirectory(title="Select Working Directory")
        root.destroy()
        result_queue.put(folder or "")
    except Exception:
        result_queue.put("")


# ==========================================================
# INPUTS
# ==========================================================

st.header("Input Parameters")

# 1. Native Drag & Drop File Uploader for SCDOCX
st.caption("Select Base SCDOCX File")
uploaded_file = st.file_uploader(
    "Drag and drop file here",
    type=["scdocx"],
    help="Limit 200MB per file • SCDOCX",
    label_visibility="collapsed",
)

# 2. Side-by-side Aligned Working Directory Input
st.caption("Working Directory")
dir_col1, dir_col2 = st.columns([0.85, 0.15], vertical_alignment="bottom")

with dir_col1:
    # No key= here — value= is the only controller so we can freely
    # update st.session_state.working_directory_path before st.rerun().
    work_dir = st.text_input(
        "Working Directory Path Input",
        value=st.session_state.working_directory_path,
        label_visibility="collapsed",
    )
    # Sync manual edits back into the buffer
    st.session_state.working_directory_path = work_dir

with dir_col2:
    if st.button("Browse Folder", use_container_width=True):
        q: queue.Queue = queue.Queue()
        t = threading.Thread(target=_pick_folder, args=(q,), daemon=True)
        t.start()
        t.join(timeout=60)  # wait up to 60 s for the user to choose

        picked = q.get_nowait() if not q.empty() else ""
        if picked:
            # Safe to write here — no widget owns this key
            st.session_state.working_directory_path = picked
            st.rerun()
        else:
            st.warning("No folder selected or folder picker is unavailable.")

# ==========================================================
# CURRENT GEOMETRY
# ==========================================================

st.subheader("Current Geometry")

col1, col2 = st.columns(2)

with col1:
    current_bolt_radius_mm = st.number_input(
        "Current Bolt Radius (mm)",
        value=0.0,
    )

with col2:
    current_plate_t_mm = st.number_input(
        "Current Plate Thickness (mm)",
        value=0.0,
    )

# ==========================================================
# PARAMETER BOUNDS
# ==========================================================

st.subheader("Parameter Bounds")

col1, col2 = st.columns(2)

with col1:
    min_hole = st.number_input(
        "Min Hole Diameter",
        value=0.0,
    )

    min_offset = st.number_input(
        "Min Bolt Offset",
        value=0.0,
    )

    min_width = st.number_input(
        "Min Width Increment",
        value=0.0,
    )

with col2:
    max_hole = st.number_input(
        "Max Hole Diameter",
        value=0.0,
    )

    max_offset = st.number_input(
        "Max Bolt Offset",
        value=0.0,
    )

    max_width = st.number_input(
        "Max Width Increment",
        value=0.0,
    )

# ==========================================================
# DOE
# ==========================================================

n_initial_samples = st.number_input(
    "Initial DOE Samples",
    min_value=1,
    value=1,
)

# ==========================================================
# ADVANCED OPTIMIZATION CONTROL
# ==========================================================

st.divider()

advanced_enabled = st.toggle(
    "Activate Advanced Optimization Control",
    value=False,
)

# Defaults
acq_func = "LVar"
local_optimization = True
pop_size = 100
n_iters = 1000
confidence_threshold = 0.75
pam_stop_target = 0.97
n_points_per_iter = 1

if advanced_enabled:
    with st.expander(
        "Advanced Optimization Settings",
        expanded=True,
    ):
        acq_func = st.selectbox(
            "Acquisition Function",
            options=[
                "LVar", "Var", "SEI", "EI", "qLogEI", "NEI",
                "PI", "LCB", "UCB", "MVE", "Hedge", "Mean", "Mean_conf",
            ],
            index=0,
            help="LVar: local variance (best for multi-modal)....",
        )

        local_optimization = st.selectbox(
            "Local Optimization",
            options=[True, False],
            index=0,
            format_func=lambda x: "Enabled" if x else "Disabled",
        )

        adv_col1, adv_col2 = st.columns(2)

        with adv_col1:
            pop_size = st.number_input(
                "Population Size (pop_size)",
                min_value=10, max_value=10000, value=100, step=10,
            )
            confidence_threshold = st.number_input(
                "Confidence Threshold",
                min_value=0.0, max_value=1.0, value=0.75, step=0.01,
                format="%.2f",
            )
            n_points_per_iter = st.number_input(
                "Multipoint Sampling (n_points_per_iter)",
                min_value=1, max_value=20, value=1, step=1,
            )

        with adv_col2:
            n_iters = st.number_input(
                "Optimizer Iterations (n_iters)",
                min_value=100, max_value=50000, value=1000, step=100,
            )
            pam_stop_target = st.number_input(
                "PAM Stop Target",
                min_value=0.0, max_value=1.0, value=0.97, step=0.01,
                format="%.2f",
            )

# ==========================================================
# LOG OPTION
# ==========================================================

show_logs = st.checkbox(
    "Show Live Logs",
    value=True,
)

run_validation_after = st.checkbox(
    "Validate Optimized Result",
    value=False,
    help="After optimization completes, run a full FEA on the best parameters...",
)

# ==========================================================
# START BUTTON
# ==========================================================

if st.button(
    "Start Optimization",
    disabled=st.session_state.running,
):
    # Use the most up-to-date value from session state (covers both
    # manual typing and the Browse Folder picker path).
    resolved_work_dir = st.session_state.working_directory_path.strip()

    if not uploaded_file or not resolved_work_dir:
        st.error(
            "Please upload an SCDOCX file and specify a valid "
            "Working Directory before running optimization."
        )
    else:
        st.session_state.running = True

        temp_input_path = Path(resolved_work_dir) / uploaded_file.name
        with open(temp_input_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        config = OptimizationConfig(
            base_scdocx=temp_input_path,
            work_dir=Path(resolved_work_dir),
            current_bolt_radius_mm=current_bolt_radius_mm,
            current_plate_t_mm=current_plate_t_mm,
            min_hole_diameter_mm=min_hole,
            max_hole_diameter_mm=max_hole,
            min_bolt_offset_mm=min_offset,
            max_bolt_offset_mm=max_offset,
            min_width_plate_mm=min_width,
            max_width_plate_mm=max_width,
            n_initial_samples=n_initial_samples,
            acq_func=acq_func,
            local_optimization=local_optimization,
            pop_size=pop_size,
            n_iters=n_iters,
            confidence_threshold=confidence_threshold,
            pam_stop_target=pam_stop_target,
            n_points_per_iter=n_points_per_iter,
        )

        # ======================================================
        # UI PLACEHOLDERS
        # ======================================================
        progress_bar = st.progress(0)
        status_text = st.empty()
        logs = []
        log_container = st.empty()

        def update_progress(message, percent):
            status_text.info(message)
            progress_bar.progress(percent)

        def update_logs(message):
            logs.append(str(message))
            if show_logs:
                log_container.code("\n".join(logs), language="text")

        # ======================================================
        # RUN PIPELINE
        # ======================================================
        try:
            with st.spinner("Optimization running..."):
                results = run_optimization(
                    config=config,
                    progress_callback=update_progress,
                    log_callback=update_logs,
                )

            st.success("Optimization Completed!")
            st.header("Results")

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Best KPI", f"{results['best_kpi']:.6f}")
            with col2:
                st.metric("Final PAM", f"{results['pam_final']:.4f}")
            with col3:
                st.metric("FEA Simulations", results["n_simulations_run"])

            st.subheader("Best Parameters")
            best_params = results["best_params"]
            st.json(
                {
                    "hole_diameter": float(best_params[0]),
                    "hole_offset": float(best_params[1]),
                    "width": float(best_params[2]),
                }
            )

            st.subheader("Results File")
            st.write(results["results_excel"])

            # ==============================================
            # VALIDATION BLOCK
            # ==============================================
            if run_validation_after:
                st.header("Validation")
                st.info("Running full FEA on best parameters...")

                val_logs = []
                val_log_container = st.empty()

                def update_val_logs(message):
                    val_logs.append(str(message))
                    if show_logs:
                        val_log_container.code(
                            "\n".join(val_logs), language="text"
                        )

                with st.spinner("Validation simulation running..."):
                    val_results = run_validation(
                        config=config,
                        best_params=results["best_params"],
                        log_callback=update_val_logs,
                    )

                st.success("Validation completed!")

                if (
                    val_results["max_deformation"] is not None
                    or val_results["max_stress"] is not None
                ):
                    vcol1, vcol2 = st.columns(2)
                    with vcol1:
                        if val_results["max_deformation"] is not None:
                            st.metric(
                                "Max Total Deformation",
                                f"{val_results['max_deformation']:.6f}",
                            )
                    with vcol2:
                        if val_results["max_stress"] is not None:
                            st.metric(
                                "Max Equivalent Stress",
                                f"{val_results['max_stress']:.4f}",
                            )

                st.subheader("Total Deformation")
                deformation_path = Path(val_results["deformation_img"])
                if deformation_path.exists():
                    st.image(
                        str(deformation_path),
                        caption="Total Deformation",
                        use_container_width=True,
                    )

                st.subheader("Equivalent Stress")
                stress_path = Path(val_results["stress_img"])
                if stress_path.exists():
                    st.image(
                        str(stress_path),
                        caption="Equivalent Stress",
                        use_container_width=True,
                    )

        except Exception as e:
            st.error(f"Optimization Failed:\n\n{e}")
            import traceback

            st.code(traceback.format_exc(), language="python")
        finally:
            st.session_state.running = False