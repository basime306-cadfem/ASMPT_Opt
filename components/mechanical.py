from ansys.mechanical.core import App
from pathlib import Path

# Global variable to track the single allowed instance
_GLOBAL_MECHANICAL_APP = None

def create_app() -> App:
    """
    Returns the single embedded Mechanical App instance.
    Prevents 'Cannot have more than one embedded mechanical instance!'
    """
    global _GLOBAL_MECHANICAL_APP
    if _GLOBAL_MECHANICAL_APP is None:
        _GLOBAL_MECHANICAL_APP = App(globals=globals())
    return _GLOBAL_MECHANICAL_APP

def reset_app(app: App, caller_globals: dict, work_dir: Path = None) -> None:
    """
    Clears the session and sets the project directory via save_as.
    This ensures solver files (.rst, .log) are saved in the project folder.
    """
    app.new()
    app.update_globals(caller_globals)
    
    if work_dir:
        work_dir.mkdir(parents=True, exist_ok=True)
        # Fix: Using save_as instead of the read-only ProjectDirectory property
        init_path = work_dir / "session_init.mechdat"
        app.save_as(str(init_path), overwrite = True)

def setup_mechanical(app: App, scdoc_path: Path, export_path: Path) -> Path:
    """
    Imports geometry, meshes, solves, and saves the final mechdat.
    """
    export_path.mkdir(parents=True, exist_ok=True)
    
    # Import geometry
    app.helpers.import_geometry(
        str(scdoc_path), process_named_selections=True, named_selection_key="NS"
    )

    model = app.Model

    # Material assignment
    material_asg = model.Materials.AddMaterialAssignment()
    material_asg.Material = "Structural Steel"
    material_asg.Location = app.ExtAPI.DataModel.GetObjectsByName("NS_MAIN_BODY")[0]

    # Mesh
    mesh = model.Mesh
    mesh.ElementSize = Quantity(2.5, "mm") 
    mesh.GenerateMesh()

    # Static structural analysis
    analysis = model.AddStaticStructuralAnalysis()
    
    fixed_support = analysis.AddFixedSupport()
    fixed_support.Location = app.ExtAPI.DataModel.GetObjectsByName("NS_BOLT_FACES")[0]

    force = analysis.AddForce()
    force.Location = app.ExtAPI.DataModel.GetObjectsByName("NS_FORCE_FACES")[0]
    force.DefineBy = LoadDefineBy.Components
    force.ZComponent.Output.SetDiscreteValue(0, Quantity(750, "N"))

    # Solution
    solution = analysis.Solution
    solution.AddTotalDeformation()
    solution.AddEquivalentStress()
    
    solution.Solve(True)

    # Save project - this ensures the .rst is associated with this directory
    mechdat_path = export_path / "analysis.mechdat"
    app.save_as(str(mechdat_path), overwrite=True)
    return mechdat_path