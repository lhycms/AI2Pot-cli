"""TorchSim workflows -- generate MACE + torch-sim inputs and run batched relax/MD."""

import json
import json5
import os
import re
import sys
from typing import List, Optional

from ase import Atoms
from ase.io import read as ase_read, write as ase_write

from ai2pot_cli.menu import (
    show_numbered_menu,
    get_choice,
    show_generation_success,
    print_section,
    print_kv,
    print_sep,
    print_success,
    print_warning,
    print_error,
)
from ai2pot_cli.commands import register

DEFAULT_RELAX_INPUT_FILE = "torchsim_relax.jsonc"
DEFAULT_MD_INPUT_FILE = "torchsim_md.jsonc"
DEFAULT_STRUCTURES = "./initial_training_set"
DEFAULT_RELAXED_STRUCTURES = "./relaxed_structures"
DEFAULT_MACE_MODEL = "small"
DEFAULT_OPTIMIZER = "fire"
DEFAULT_CELL_FILTER = "frechet"
DEFAULT_MAX_RELAX_STEPS = 500
DEFAULT_FORCE_TOL = 0.02
DEFAULT_INTEGRATOR = "nvt_langevin"
DEFAULT_TIMESTEP = 0.002
DEFAULT_N_STEPS = 50
DEFAULT_TEMPERATURE = 1000.0
DEFAULT_PRESSURE = 1.0
DEFAULT_STATE_FREQUENCY = 10
DEFAULT_BATCH_SIZE = 0
RELAX_OUTPUT_DIR = "relaxed_structures"
MD_OUTPUT_DIR = "md_candidates"

INSTALL_HINT = "pip install torch-sim-atomistic"
REQUIRES = "torch, torch-sim-atomistic, mace-torch, ase"

_TEMPLATES_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "templates")
_MD_TEMPLATE_PATH = os.path.join(_TEMPLATES_DIR, "torchsim_md.jsonc")
_RELAX_TEMPLATE_PATH = os.path.join(_TEMPLATES_DIR, "torchsim_relax.jsonc")

_MENU_ITEMS = [
    (161, "Pre-Relax Input", "Generate torchsim_relax.jsonc (variable-cell relaxation)"),
    (162, "Batch MD Input", "Generate torchsim_md.jsonc for MACE + torch-sim"),
]

register(161, "ai2pot_cli.menus.preprocessing.torchsim_batch_md", "generate_torchsim_relax_input")
register(162, "ai2pot_cli.menus.preprocessing.torchsim_batch_md", "generate_torchsim_md_input")


def torchsim_batch_md_menu():
    """Sub-menu for TorchSim inputs (choice 16)."""
    while True:
        show_numbered_menu("TorchSim Batch MD", _MENU_ITEMS)
        choice = get_choice()

        from ai2pot_cli.commands import dispatch
        if dispatch(choice):
            continue

        if choice == 9:
            return
        elif choice == 0:
            print_success("Bye.")
            sys.exit(0)
        else:
            print_warning(f"Invalid option: {choice}")


# ---- Prompt helpers ----

def _ask_positive_int(prompt: str, default: int) -> int:
    while True:
        raw = input(prompt).strip()
        if not raw:
            return default
        try:
            value = int(raw)
        except ValueError:
            print_warning(f"Invalid integer: {raw}")
            continue
        if value <= 0:
            print_warning("Please enter a positive integer.")
            continue
        return value


def _ask_positive_float(prompt: str, default: float) -> float:
    while True:
        raw = input(prompt).strip()
        if not raw:
            return default
        try:
            value = float(raw)
        except ValueError:
            print_warning(f"Invalid number: {raw}")
            continue
        if value <= 0.0:
            print_warning("Please enter a positive number.")
            continue
        return value


def _ask_batch_size() -> int:
    while True:
        raw = input(
            f" Batch size (0 = all at once) [default: {DEFAULT_BATCH_SIZE}]: "
        ).strip()
        if not raw:
            return DEFAULT_BATCH_SIZE
        try:
            value = int(raw)
        except ValueError:
            print_warning(f"Invalid integer: {raw}")
            continue
        if value < 0:
            print_warning("Please enter 0 or a positive integer.")
            continue
        return value


def _ask_mace_model() -> str:
    print(" Select MACE model:")
    print("   1)  MACE-MP-0 small (default)")
    print("   2)  MACE-MPA-0 medium")
    while True:
        raw = input(" Model [1]: ").strip().lower()
        if raw in ("", "1", "small"):
            return "small"
        if raw in ("2", "medium-mpa-0"):
            return "medium-mpa-0"
        print_warning("Please enter 1 or 2.")


def _ask_structures_path(default: str = DEFAULT_STRUCTURES) -> str:
    while True:
        path = input(
            f" Structures path (.xyz or directory) [default: {default}]: "
        ).strip() or default
        if os.path.isfile(path) or os.path.isdir(path):
            return path
        print_error(f"Path not found: {path}")


def _ask_integrator() -> str:
    print(" Select integrator:")
    print("   1)  NVT Langevin (default)")
    print("   2)  NVE")
    print("   3)  NPT Langevin")
    while True:
        raw = input(" Integrator [1]: ").strip().lower()
        if raw in ("", "1", "nvt", "nvt_langevin"):
            return "nvt_langevin"
        if raw in ("2", "nve"):
            return "nve"
        if raw in ("3", "npt", "npt_langevin"):
            return "npt_langevin"
        print_warning("Please enter 1, 2 or 3.")


def _ask_relax_cell() -> str:
    print(" Relax the cell as well?")
    print("   1)  Yes, variable cell (default)")
    print("   2)  In-plane only (fix c axis, for 2D)")
    print("   3)  No, fixed cell")
    while True:
        raw = input(" Relax cell [1]: ").strip().lower()
        if raw in ("", "1", "y", "yes", "frechet"):
            return "frechet"
        if raw in ("2", "in_plane", "in-plane", "inplane"):
            return "in_plane"
        if raw in ("3", "n", "no", "none"):
            return "none"
        print_warning("Please enter 1, 2 or 3.")


def _ask_optimizer() -> str:
    print(" Select optimizer:")
    print("   1)  FIRE (default)")
    print("   2)  L-BFGS")
    print("   3)  BFGS")
    while True:
        raw = input(" Optimizer [1]: ").strip().lower()
        if raw in ("", "1", "fire"):
            return "fire"
        if raw in ("2", "lbfgs", "l-bfgs"):
            return "lbfgs"
        if raw in ("3", "bfgs"):
            return "bfgs"
        print_warning("Please enter 1, 2 or 3.")


# ---- Template rendering ----

def _render_template(text: str, literals: dict) -> str:
    """Replace the given entries while keeping the template comments."""
    for key, literal in literals.items():
        pattern = re.compile(
            rf'^(?P<indent>[ \t]*)"{key}":[ \t]*[^,\n]+(?P<comma>,?)', re.MULTILINE)
        text, count = pattern.subn(
            lambda match, k=key, v=literal:
                f'{match.group("indent")}"{k}": {v}{match.group("comma")}', text)
        if count != 1:
            raise ValueError(f'Expected exactly one "{key}" entry in the template.')
    return text


# ---- 161) Generate Pre-Relax Input ----

def generate_torchsim_relax_input(output_path: str = DEFAULT_RELAX_INPUT_FILE):
    """Write torchsim_relax.jsonc from the built-in template with the chosen settings."""
    model = _ask_mace_model()
    structures_path = _ask_structures_path()
    cell_filter = _ask_relax_cell()
    batch_size = 0 if cell_filter == "in_plane" else _ask_batch_size()
    optimizer = _ask_optimizer()
    max_steps = _ask_positive_int(
        f" Max relaxation steps [default: {DEFAULT_MAX_RELAX_STEPS}]: ",
        DEFAULT_MAX_RELAX_STEPS)
    force_tol = _ask_positive_float(
        f" Force convergence (eV/Angstrom) [default: {DEFAULT_FORCE_TOL:g}]: ",
        DEFAULT_FORCE_TOL)

    try:
        with open(_RELAX_TEMPLATE_PATH, "r") as fp:
            text = fp.read()
        text = _render_template(text, {
            "model": json.dumps(model),
            "structures_path": json.dumps(structures_path),
            "batch_size": str(batch_size),
            "optimizer": json.dumps(optimizer),
            "cell_filter": json.dumps(cell_filter),
            "max_steps": str(max_steps),
            "force_tol": f"{force_tol:g}",
        })
        with open(output_path, "w") as fp:
            fp.write(text)
    except (OSError, ValueError) as exc:
        print_error(f"Failed to write pre-relax input: {exc}")
        return

    abs_path = os.path.abspath(output_path)
    show_generation_success(
        title="TorchSim Pre-Relax Input Generated Successfully",
        output_path=abs_path,
        next_command=f"ai2pot-cli torchsim-relax --input {abs_path}",
    )
    sys.exit(0)


# ---- 162) Generate Batch MD Input ----

def generate_torchsim_md_input(output_path: str = DEFAULT_MD_INPUT_FILE):
    """Write torchsim_md.jsonc from the built-in template with the chosen MD settings."""
    model = _ask_mace_model()
    structures_path = _ask_structures_path(DEFAULT_RELAXED_STRUCTURES)
    batch_size = _ask_batch_size()
    integrator = _ask_integrator()

    temperature = None
    if integrator != "nve":
        temperature = _ask_positive_float(
            f" Temperature (K) [default: {DEFAULT_TEMPERATURE:g}]: ", DEFAULT_TEMPERATURE)

    n_steps = _ask_positive_int(
        f" MD steps [default: {DEFAULT_N_STEPS}]: ", DEFAULT_N_STEPS)

    try:
        with open(_MD_TEMPLATE_PATH, "r") as fp:
            text = fp.read()
        literals = {
            "model": json.dumps(model),
            "structures_path": json.dumps(structures_path),
            "batch_size": str(batch_size),
            "integrator": json.dumps(integrator),
            "n_steps": str(n_steps),
        }
        if temperature is not None:
            literals["temperature"] = f"{temperature:g}"
        text = _render_template(text, literals)
        with open(output_path, "w") as fp:
            fp.write(text)
    except (OSError, ValueError) as exc:
        print_error(f"Failed to write MD input: {exc}")
        return

    abs_path = os.path.abspath(output_path)
    show_generation_success(
        title="TorchSim Batch MD Input Generated Successfully",
        output_path=abs_path,
        next_command=f"ai2pot-cli torchsim-md --input {abs_path}",
    )
    sys.exit(0)


# ---- torch-sim runtime helpers ----

def _ensure_torchsim():
    try:
        import torch_sim as ts
        return ts
    except ImportError:
        print_error("torch-sim is not available.")
        print_kv("Install", INSTALL_HINT)
        print_kv("Requires", REQUIRES)
        return None


def _load_config(path: str):
    try:
        with open(path, "r") as fp:
            return json5.load(fp)
    except Exception as exc:
        print_error(f"Failed to read input {path}: {exc}")
        return None


def _resolve_device(model_cfg: dict):
    import torch
    name = str(model_cfg.get("device", "auto")).lower()
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def _resolve_dtype(model_cfg: dict):
    import torch
    if str(model_cfg.get("dtype", "float32")).lower() == "float64":
        return torch.float64
    return torch.float32


def _build_mace_model(model_cfg: dict, device):
    from mace.calculators.foundations_models import mace_mp
    from torch_sim.models.mace import MaceModel

    model_name = str(model_cfg.get("model", DEFAULT_MACE_MODEL))
    raw_model = mace_mp(model=model_name, return_raw_model=True)
    return MaceModel(model=raw_model, device=device, dtype=_resolve_dtype(model_cfg))


def _build_mace_ase_calculator(model_cfg: dict, device):
    from mace.calculators.foundations_models import mace_mp

    dtype = "float64" if str(model_cfg.get("dtype", "float32")).lower() == "float64" else "float32"
    return mace_mp(
        model=str(model_cfg.get("model", DEFAULT_MACE_MODEL)),
        device=str(device),
        default_dtype=dtype,
    )


def _resolve_optimizer(ts, name: str):
    key = str(name).lower()
    if key not in ("fire", "lbfgs", "bfgs"):
        raise ValueError(f"Unsupported optimizer: {name}")
    return getattr(ts.Optimizer, key)


def _resolve_integrator(ts, name: str):
    key = str(name).lower()
    if key not in ("nvt_langevin", "nve", "npt_langevin"):
        raise ValueError(f"Unsupported integrator: {name}")
    return getattr(ts.Integrator, key)


def _scan_structure_files(path: str) -> Optional[List[str]]:
    """Return all .xyz files under *path* (file kept as-is, directory scanned recursively)."""
    path = os.path.abspath(os.path.expanduser(path))
    if os.path.isfile(path):
        return [path]
    if not os.path.isdir(path):
        print_error(f"File or directory not found: {path}")
        return None
    files: List[str] = []
    for root, dirs, names in os.walk(path):
        dirs.sort()
        for name in sorted(names):
            if name.lower().endswith(".xyz"):
                files.append(os.path.join(root, name))
    if not files:
        print_error(f"No .xyz structures found under: {path}")
        return None
    return files


def _read_structures(files: List[str]) -> Optional[List[Atoms]]:
    structures: List[Atoms] = []
    for path in files:
        try:
            structures.extend(ase_read(path, index=":"))
        except Exception as exc:
            print_error(f"Failed to read {path}: {exc}")
            return None
    if not structures:
        print_error("No structures found in the input set.")
        return None
    return structures


def _resolve_output_path(output_dir: str, name) -> str:
    path = os.path.expanduser(str(name))
    if os.path.isabs(path) or os.path.dirname(path):
        return path
    return os.path.join(output_dir, path)


def _count_batches(count: int, batch_size: int) -> int:
    if batch_size <= 0:
        return 1
    return (count + batch_size - 1) // batch_size


def _iter_batches(items, batch_size: int):
    if batch_size <= 0:
        yield items
        return
    for start in range(0, len(items), batch_size):
        yield items[start:start + batch_size]


# ---- Batched pre-relaxation ----

def _run_relax(ts, model, structures: List[Atoms], relax_cfg: dict) -> List[Atoms]:
    optimizer = _resolve_optimizer(ts, relax_cfg.get("optimizer", DEFAULT_OPTIMIZER))
    max_steps = int(relax_cfg.get("max_steps", DEFAULT_MAX_RELAX_STEPS))
    force_tol = float(relax_cfg.get("force_tol", DEFAULT_FORCE_TOL))
    cell_filter_name = str(relax_cfg.get("cell_filter", DEFAULT_CELL_FILTER)).lower()

    kwargs = dict(system=structures, model=model, optimizer=optimizer,
                  max_steps=max_steps, pbar=True)
    if cell_filter_name not in ("none", "null", ""):
        cell_filter = getattr(ts.CellFilter, cell_filter_name, None)
        if cell_filter is not None:
            kwargs["init_kwargs"] = {"cell_filter": cell_filter}
        else:
            print_warning(
                f"Cell filter '{cell_filter_name}' is not available; keeping the cell fixed.")
    if hasattr(ts, "generate_force_convergence_fn"):
        kwargs["convergence_fn"] = ts.generate_force_convergence_fn(force_tol=force_tol)

    result = ts.optimize(**kwargs)
    relaxed = result.to_atoms() if hasattr(result, "to_atoms") else result
    if isinstance(relaxed, Atoms):
        relaxed = [relaxed]
    return list(relaxed)


def _run_relax_in_plane(model_cfg: dict, structures: List[Atoms],
                        relax_cfg: dict, device) -> List[Atoms]:
    """Relax atomic positions and the in-plane lattice; the c axis stays fixed."""
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.filters import FrechetCellFilter
    from ase.optimize import BFGS, FIRE, LBFGS
    from tqdm import tqdm

    optimizer_name = str(relax_cfg.get("optimizer", DEFAULT_OPTIMIZER)).lower()
    optimizer_cls = {"fire": FIRE, "bfgs": BFGS, "lbfgs": LBFGS}.get(optimizer_name)
    if optimizer_cls is None:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")
    max_steps = int(relax_cfg.get("max_steps", DEFAULT_MAX_RELAX_STEPS))
    force_tol = float(relax_cfg.get("force_tol", DEFAULT_FORCE_TOL))

    calculator = _build_mace_ase_calculator(model_cfg, device)
    # Voigt mask (xx, yy, zz, yz, xz, xy): in-plane strain free, c axis fixed.
    mask = (1, 1, 0, 0, 0, 1)

    relaxed: List[Atoms] = []
    pbar = tqdm(total=len(structures), desc=" Relaxing", unit="struct")
    try:
        for atoms in structures:
            work = atoms.copy()
            work.calc = calculator
            filtered = FrechetCellFilter(work, mask=mask)
            optimizer = optimizer_cls(filtered, logfile=None)
            optimizer.run(fmax=force_tol, steps=max_steps)

            results = {key: calculator.results[key]
                       for key in ("energy", "forces", "stress")
                       if key in calculator.results}
            work.calc = SinglePointCalculator(work, **results)
            relaxed.append(work)
            pbar.update(1)
    finally:
        pbar.close()
    return relaxed


def run_torchsim_relax(input_path: str):
    """Run batched variable-cell relaxation from a torchsim_relax.jsonc file."""
    ts = _ensure_torchsim()
    if ts is None:
        return

    config = _load_config(input_path)
    if config is None:
        return

    model_cfg = config.get("Model") or {}
    input_cfg = config.get("Input") or {}
    relax_cfg = config.get("Relax") or {}
    output_cfg = config.get("Output") or {}

    structures_path = str(input_cfg.get("structures_path", DEFAULT_STRUCTURES))
    batch_size = int(input_cfg.get("batch_size") or 0)
    files = _scan_structure_files(structures_path)
    if files is None:
        return
    structures = _read_structures(files)
    if structures is None:
        return
    n_batches = _count_batches(len(structures), batch_size)

    try:
        device = _resolve_device(model_cfg)
    except ImportError as exc:
        print_error(f"Missing dependency: {exc}")
        print_kv("Requires", REQUIRES)
        return

    output_dir = os.path.abspath(os.path.expanduser(
        str(output_cfg.get("output_dir", f"./{RELAX_OUTPUT_DIR}"))))
    output_path = _resolve_output_path(
        output_dir, output_cfg.get("relaxed_file") or "relaxed_structures.xyz")

    optimizer_name = str(relax_cfg.get("optimizer", DEFAULT_OPTIMIZER)).lower()
    cell_filter_name = str(relax_cfg.get("cell_filter", DEFAULT_CELL_FILTER)).lower()
    in_plane = cell_filter_name == "in_plane"
    cell_filter_display = "in_plane (c fixed)" if in_plane else cell_filter_name

    print_section("Running TorchSim Pre-Relax")
    print_kv("Input File", os.path.abspath(input_path))
    print_kv("MACE Model", str(model_cfg.get("model", DEFAULT_MACE_MODEL)))
    print_kv("Structures Path", structures_path)
    print_kv("Input Files", str(len(files)))
    print_kv("Structures", str(len(structures)))
    if in_plane:
        print_kv("Batch Size", "serial (ASE)")
    else:
        print_kv("Batch Size", "all" if batch_size <= 0 else str(batch_size))
        print_kv("Batches", str(n_batches))
    print_kv("Optimizer", optimizer_name)
    print_kv("Cell Filter", cell_filter_display)
    print_kv("Max Steps", str(relax_cfg.get("max_steps", DEFAULT_MAX_RELAX_STEPS)))
    print_kv("Force Tol", f"{float(relax_cfg.get('force_tol', DEFAULT_FORCE_TOL)):g} eV/A")
    print_kv("Device", str(device))
    print_kv("Output Dir", output_dir)
    print_sep()

    try:
        relaxed: List[Atoms] = []
        if in_plane:
            relaxed = _run_relax_in_plane(model_cfg, structures, relax_cfg, device)
        else:
            model = _build_mace_model(model_cfg, device)
            for chunk in _iter_batches(structures, batch_size):
                relaxed.extend(_run_relax(ts, model, chunk, relax_cfg))
    except ImportError as exc:
        print_error(f"Missing dependency: {exc}")
        print_kv("Requires", REQUIRES)
        return
    except Exception as exc:
        print_error(str(exc))
        return

    try:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        ase_write(output_path, relaxed, format="extxyz")
    except Exception as exc:
        print_error(f"Failed to write relaxed structures: {exc}")
        return

    print_section("Relaxed Structures Generated Successfully")
    print_kv("Output File", os.path.abspath(output_path))
    print_kv("Structures", str(len(relaxed)))
    if in_plane:
        print_kv("Batch Size", "serial (ASE)")
    else:
        print_kv("Batch Size", "all" if batch_size <= 0 else str(batch_size))
        print_kv("Batches", str(n_batches))
    print_kv("Optimizer", optimizer_name)
    print_kv("Cell Filter", cell_filter_display)
    print_kv("Force Tol", f"{float(relax_cfg.get('force_tol', DEFAULT_FORCE_TOL)):g} eV/A")
    print_kv("Max Steps", str(relax_cfg.get("max_steps", DEFAULT_MAX_RELAX_STEPS)))
    print_sep()
    print()


# ---- Batched MD ----

def _run_md(ts, model, systems: List[Atoms], md_cfg: dict,
            output_dir: str, batch_size: int):
    integrator_name = str(md_cfg.get("integrator", DEFAULT_INTEGRATOR)).lower()
    integrator = _resolve_integrator(ts, integrator_name)
    n_steps = int(md_cfg.get("n_steps", DEFAULT_N_STEPS))
    timestep = float(md_cfg.get("timestep", DEFAULT_TIMESTEP))
    state_frequency = int(
        md_cfg.get("state_frequency", DEFAULT_STATE_FREQUENCY) or 0)

    os.makedirs(output_dir, exist_ok=True)
    filenames = [os.path.join(output_dir, f"traj_{index:05d}.h5md")
                 for index in range(len(systems))]

    final_states = []
    offset = 0
    for chunk in _iter_batches(systems, batch_size):
        chunk_filenames = filenames[offset:offset + len(chunk)]
        offset += len(chunk)

        kwargs = dict(system=chunk, model=model, n_steps=n_steps,
                      timestep=timestep, integrator=integrator)
        if integrator_name != "nve":
            temperature = md_cfg.get("temperature")
            kwargs["temperature"] = float(
                DEFAULT_TEMPERATURE if temperature is None else temperature)
        if integrator_name == "npt_langevin":
            pressure = md_cfg.get("pressure")
            kwargs["pressure"] = float(DEFAULT_PRESSURE if pressure is None else pressure)
        if state_frequency > 0:
            kwargs["trajectory_reporter"] = dict(
                filenames=chunk_filenames, state_frequency=state_frequency)
        final_states.append(ts.integrate(**kwargs))

    return final_states, filenames, state_frequency


def _write_candidates(ts, final_states, filenames: List[str],
                      state_frequency: int, output_path: str) -> int:
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    count = 0
    if state_frequency > 0:
        for filename in filenames:
            with ts.TorchSimTrajectory(filename) as traj:
                n_frames = len(traj.get_steps("positions"))
                for frame in range(n_frames):
                    ase_write(output_path, traj.get_atoms(frame=frame),
                              format="extxyz", append=(count > 0))
                    count += 1
    else:
        for final_state in final_states:
            final_atoms = final_state.to_atoms()
            if isinstance(final_atoms, Atoms):
                final_atoms = [final_atoms]
            for atoms in final_atoms:
                ase_write(output_path, atoms, format="extxyz", append=(count > 0))
                count += 1
    return count


def run_torchsim_batch_md(input_path: str):
    """Run batched torch-sim MD from a torchsim_md.jsonc file."""
    ts = _ensure_torchsim()
    if ts is None:
        return

    config = _load_config(input_path)
    if config is None:
        return

    model_cfg = config.get("Model") or {}
    input_cfg = config.get("Input") or {}
    md_cfg = config.get("MD") or {}
    output_cfg = config.get("Output") or {}

    structures_path = str(input_cfg.get("structures_path", DEFAULT_RELAXED_STRUCTURES))
    batch_size = int(input_cfg.get("batch_size") or 0)
    files = _scan_structure_files(structures_path)
    if files is None:
        return
    structures = _read_structures(files)
    if structures is None:
        return
    systems = structures
    n_batches = _count_batches(len(systems), batch_size)

    try:
        device = _resolve_device(model_cfg)
    except ImportError as exc:
        print_error(f"Missing dependency: {exc}")
        print_kv("Requires", REQUIRES)
        return

    output_dir = os.path.abspath(os.path.expanduser(
        str(output_cfg.get("output_dir", f"./{MD_OUTPUT_DIR}"))))
    output_path = _resolve_output_path(
        output_dir, output_cfg.get("candidates_file") or "md_candidates.xyz")

    integrator_name = str(md_cfg.get("integrator", DEFAULT_INTEGRATOR)).lower()
    timestep = float(md_cfg.get("timestep", DEFAULT_TIMESTEP))
    n_steps = int(md_cfg.get("n_steps", DEFAULT_N_STEPS))
    state_frequency = int(
        md_cfg.get("state_frequency", DEFAULT_STATE_FREQUENCY) or 0)

    print_section("Running TorchSim Batch MD")
    print_kv("Input File", os.path.abspath(input_path))
    print_kv("MACE Model", str(model_cfg.get("model", DEFAULT_MACE_MODEL)))
    print_kv("Structures Path", structures_path)
    print_kv("Input Files", str(len(files)))
    print_kv("Structures", str(len(structures)))
    print_kv("Systems", str(len(systems)))
    print_kv("Batch Size", "all" if batch_size <= 0 else str(batch_size))
    print_kv("Batches", str(n_batches))
    print_kv("Integrator", integrator_name)
    if integrator_name != "nve":
        temperature = md_cfg.get("temperature")
        print_kv("Temperature", f"{float(DEFAULT_TEMPERATURE if temperature is None else temperature):g} K")
    if integrator_name == "npt_langevin":
        pressure = md_cfg.get("pressure")
        print_kv("Pressure", f"{float(DEFAULT_PRESSURE if pressure is None else pressure):g} bar")
    print_kv("Timestep", f"{timestep:g} ps")
    print_kv("MD Steps", str(n_steps))
    print_kv("Save Interval", f"{state_frequency} steps")
    print_kv("Device", str(device))
    print_kv("Output Dir", output_dir)
    print_sep()

    try:
        model = _build_mace_model(model_cfg, device)
        final_states, filenames, state_frequency = _run_md(
            ts, model, systems, md_cfg, output_dir, batch_size)
    except ImportError as exc:
        print_error(f"Missing dependency: {exc}")
        print_kv("Requires", REQUIRES)
        return
    except Exception as exc:
        print_error(str(exc))
        return

    try:
        n_candidates = _write_candidates(
            ts, final_states, filenames, state_frequency, output_path)
    except Exception as exc:
        print_error(f"Failed to write candidate structures: {exc}")
        return

    if n_candidates == 0:
        print_warning("MD produced no candidate frames.")
        return

    print_section("MD Candidate Structures Generated Successfully")
    print_kv("Output File", os.path.abspath(output_path))
    print_kv("Candidates", str(n_candidates))
    print_kv("Systems", str(len(systems)))
    print_kv("Batch Size", "all" if batch_size <= 0 else str(batch_size))
    print_kv("Batches", str(n_batches))
    print_kv("Ensemble", integrator_name)
    if integrator_name != "nve":
        temperature = md_cfg.get("temperature")
        print_kv("Temperature", f"{float(DEFAULT_TEMPERATURE if temperature is None else temperature):g} K")
    print_kv("Timestep", f"{timestep:g} ps")
    print_kv("MD Steps", str(n_steps))
    print_kv("Save Interval", f"{state_frequency} steps")
    print_kv("Trajectories", output_dir)
    print_sep()
    print()
