"""AI2Pot-active Plugin -- thin wrappers around the ai2pot_active package."""

import importlib
import os
import sys
from typing import List, Optional

import numpy as np
from ase.data import chemical_symbols as _ELEMENT_SYMBOLS
from ase.io import iread, read as ase_read, write as ase_write
from tqdm import tqdm

from ai2pot_cli.menu import (
    show_numbered_menu,
    get_choice,
    print_section,
    print_success,
    print_warning,
    print_error,
    print_kv,
    print_sep,
)
from ai2pot_cli.commands import register

_PLUGIN_PACKAGE = "ai2pot_active"
_PLUGIN_SOURCE_ENV = "AI2POT_ACTIVE_SOURCE"
_PLUGIN_REQUIRES = "ase, icet, scikit-learn, numpy"

OUTPUT_DIR = "initial_training_set"
DEFAULT_CUTOFFS = "8.0,6.0,4.0"
DEFAULT_MAX_REPEAT = 6
DEFAULT_MAX_NATOMS = 150
DEFAULT_NUM_STRUCTURES = 1000
DEFAULT_STRUCTURES_OUT = "substitution_structures.xyz"
DEFAULT_STRUCTURES_PATH = f"./{OUTPUT_DIR}/{DEFAULT_STRUCTURES_OUT}"
DEFAULT_N_SELECT = 50
DEFAULT_N_COMPONENTS = 2
DEFAULT_SEED = 42

_MENU_ITEMS = [
    (151, "Create Doped Structure Set", "Random species occupation of a primitive cell"),
    (152, "Sample with FPS", "PCA + farthest-point sampling of cluster vectors"),
    (153, "Sample with Random", "Random sampling of cluster vectors"),
    (154, "Select with Annealing", "QR + simulated annealing structure selection"),
]

register(151, "ai2pot_cli.menus.preprocessing.ai2pot_active_learning", "generate_doped_structures")
register(152, "ai2pot_cli.menus.preprocessing.ai2pot_active_learning", "select_with_fps")
register(153, "ai2pot_cli.menus.preprocessing.ai2pot_active_learning", "select_with_random")
register(154, "ai2pot_cli.menus.preprocessing.ai2pot_active_learning", "select_with_annealing")


def ai2pot_active_learning_menu():
    """Sub-menu for AI2Pot-active Plugin (choice 15)."""
    while True:
        show_numbered_menu("AI2Pot-active Plugin", _MENU_ITEMS)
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


# ---- Plugin loading ----

def _ensure_plugin_importable() -> bool:
    """Import the ai2pot_active package, optionally from $AI2POT_ACTIVE_SOURCE."""
    try:
        importlib.import_module(_PLUGIN_PACKAGE)
        return True
    except ImportError:
        pass

    source = os.environ.get(_PLUGIN_SOURCE_ENV, "").strip()
    if source:
        source = os.path.abspath(os.path.expanduser(source))
        if os.path.basename(source.rstrip(os.sep)) == _PLUGIN_PACKAGE:
            source = os.path.dirname(source)
        if source not in sys.path:
            sys.path.insert(0, source)
        importlib.invalidate_caches()
        try:
            importlib.import_module(_PLUGIN_PACKAGE)
            return True
        except ImportError:
            pass

    print_error("AI2Pot-active plugin is not available.")
    print_kv("Install", "pip install -e /path/to/AI2Pot-active")
    print_kv("Or set", f"{_PLUGIN_SOURCE_ENV}=/path/to/AI2Pot-active")
    print_kv("Requires", _PLUGIN_REQUIRES)
    return False


def _import_from_plugin(module_name: str, name: str):
    """Import *name* from a plugin module; prints a hint and returns None on failure."""
    if not _ensure_plugin_importable():
        return None
    try:
        module = importlib.import_module(module_name)
        return getattr(module, name)
    except Exception as exc:
        print_error(f"Failed to load {name} from {module_name}: {exc}")
        print_kv("Requires", _PLUGIN_REQUIRES)
        return None


# ---- Input helpers ----

def _prepare_output_dir() -> str:
    """Create (if needed) and return the output directory for the active-learning workflow."""
    output_dir = os.path.abspath(OUTPUT_DIR)
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def _resolve_output_path(output_dir: str, user_input: str, default_name: str) -> str:
    """Resolve an output name under *output_dir*; paths with a directory part are kept as given."""
    path = os.path.expanduser(user_input or default_name)
    if os.path.isabs(path) or os.path.dirname(path):
        return path
    return os.path.join(output_dir, path)


def _ask_existing_file(prompt: str, default: Optional[str] = None) -> Optional[str]:
    path = input(prompt).strip() or default
    if not path:
        print_warning("No file path provided.")
        return None
    if not os.path.isfile(path):
        print_error(f"File not found: {path}")
        return None
    return path


def _ask_int(prompt: str, default: int, minimum: Optional[int] = None) -> Optional[int]:
    text = input(prompt).strip()
    if not text:
        return default
    try:
        value = int(text)
    except ValueError:
        print_error(f"Invalid integer: {text}")
        return None
    if minimum is not None and value < minimum:
        print_error(f"Value must be >= {minimum}: {value}")
        return None
    return value


def _ask_cutoffs() -> Optional[List[float]]:
    text = input(
        f" Cluster cutoffs (pairs,triplets,...) [default: {DEFAULT_CUTOFFS}]: "
    ).strip() or DEFAULT_CUTOFFS
    try:
        cutoffs = [float(item) for item in text.replace(";", ",").split(",") if item.strip()]
    except ValueError:
        print_error(f"Invalid cutoff list: {text}")
        return None
    if not cutoffs or any(cutoff <= 0.0 for cutoff in cutoffs):
        print_error(f"Invalid cutoff list: {text}")
        return None
    return cutoffs


def _read_primitive(path: str):
    try:
        iterator = iread(path)
        atoms = next(iterator)
        try:
            next(iterator)
        except StopIteration:
            pass
        else:
            print_error(
                "Primitive cell must be a single structure, but this file contains "
                "multiple frames (looks like a structure set).")
            print_error("Use the undoped host cell, e.g. the input structure used to create the set.")
            return None
    except Exception as exc:
        print_error(f"Failed to read primitive cell: {exc}")
        return None
    if not all(atoms.pbc):
        print_error("Primitive cell must be periodic (cell vectors are required).")
        return None
    return atoms


def _ask_allowed_species(atoms) -> Optional[List[List[str]]]:
    host_symbols = atoms.get_chemical_symbols()
    print(" Allowed species per site (comma-separated; 'X' = vacancy; e.g. Ta,Re).")
    allowed_species: List[List[str]] = []
    for index, host in enumerate(host_symbols):
        text = input(f"   Site {index} ({host}) [empty = {host}]: ").strip()
        species = [item.strip().capitalize() for item in text.split(",") if item.strip()] or [host]
        invalid = [symbol for symbol in species if symbol not in _ELEMENT_SYMBOLS]
        if invalid:
            print_error(f"Invalid species for site {index}: {text or host}")
            return None
        if len(set(species)) != len(species):
            print_error(f"Duplicate species for site {index}: {text}")
            return None
        allowed_species.append(species)
    if not any(len(species) > 1 for species in allowed_species):
        print_error("At least one site must list more than one species.")
        return None
    return allowed_species


def _ask_structural_parameters():
    """Ask for the primitive structure, allowed species and cutoffs."""
    primitive_path = _ask_existing_file(" Primitive cell path (any ASE-readable format): ")
    if not primitive_path:
        return None
    primitive = _read_primitive(primitive_path)
    if primitive is None:
        return None

    allowed_species = _ask_allowed_species(primitive)
    if allowed_species is None:
        return None

    cutoffs = _ask_cutoffs()
    if cutoffs is None:
        return None
    return primitive_path, primitive, cutoffs, allowed_species


def _ask_candidate_structures():
    """Ask for the candidate structure set and read all frames."""
    structures_path = _ask_existing_file(
        f" Candidate structures path (.xyz) [default: {DEFAULT_STRUCTURES_PATH}]: ",
        DEFAULT_STRUCTURES_PATH,
    )
    if not structures_path:
        return None
    try:
        structures = ase_read(structures_path, index=":")
    except Exception as exc:
        print_error(f"Failed to read candidate structures: {exc}")
        return None
    if not structures:
        print_error("Candidate structure set is empty.")
        return None
    return structures_path, structures


def _build_cluster_space(primitive, cutoffs, allowed_species):
    try:
        from icet import ClusterSpace
    except Exception as exc:
        print_error(f"Failed to import icet: {exc}")
        print_kv("Requires", _PLUGIN_REQUIRES)
        return None
    try:
        return ClusterSpace(primitive, cutoffs, allowed_species)
    except Exception as exc:
        print_error(str(exc))
        return None


def _compute_cluster_vectors(cluster_space, structures, desc: str) -> np.ndarray:
    features_list = []
    chunk_size = max(1, len(structures) // 100)
    pbar = tqdm(total=len(structures), desc=desc, unit="struct")
    try:
        for start in range(0, len(structures), chunk_size):
            chunk = structures[start:start + chunk_size]
            features_list.append(
                np.array([cluster_space.get_cluster_vector(atoms) for atoms in chunk]))
            pbar.update(len(chunk))
    finally:
        pbar.close()
    return np.concatenate(features_list, axis=0)


# ---- 151) Generate Doped Structures ----

def generate_doped_structures():
    output_dir = _prepare_output_dir()

    params = _ask_structural_parameters()
    if params is None:
        return
    primitive_path, primitive, cutoffs, allowed_species = params

    dimensional = input(" Dimensionality (2D/3D) [default: 2D]: ").strip().lower()
    if dimensional in ("", "2d", "2"):
        is_3d = False
        generator_name = "StructureGenerator2D"
    elif dimensional in ("3d", "3"):
        is_3d = True
        generator_name = "StructureGenerator3D"
    else:
        print_warning(f"Invalid dimensionality: {dimensional}")
        return

    max_repeat = _ask_int(
        f" Max supercell repeat [default: {DEFAULT_MAX_REPEAT}]: ",
        DEFAULT_MAX_REPEAT, minimum=1)
    if max_repeat is None:
        return
    max_natoms = _ask_int(
        f" Max atoms per structure [default: {DEFAULT_MAX_NATOMS}]: ",
        DEFAULT_MAX_NATOMS, minimum=1)
    if max_natoms is None:
        return
    num_structures = _ask_int(
        f" Number of structures [default: {DEFAULT_NUM_STRUCTURES}]: ",
        DEFAULT_NUM_STRUCTURES, minimum=1)
    if num_structures is None:
        return

    seed_text = input(" Random seed [optional]: ").strip()
    seed: Optional[int] = None
    if seed_text:
        try:
            seed = int(seed_text)
        except ValueError:
            print_error(f"Invalid seed: {seed_text}")
            return

    output_path = _resolve_output_path(
        output_dir,
        input(f" Output file [default: {DEFAULT_STRUCTURES_PATH}]: ").strip(),
        DEFAULT_STRUCTURES_OUT,
    )
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    generator_cls = _import_from_plugin(
        "ai2pot_active.gen.atom_substitution", generator_name)
    save_structures = _import_from_plugin(
        "ai2pot_active.io.output", "save_structures_to_xyz")
    if generator_cls is None or save_structures is None:
        return

    print_section("Running AI2Pot-active")
    print_kv("Generator", generator_name)
    print_kv("Primitive Cell", primitive_path)
    print_kv("Sites", f"{len(primitive)} ({' '.join(primitive.get_chemical_symbols())})")
    print_kv("Allowed Species", " | ".join(",".join(species) for species in allowed_species))
    print_kv("Cutoffs", ", ".join(f"{cutoff:g}" for cutoff in cutoffs))
    print_kv("Max Repeat", str(max_repeat))
    print_kv("Max Atoms", str(max_natoms))
    print_kv("Seed", "none" if seed is None else str(seed))
    print_kv("Output Dir", output_dir)
    print_sep()

    if seed is not None:
        np.random.seed(seed)

    pbar = None
    try:
        generator = generator_cls(
            primitive_structure_path=primitive_path,
            cutoffs=cutoffs,
            chemical_symbols=allowed_species,
            max_repeat=max_repeat,
            max_natoms=max_natoms,
        )
        structures = []
        chunk_size = max(1, num_structures // 100)
        pbar = tqdm(total=num_structures, desc=" Generating", unit="struct")
        while len(structures) < num_structures:
            batch_size = min(chunk_size, num_structures - len(structures))
            structures.extend(generator.dope(num_structures=batch_size))
            pbar.update(batch_size)
        save_structures(structures, output_path)
    except Exception as exc:
        print_error(str(exc))
        return
    finally:
        if pbar is not None:
            pbar.close()

    print_section("Doped Structure Set Created Successfully")
    print_kv("Output File", os.path.abspath(output_path))
    print_kv("Structures", str(len(structures)))
    print_kv("Format", "extxyz")
    print_sep()
    print()

    sys.exit(0)


# ---- 152/153) FPS / Random sampling ----

def _plot_selection_projection(
    features: np.ndarray,
    indices: np.ndarray,
    output_path: str,
    label: str,
    color: str,
):
    """PCA projection of the descriptors with the selected structures highlighted."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA

    plt.rcParams.update({
        "font.size": 18,
        "axes.labelsize": 20,
        "axes.titlesize": 20,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "legend.fontsize": 16,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })

    n_components = min(2, features.shape[0], features.shape[1])
    if n_components < 2:
        raise ValueError("need at least 2 structures and 2 descriptor features")

    pca = PCA(n_components=2)
    projected = pca.fit_transform(features)
    explained = pca.explained_variance_ratio_ * 100.0

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(projected[:, 0], projected[:, 1], s=30, c="#999999", alpha=0.35,
               edgecolors="none", label="Dataset")
    if indices.size:
        ax.scatter(projected[indices, 0], projected[indices, 1], s=60,
                   c=color, edgecolors="black", linewidths=0.4,
                   label=label)
    ax.set_xlabel(f"PC 1 ({explained[0]:.1f}%)")
    ax.set_ylabel(f"PC 2 ({explained[1]:.1f}%)")
    ax.legend(framealpha=0.35)

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def _plot_condition_trajectory(traj, output_path: str):
    """Condition number vs. accepted annealing trials."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 18,
        "axes.labelsize": 20,
        "axes.titlesize": 20,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })

    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.plot(traj, color="#0072B2", linewidth=1.5)
    ax.set_xlabel("Accepted trials")
    ax.set_ylabel("Condition number")

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def select_with_fps():
    _select_structures("fps")


def select_with_random():
    _select_structures("random")


def _select_structures(method: str):
    is_fps = method == "fps"
    output_dir = _prepare_output_dir()

    params = _ask_structural_parameters()
    if params is None:
        return
    primitive_path, primitive, cutoffs, allowed_species = params

    candidates = _ask_candidate_structures()
    if candidates is None:
        return
    structures_path, structures = candidates

    n_select = _ask_int(
        f" Number of structures to select [default: {DEFAULT_N_SELECT}]: ",
        DEFAULT_N_SELECT, minimum=1)
    if n_select is None:
        return

    seed_text = input(f" Random seed [default: {DEFAULT_SEED}]: ").strip().lower()
    seed: Optional[int]
    if seed_text in ("none",):
        seed = None
    elif not seed_text:
        seed = DEFAULT_SEED
    else:
        try:
            seed = int(seed_text)
        except ValueError:
            print_error(f"Invalid seed: {seed_text}")
            return

    prefix = _resolve_output_path(
        output_dir,
        input(f" Output prefix [default: ./{OUTPUT_DIR}/{method}_selection]: ").strip(),
        f"{method}_selection",
    )

    if is_fps:
        sampler_cls = _import_from_plugin("ai2pot_active.sampling.fps", "FPS")
    else:
        sampler_cls = _import_from_plugin("ai2pot_active.sampling.random", "Random")
    if sampler_cls is None:
        return
    save_structures = _import_from_plugin(
        "ai2pot_active.io.output", "save_structures_to_xyz")
    if save_structures is None:
        return

    cluster_space = _build_cluster_space(primitive, cutoffs, allowed_species)
    if cluster_space is None:
        return

    print_section("Running AI2Pot-active")
    print_kv("Method", "FPS (PCA -> farthest point)" if is_fps else "Random")
    print_kv("Primitive Cell", primitive_path)
    print_kv("Sites", f"{len(primitive)} ({' '.join(primitive.get_chemical_symbols())})")
    print_kv("Allowed Species", " | ".join(",".join(species) for species in allowed_species))
    print_kv("Cutoffs", ", ".join(f"{cutoff:g}" for cutoff in cutoffs))
    print_kv("Candidate Set", structures_path)
    print_kv("Candidates", str(len(structures)))
    if is_fps:
        print_kv("PCA Components", str(DEFAULT_N_COMPONENTS))
    print_kv("Requested", str(n_select))
    print_kv("Seed", "none" if seed is None else str(seed))
    print_kv("Output Dir", output_dir)
    print_sep()

    try:
        features = _compute_cluster_vectors(
            cluster_space, structures, " Step 1/2 Computing cluster vectors")
        print_success(
            "Step 2/2 Sampling with FPS ..." if is_fps else "Step 2/2 Sampling with Random ...")
        if is_fps:
            sampler = sampler_cls(n_components=DEFAULT_N_COMPONENTS, seed=seed)
        else:
            sampler = sampler_cls(seed=seed)
        indices = np.asarray(sampler.sample(features, n_select=n_select), dtype=int)
    except Exception as exc:
        print_error(str(exc))
        return

    indices_path = f"{prefix}_indices.npy"
    try:
        os.makedirs(os.path.dirname(os.path.abspath(indices_path)), exist_ok=True)
        np.save(indices_path, indices)
    except Exception as exc:
        print_error(f"Failed to write indices: {exc}")
        return

    selection_path = None
    if indices.size:
        selection_path = f"{prefix}.xyz"
        try:
            save_structures([structures[index] for index in indices], selection_path)
        except Exception as exc:
            print_error(f"Failed to write selected structures: {exc}")
            return

    plot_path = f"{prefix}_pca.png"
    try:
        _plot_selection_projection(
            features, indices, plot_path,
            label="FPS selection" if is_fps else "Random selection",
            color="#D55E00" if is_fps else "#0072B2",
        )
    except Exception as exc:
        print_warning(f"Failed to plot selection projection: {exc}")
        plot_path = None

    print_section("Sampling Completed Successfully")
    print_kv("Method", "FPS" if is_fps else "Random")
    print_kv("Selected", f"{indices.size} / {len(structures)}")
    print_kv("Cluster Vectors", f"{features.shape[0]} x {features.shape[1]}")
    print_kv("Indices File", os.path.abspath(indices_path))
    if selection_path is not None:
        print_kv("Selection File", os.path.abspath(selection_path))
    if plot_path is not None:
        print_kv("PCA Plot", os.path.abspath(plot_path))
    print_kv("Index Base", "0")
    print_sep()
    print()

    sys.exit(0)


# ---- 154) Select with Annealing ----

def select_with_annealing():
    output_dir = _prepare_output_dir()

    params = _ask_structural_parameters()
    if params is None:
        return
    primitive_path, primitive, cutoffs, allowed_species = params

    candidates = _ask_candidate_structures()
    if candidates is None:
        return
    candidates_path, structures = candidates

    try:
        from icet.tools.training_set_generation import (
            available_cooling_functions,
            structure_selection_annealing,
        )
        from scipy.linalg import qr
    except Exception as exc:
        print_error(f"Failed to import icet/scipy components: {exc}")
        print_kv("Requires", "ase, icet, scipy, matplotlib")
        return

    cluster_space = _build_cluster_space(primitive, cutoffs, allowed_species)
    if cluster_space is None:
        return

    n_parameters = len(cluster_space)
    double_parameters = 2 * n_parameters
    default_n_select = min(double_parameters, len(structures))
    if double_parameters <= len(structures):
        default_hint = f"2 x {n_parameters} parameters = {double_parameters}"
    else:
        default_hint = (
            f"all {len(structures)} candidates "
            f"(2 x {n_parameters} parameters = {double_parameters})")
    n_select = _ask_int(
        f" Number of structures to select [default: {default_hint}]: ",
        default_n_select, minimum=1)
    if n_select is None:
        return
    if n_select > len(structures):
        print_error(f"Cannot select {n_select} structures from {len(structures)} candidates.")
        return

    n_steps = _ask_int(" Annealing steps [default: 2000]: ", 2000, minimum=1)
    if n_steps is None:
        return

    prefix = _resolve_output_path(
        output_dir,
        input(f" Output prefix [default: ./{OUTPUT_DIR}/annealing_selection]: ").strip(),
        "annealing_selection",
    )

    print_section("Running AI2Pot-active")
    print_kv("Method", "QR + annealing")
    print_kv("Primitive Cell", primitive_path)
    print_kv("Sites", f"{len(primitive)} ({' '.join(primitive.get_chemical_symbols())})")
    print_kv("Allowed Species", " | ".join(",".join(species) for species in allowed_species))
    print_kv("Cutoffs", ", ".join(f"{cutoff:g}" for cutoff in cutoffs))
    print_kv("Candidate Set", candidates_path)
    print_kv("Candidates", str(len(structures)))
    print_kv("Cluster Parameters", str(n_parameters))
    print_kv("Requested", str(n_select))
    print_kv("Annealing Steps", str(n_steps))
    print_kv("Output Dir", output_dir)
    print_sep()

    try:
        features = _compute_cluster_vectors(
            cluster_space, structures, " Step 1/3 Computing cluster vectors")
    except Exception as exc:
        print_error(str(exc))
        return

    anneal_pbar = None
    try:
        print_success("Step 2/3 Selecting initial structures with QR ...")
        _, _, pivots = qr(features.T, pivoting=True, mode="economic")
        initial_indices = [int(index) for index in pivots[:n_select]]
        qr_condition = float(np.linalg.cond(features[initial_indices]))

        print_success("Step 3/3 Running annealing ...")
        base_cooling = available_cooling_functions["exponential"]
        anneal_pbar = tqdm(
            total=n_steps, desc=" Step 3/3 Annealing", unit="step")

        def _progress_cooling(step, cooling_start, cooling_stop, n_steps):
            anneal_pbar.update(1)
            return base_cooling(step, cooling_start, cooling_stop, n_steps)

        indices, traj = structure_selection_annealing(
            cluster_space,
            structures,
            n_select,
            n_steps,
            cooling_function=_progress_cooling,
            initial_indices=initial_indices,
        )
        indices = [int(index) for index in indices]
        annealing_condition = float(np.linalg.cond(features[indices]))
    except Exception as exc:
        print_error(str(exc))
        return
    finally:
        if anneal_pbar is not None:
            anneal_pbar.close()

    if annealing_condition > qr_condition:
        indices = initial_indices
        final_condition = qr_condition
        final_method = "QR selection (annealing rejected)"
        label, color = "QR selection", "#CC79A7"
    else:
        final_condition = annealing_condition
        final_method = "Annealing selection"
        label, color = "Annealing selection", "#009E73"

    indices = np.asarray(indices, dtype=int)
    indices_path = f"{prefix}_indices.npy"
    try:
        os.makedirs(os.path.dirname(os.path.abspath(indices_path)), exist_ok=True)
        np.save(indices_path, indices)
    except Exception as exc:
        print_error(f"Failed to write indices: {exc}")
        return

    selection_path = f"{prefix}.xyz"
    try:
        ase_write(selection_path, [structures[index] for index in indices], format="extxyz")
    except Exception as exc:
        print_error(f"Failed to write selected structures: {exc}")
        return

    plot_path = f"{prefix}_pca.png"
    try:
        _plot_selection_projection(features, indices, plot_path, label=label, color=color)
    except Exception as exc:
        print_warning(f"Failed to plot selection projection: {exc}")
        plot_path = None

    traj_path = None
    if traj:
        traj_path = f"{prefix}_cond_traj.png"
        try:
            _plot_condition_trajectory(traj, traj_path)
        except Exception as exc:
            print_warning(f"Failed to plot condition trajectory: {exc}")
            traj_path = None

    print_section("Training Set Selection Completed Successfully")
    print_kv("Method", final_method)
    print_kv("Selected", f"{indices.size} / {len(structures)}")
    print_kv("QR Condition", f"{qr_condition:.4g}")
    print_kv("Annealing Condition", f"{annealing_condition:.4g}")
    print_kv("Final Condition", f"{final_condition:.4g}")
    print_kv("Indices File", os.path.abspath(indices_path))
    print_kv("Selection File", os.path.abspath(selection_path))
    if plot_path is not None:
        print_kv("PCA Plot", os.path.abspath(plot_path))
    if traj_path is not None:
        print_kv("Condition Plot", os.path.abspath(traj_path))
    print_kv("Index Base", "0")
    print_sep()
    print()

    sys.exit(0)
