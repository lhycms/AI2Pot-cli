"""Collect VASP CONTCAR files into a single extxyz dataset.

Recursively scans a directory (default: ./to_relax_vasp_calculations, the
output of the extxyz → POSCAR converter). Prefers the exact "CONTCAR" file in
each directory, falling back to files whose names start with "CONTCAR".
Only structures with a converged relaxation marker in the neighboring OUTCAR
are written; unconverged or unverifiable structures are skipped.
"""

import gzip
import os
import re
import sys
from pathlib import Path

from ase.io import read as ase_read, write as ase_write
from tqdm import tqdm

from ai2pot_cli.menu import print_section, print_warning, print_error, print_kv, print_sep

DEFAULT_SEARCH_DIR = "./to_relax_vasp_calculations"
DEFAULT_OUTPUT = "./relaxed_structures.xyz"
CONVERGED_MARKER = "reached required accuracy"


def _natural_sort_key(name: str):
    return [int(text) if text.isdigit() else text.lower()
            for text in re.split(r'(\d+)', str(name))]


def _collect_contcars(search_path: Path):
    """Collect CONTCAR files recursively (exact name preferred, variants as fallback)."""
    sources = []
    for root, dirs, files in os.walk(search_path):
        dirs.sort(key=_natural_sort_key)
        names = sorted(files, key=_natural_sort_key)
        exact = [fname for fname in names if fname == "CONTCAR"]
        chosen = exact or [fname for fname in names if fname.startswith("CONTCAR")]
        sources.extend(Path(root) / fname for fname in chosen)
    return sources


def _find_outcar(directory: Path):
    outcar = directory / "OUTCAR"
    if outcar.is_file():
        return outcar
    outcar_gz = directory / "OUTCAR.gz"
    if outcar_gz.is_file():
        return outcar_gz
    return None


def _is_converged(directory: Path):
    """Return (converged, reason) using the VASP ionic relaxation marker."""
    outcar = _find_outcar(directory)
    if outcar is None:
        return False, "no OUTCAR"
    try:
        if outcar.suffix == ".gz":
            with gzip.open(outcar, "rt", errors="ignore") as fp:
                for line in fp:
                    if CONVERGED_MARKER in line:
                        return True, ""
        else:
            with open(outcar, "r", errors="ignore") as fp:
                for line in fp:
                    if CONVERGED_MARKER in line:
                        return True, ""
    except OSError as exc:
        return False, f"cannot read OUTCAR ({exc})"
    return False, "not converged"


def _report_skipped(skipped, total: int):
    if not skipped:
        return
    print_warning(
        f"{len(skipped)}/{total} structure(s) skipped (not converged or no OUTCAR)")
    for index, src, reason in skipped[:10]:
        print_warning(f"[{index}] {src}: {reason}")
    if len(skipped) > 10:
        print_warning(f"... and {len(skipped) - 10} more")


def run_contcar2xyz():
    """Interactive VASP CONTCAR → extxyz converter."""
    print_section("VASP CONTCAR → extxyz")

    search_dir = input(
        f" Directory with VASP CONTCAR files [default: {DEFAULT_SEARCH_DIR}]: "
    ).strip() or DEFAULT_SEARCH_DIR
    search_path = Path(search_dir)
    if not search_path.is_dir():
        print_error(f"Directory not found: {search_dir}")
        return

    out_name = input(
        f" Output file name [default: {DEFAULT_OUTPUT}]: "
    ).strip() or DEFAULT_OUTPUT

    sources = _collect_contcars(search_path)
    if not sources:
        print_warning(f"No CONTCAR files found under: {search_dir}")
        return

    out_path = Path(out_name)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    error_count = 0
    frame_count = 0
    skipped = []
    total = len(sources)

    pbar = tqdm(total=total, desc=" Reading", unit="contcar")
    try:
        for index, src in enumerate(sources):
            converged, reason = _is_converged(src.parent)
            if not converged:
                skipped.append((index, src, reason))
                pbar.update(1)
                continue
            try:
                atoms = ase_read(src, format="vasp")
            except Exception:
                error_count += 1
                pbar.update(1)
                continue
            ase_write(str(out_path), atoms, format="extxyz", append=(frame_count > 0))
            frame_count += 1
            pbar.update(1)
    finally:
        pbar.close()

    indices_path = out_path.with_name(f"{out_path.stem}_unconverged_indices.txt")
    try:
        indices_path.write_text("".join(f"{index}\n" for index, _, _ in skipped))
    except OSError as exc:
        print_warning(f"Failed to write unconverged index file: {exc}")
        indices_path = None

    if frame_count == 0:
        print_error("No converged structures converted.")
        if indices_path is not None:
            print_kv("Unconverged Indices", os.path.abspath(indices_path))
        _report_skipped(skipped, total)
        return

    print_section("VASP CONTCAR → extxyz Conversion Completed")
    print_kv("Output File", os.path.abspath(out_name))
    print_kv("Configurations", str(frame_count))
    if indices_path is not None:
        print_kv("Unconverged Indices", os.path.abspath(indices_path))
    _report_skipped(skipped, total)
    if error_count > 0:
        print_warning(f"{error_count}/{total} CONTCAR file(s) failed to parse")
    print_sep()
    print()
    sys.exit(0)
