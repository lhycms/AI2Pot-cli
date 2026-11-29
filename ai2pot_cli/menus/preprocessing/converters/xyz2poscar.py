"""Convert ASE extended-XYZ configurations to VASP POSCAR files.

Recursively scans *.xyz / *.extxyz files and writes every frame to
<output_dir>/0/POSCAR, <output_dir>/1/POSCAR, ...
"""

import os
import re
import sys
from pathlib import Path

from ase.io import iread, write as ase_write
from tqdm import tqdm

from ai2pot_cli.menu import print_section, print_warning, print_error, print_kv, print_sep

DEFAULT_OUTPUT_DIR = "./to_relax_vasp_calculations"


def _natural_sort_key(name: str):
    return [int(text) if text.isdigit() else text.lower()
            for text in re.split(r'(\d+)', str(name))]


def _collect_extxyz(search_path: Path):
    """Collect extended-XYZ files recursively."""
    sources = []
    for root, dirs, files in os.walk(search_path):
        dirs.sort(key=_natural_sort_key)
        for fname in sorted(files, key=_natural_sort_key):
            if fname.lower().endswith(('.xyz', '.extxyz')):
                sources.append(Path(root) / fname)
    return sources


def run_xyz2poscar():
    """Interactive extxyz → POSCAR converter (one directory per frame)."""
    print_section("extxyz → VASP POSCAR")

    target = input(" extxyz file or directory to scan [default: .]: ").strip() or "."
    target_path = Path(target)
    if target_path.is_file():
        sources = [target_path]
    elif target_path.is_dir():
        sources = _collect_extxyz(target_path)
    else:
        print_error(f"File or directory not found: {target}")
        return
    if not sources:
        print_warning(f"No extxyz files (*.xyz / *.extxyz) found under: {target}")
        return

    out_dir_str = input(
        f" Output directory [default: {DEFAULT_OUTPUT_DIR}]: "
    ).strip() or DEFAULT_OUTPUT_DIR
    out_dir = Path(out_dir_str)
    if out_dir.exists() and not out_dir.is_dir():
        print_error(f"Output path exists and is not a directory: {out_dir_str}")
        return
    if out_dir.is_dir() and any(out_dir.iterdir()):
        answer = input(
            " Output directory is not empty. Overwrite existing POSCARs? (y/N): "
        ).strip().lower()
        if answer not in ("y", "yes"):
            print_warning("Aborted; no files were written.")
            return

    error_count = 0
    frame_count = 0
    total = len(sources)

    pbar = tqdm(desc=" Writing", unit="structure")
    try:
        for src in sources:
            try:
                for atoms in iread(src):
                    frame_dir = out_dir / str(frame_count)
                    frame_dir.mkdir(parents=True, exist_ok=True)
                    ase_write(str(frame_dir / "POSCAR"), atoms, format="vasp",
                              direct=True, sort=True)
                    frame_count += 1
                    pbar.update(1)
            except Exception:
                error_count += 1
                continue
    finally:
        pbar.close()

    if frame_count == 0:
        print_error("No structures converted.")
        return

    print_section("extxyz → VASP POSCAR Conversion Completed")
    print_kv("Output Dir", os.path.abspath(out_dir_str))
    print_kv("Configurations", str(frame_count))
    if error_count > 0:
        print_warning(f"{error_count}/{total} file(s) failed to parse")
    print_sep()
    print()
    sys.exit(0)
