"""Convert an ASE extended-XYZ file to VASP POSCAR files.

Reads every frame of a single *.xyz / *.extxyz file and writes it to
<output_dir>/0/POSCAR, <output_dir>/1/POSCAR, ...
"""

import os
import sys
from pathlib import Path

from ase.io import iread, write as ase_write
from tqdm import tqdm

from ai2pot_cli.menu import print_section, print_warning, print_error, print_kv, print_sep

DEFAULT_OUTPUT_DIR = "./to_relax_vasp_calculations"


def run_xyz2poscar():
    """Interactive extxyz → POSCAR converter (one directory per frame)."""
    print_section("extxyz → VASP POSCAR")

    target = input(" extxyz file: ").strip()
    target_path = Path(target)
    if not target:
        print_error("No extxyz file specified.")
        return
    if not target_path.is_file():
        print_error(f"File not found: {target}")
        return
    if not target_path.name.lower().endswith(('.xyz', '.extxyz')):
        print_warning(f"File does not look like an extxyz file: {target}")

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

    frame_count = 0

    pbar = tqdm(desc=" Writing", unit="structure")
    try:
        for atoms in iread(target_path):
            frame_dir = out_dir / str(frame_count)
            frame_dir.mkdir(parents=True, exist_ok=True)
            ase_write(str(frame_dir / "POSCAR"), atoms, format="vasp",
                      direct=True, sort=True)
            frame_count += 1
            pbar.update(1)
    finally:
        pbar.close()

    if frame_count == 0:
        print_error("No structures converted.")
        return

    print_section("extxyz → VASP POSCAR Conversion Completed")
    print_kv("Output Dir", os.path.abspath(out_dir_str))
    print_kv("Configurations", str(frame_count))
    print_sep()
    print()
    sys.exit(0)
