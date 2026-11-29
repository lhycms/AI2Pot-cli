"""Test all format converters with synthetic input files."""
import os, sys, tempfile, shutil
from pathlib import Path
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ── helpers ──
_patch_input = None
_patch_exit = None

def _mock_input(inputs: list):
    """Return a mock input() that yields from `inputs` then raises EOFError."""
    class _Fake:
        def __init__(self, values):
            self._it = iter(values)
        def __call__(self, prompt=""):
            try:
                val = next(self._it)
                print(f"  [mock input] {prompt}{val}")
                return val
            except StopIteration:
                raise EOFError
    return _Fake(inputs)


def _test_converter(module_path, func_name, inputs: list, work_dir: str, label: str):
    """Import a converter, patch input/exit, run it, and check output."""
    import importlib
    mod = importlib.import_module(module_path)
    func = getattr(mod, func_name)

    # Capture exit
    exited = []
    orig_exit = sys.exit
    sys.exit = lambda code=0: exited.append(code)

    # Patch input
    orig_input = __builtins__.input if hasattr(__builtins__, 'input') else None
    import builtins
    orig_input = builtins.input
    builtins.input = _mock_input(inputs)

    cwd = os.getcwd()
    os.chdir(work_dir)
    try:
        func()
    except SystemExit:
        pass
    finally:
        os.chdir(cwd)
        builtins.input = orig_input
        sys.exit = orig_exit

    return exited


# ══════════════════════════════════════════════
#  Test 1: CP2K  (.inp + .log → extxyz)
# ══════════════════════════════════════════════
def test_cp2k():
    print("\n" + "="*60)
    print("Test 1: CP2K → extxyz")
    print("="*60)

    tmp = tempfile.mkdtemp(prefix="test_cp2k_")
    try:
        # Write a minimal .inp with &COORD and &CELL
        inp = """&COORD
  Ge    0.000000    0.000000    0.000000
  Ge    0.000000    2.900656    2.900656
&END COORD

&CELL
  A     5.801312    0.000000    0.000000
  B     0.000000    5.801312    0.000000
  C     0.000000    0.000000    5.801312
&END CELL
"""
        Path(tmp, "test.inp").write_text(inp)

        # Write a matching .log with energy, forces, stress
        log = """ ENERGY| Total FORCE_EVAL ( QS )  Energy (Hartree):
 ENERGY| Total FORCE_EVAL :  -1.40123456

 ATOMIC FORCES in [a.u.]

 # Atom   Kind   Element          X              Y              Z
      1      1      Ge       0.00000000      0.00000001     -0.00000000
      2      1      Ge      -0.00000000     -0.00000001      0.00000000

 SUM OF ATOMIC FORCES

 STRESS| Analytical stress tensor [GPa]
 STRESS|      x          y          z
 STRESS|   x     -1.00000000      0.00000000      0.00000000
 STRESS|   y      0.00000000     -1.00000000      0.00000000
 STRESS|   z      0.00000000      0.00000000     -1.00000000
"""
        Path(tmp, "test.log").write_text(log)

        _test_converter(
            "ai2pot_cli.menus.preprocessing.converters.cp2k2xyz", "run_cp2k2xyz",
            inputs=[tmp, "test_output.xyz"],
            work_dir=tmp, label="CP2K"
        )

        out_path = Path(tmp, "test_output.xyz")
        if out_path.exists():
            content = out_path.read_text()
            print(f"  Output ({len(content)} bytes):")
            for line in content.splitlines()[:8]:
                print(f"    {line}")
            # Validate format
            lines = content.splitlines()
            assert lines[0] == "2", f"Expected 2 atoms, got: {lines[0]}"
            assert "Lattice=" in lines[1], "Missing Lattice="
            assert "Properties=species:S:1:pos:R:3:forces:R:3" in lines[1], "Missing Properties"
            assert "energy=" in lines[1], "Missing energy="
            assert "virial=" in lines[1], "Missing virial="
            assert "pbc=" in lines[1], "Missing pbc="
            assert "config_type=cp2k2xyz" in lines[1], "Missing config_type"
            print("  ✓ CP2K test PASSED")
        else:
            print("  ✗ Output file not created!")
    finally:
        shutil.rmtree(tmp)


# ══════════════════════════════════════════════
#  Test 2: SIESTA  (BASIS_ENTHALPY, .FA, STRUCT_OUT, relax.out → extxyz)
# ══════════════════════════════════════════════
def test_siesta():
    print("\n" + "="*60)
    print("Test 2: SIESTA → extxyz")
    print("="*60)

    tmp = tempfile.mkdtemp(prefix="test_siesta_")
    try:
        # BASIS_ENTHALPY
        Path(tmp, "BASIS_ENTHALPY").write_text(
            "The above number is the electronic (free)energy:    -38.14009069\n"
        )
        # .FA file
        Path(tmp, "test.FA").write_text(
            "2\n"
            "   1    0.00000000    0.00000000    0.00000000\n"
            "   2    0.00000000    0.00000000    0.00000000\n"
        )
        # STRUCT_OUT
        Path(tmp, "test.STRUCT_OUT").write_text(
            "    5.801312    0.000000    0.000000\n"
            "    0.000000    5.801312    0.000000\n"
            "    0.000000    0.000000    5.801312\n"
            "    2\n"
            "    1   32   0.000000   0.000000   0.000000\n"
            "    2   32   0.500000   0.500000   0.500000\n"
        )
        # relax.out
        Path(tmp, "relax.out").write_text(
            "siesta: Stress tensor (static) (eV/Ang**3):\n"
            "    0.00000000    0.00000000    0.00000000\n"
            "    0.00000000    0.00000000    0.00000000\n"
            "    0.00000000    0.00000000    0.00000000\n"
            "siesta: Cell volume =  195.23456789\n"
        )

        _test_converter(
            "ai2pot_cli.menus.preprocessing.converters.siesta2xyz", "run_siesta2xyz",
            inputs=[tmp, "test_output.xyz"],
            work_dir=tmp, label="SIESTA"
        )

        out_path = Path(tmp, "test_output.xyz")
        if out_path.exists():
            content = out_path.read_text()
            print(f"  Output ({len(content)} bytes):")
            for line in content.splitlines()[:8]:
                print(f"    {line}")
            lines = content.splitlines()
            assert lines[0] == "2", f"Expected 2 atoms, got: {lines[0]}"
            assert "Lattice=" in lines[1], "Missing Lattice="
            assert "Properties=species:S:1:pos:R:3:forces:R:3" in lines[1], "Missing Properties"
            assert "energy=" in lines[1], "Missing energy="
            assert "virial=" in lines[1], "Missing virial="
            assert "pbc=" in lines[1], "Missing pbc="
            assert "config_type=siesta2nep" in lines[1], "Missing config_type"
            print("  ✓ SIESTA test PASSED")
        else:
            print("  ✗ Output file not created!")
    finally:
        shutil.rmtree(tmp)


# ══════════════════════════════════════════════
#  Test 3: ORCA  (.engrad / ORCA output → extxyz)
# ══════════════════════════════════════════════
def test_orca():
    print("\n" + "="*60)
    print("Test 3: ORCA → extxyz")
    print("="*60)

    tmp = tempfile.mkdtemp(prefix="test_orca_")
    try:
        # Sub-dir 1: .engrad based result (Bohr / Eh units)
        d1 = Path(tmp, "calc_engrad")
        d1.mkdir()
        d1.joinpath("orca.engrad").write_text(
            "#\n"
            "# Number of atoms\n"
            "#\n"
            " 2\n"
            "#\n"
            "# The current total energy in Eh\n"
            "#\n"
            " -38.140090690000\n"
            "#\n"
            "# The current gradient in Eh/bohr\n"
            "#\n"
            "       0.000000000000\n"
            "       0.000000000000\n"
            "       0.010000000000\n"
            "      -0.000000000000\n"
            "      -0.000000000000\n"
            "      -0.010000000000\n"
            "#\n"
            "# The atomic numbers and current coordinates in Bohr\n"
            "#\n"
            "  32     0.0000000    0.0000000    0.0000000\n"
            "  32     0.0000000    0.0000000    1.8897261\n"
        )

        # Sub-dir 2: ORCA output file only (no .engrad) → fallback parser
        d2 = Path(tmp, "calc_output")
        d2.mkdir()
        d2.joinpath("output").write_text(
            "                                 * O   R   C   A *\n"
            "                         Program Version 6.1.1 - RELEASE\n"
            "---------------------------------\n"
            "CARTESIAN COORDINATES (ANGSTROEM)\n"
            "---------------------------------\n"
            "  Ge     0.000000    0.000000    0.000000\n"
            "  Ge     0.000000    0.000000    1.000000\n"
            "\n"
            "-------------------------   --------------------\n"
            "FINAL SINGLE POINT ENERGY    -38.140090690000\n"
            "-------------------------   --------------------\n"
            "------------------\n"
            "CARTESIAN GRADIENT\n"
            "------------------\n"
            "\n"
            "   1   Ge   :    0.000000000    0.000000000    0.010000000\n"
            "   2   Ge   :   -0.000000000   -0.000000000   -0.010000000\n"
            "\n"
        )

        _test_converter(
            "ai2pot_cli.menus.preprocessing.converters.orca2xyz", "run_orca2xyz",
            inputs=[tmp, "test_output.xyz", "", ""],
            work_dir=tmp, label="ORCA"
        )

        out_path = Path(tmp, "test_output.xyz")
        if out_path.exists():
            content = out_path.read_text()
            print(f"  Output ({len(content)} bytes):")
            frames_raw = content.splitlines()
            for line in frames_raw[:8]:
                print(f"    {line}")

            # Two frames expected (engrad dir sorts before output dir)
            assert frames_raw[0] == "2", f"Expected 2 atoms, got: {frames_raw[0]}"
            # engrad path energy: -38.14009069 Eh
            assert "energy=-1037.84473922" in frames_raw[1], f"Bad energy: {frames_raw[1]}"
            # engrad path z-force: -0.01 Eh/bohr → -0.51422067 eV/A
            assert "-0.51422067" in frames_raw[2], f"Bad force: {frames_raw[2]}"
            assert "0.51422067" in frames_raw[3], f"Bad force: {frames_raw[3]}"
            assert "Lattice=" in frames_raw[1], "Missing Lattice="
            assert "Properties=species:S:1:pos:R:3:forces:R:3" in frames_raw[1], "Missing Properties"
            assert "pbc=" in frames_raw[1], "Missing pbc="
            assert "config_type=orca2xyz" in frames_raw[1], "Missing config_type"
            # output-file fallback frame
            assert frames_raw[4] == "2", f"Expected 2 atoms, got: {frames_raw[4]}"
            assert "energy=-1037.84473922" in frames_raw[5], f"Bad fallback energy: {frames_raw[5]}"

            # Parse both frames with ASE to validate output format
            from ase.io import read
            atoms_list = read(str(out_path), index=":")
            assert len(atoms_list) == 2, f"Expected 2 frames, got {len(atoms_list)}"
            assert atoms_list[0].get_chemical_symbols() == ["Ge", "Ge"]
            assert abs(atoms_list[0].get_potential_energy() + 1037.84473922) < 1e-6
            assert abs(atoms_list[1].get_potential_energy() + 1037.84473922) < 1e-6
            print("  ✓ ORCA test PASSED")
        else:
            print("  ✗ Output file not created!")
    finally:
        shutil.rmtree(tmp)


# ══════════════════════════════════════════════
#  Test 4: DeepMD  (.raw + set.*/npy → extxyz)
# ══════════════════════════════════════════════
def test_deepmd():
    print("\n" + "="*60)
    print("Test 4: DeepMD → extxyz")
    print("="*60)

    tmp = tempfile.mkdtemp(prefix="test_dp_")
    try:
        # type.raw
        Path(tmp, "type.raw").write_text("0\n0\n")
        # type_map.raw
        Path(tmp, "type_map.raw").write_text("Ge\n")
        # set.000 directory
        set_dir = Path(tmp, "set.000")
        set_dir.mkdir()
        # 2 frames
        cells = np.array([[[5.8, 0.0, 0.0], [0.0, 5.8, 0.0], [0.0, 0.0, 5.8]],
                          [[5.9, 0.0, 0.0], [0.0, 5.9, 0.0], [0.0, 0.0, 5.9]]])
        np.save(str(set_dir / "box.npy"), cells)
        coords = np.array([[[0.0, 0.0, 0.0], [2.9, 2.9, 2.9]],
                           [[0.0, 0.0, 0.0], [2.95, 2.95, 2.95]]])
        np.save(str(set_dir / "coord.npy"), coords)
        np.save(str(set_dir / "energy.npy"), np.array([-38.14, -38.02]))
        forces = np.array([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                           [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
        np.save(str(set_dir / "force.npy"), forces)
        virials = np.array([[0.0]*9, [0.0]*9])
        np.save(str(set_dir / "virial.npy"), virials)

        _test_converter(
            "ai2pot_cli.menus.preprocessing.converters.dp2xyz", "run_dp2xyz",
            inputs=[tmp, "test_output.xyz"],
            work_dir=tmp, label="DeepMD"
        )

        out_path = Path(tmp, "test_output.xyz")
        if out_path.exists():
            content = out_path.read_text()
            print(f"  Output ({len(content)} bytes):")
            for line in content.splitlines()[:10]:
                print(f"    {line}")
            lines = content.splitlines()
            assert "Lattice=" in lines[1], "Missing Lattice="
            assert "Properties=species:S:1:pos:R:3:forces:R:3" in lines[1], "Missing Properties"
            assert "energy=" in lines[1], "Missing energy="
            assert "virial=" in lines[1], "Missing virial="
            assert "pbc=" in lines[1], "Missing pbc="
            assert "config_type=dp2xyz" in lines[1], "Missing config_type"
            print("  ✓ DeepMD test PASSED")
        else:
            print("  ✗ Output file not created!")
    finally:
        shutil.rmtree(tmp)


# ══════════════════════════════════════════════
#  Test 5: LAMMPS  (traj.lammpstrj → extxyz, no labels)
# ══════════════════════════════════════════════
def test_lammps():
    print("\n" + "="*60)
    print("Test 5: LAMMPS → extxyz")
    print("="*60)

    tmp = tempfile.mkdtemp(prefix="test_lammps_")
    try:
        Path(tmp, "lmp.in").write_text("pair_coeff * * Ge Sb\n")

        def frame(step):
            return (
                "ITEM: TIMESTEP\n"
                f"{step}\n"
                "ITEM: NUMBER OF ATOMS\n"
                "2\n"
                "ITEM: BOX BOUNDS pp pp pp\n"
                "0.0 10.0\n"
                "0.0 10.0\n"
                "0.0 10.0\n"
                "ITEM: ATOMS id type x y z\n"
                f"1 1 0.0 0.0 {step * 0.1:.1f}\n"
                "2 2 2.0 2.0 2.0\n"
            )
        Path(tmp, "traj.lammpstrj").write_text(frame(0) + frame(1))

        _test_converter(
            "ai2pot_cli.menus.preprocessing.converters.lammps2xyz", "run_lammps2xyz",
            inputs=[tmp, "test_output.xyz"],
            work_dir=tmp, label="LAMMPS"
        )

        out_path = Path(tmp, "test_output.xyz")
        if out_path.exists():
            content = out_path.read_text()
            print(f"  Output ({len(content)} bytes):")
            for line in content.splitlines()[:10]:
                print(f"    {line}")
            from ase.io import read
            frames = read(str(out_path), index=":")
            assert len(frames) == 2, f"Expected 2 frames, got {len(frames)}"
            assert frames[0].get_chemical_symbols() == ["Ge", "Sb"]
            assert all(frames[0].pbc)
            assert "energy" not in frames[0].info, "Unexpected energy label"
            assert "forces" not in frames[0].arrays, "Unexpected forces"
            assert "config_type=lammps2xyz" in content
            print("  ✓ LAMMPS test PASSED")
        else:
            print("  ✗ Output file not created!")
    finally:
        shutil.rmtree(tmp)


# ══════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════
if __name__ == "__main__":
    results = []
    for test in [test_cp2k, test_siesta, test_orca, test_deepmd, test_lammps]:
        try:
            test()
            results.append((test.__name__, "PASSED"))
        except Exception as e:
            print(f"  ✗ {test.__name__} FAILED: {e}")
            import traceback
            traceback.print_exc()
            results.append((test.__name__, "FAILED"))

    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    for name, status in results:
        mark = "✓" if status == "PASSED" else "✗"
        print(f"  {mark} {name}: {status}")

    # Also test VASP/ABACUS module imports
    print("\n  --- Import-only tests (no synthetic data) ---")
    for mod_name, label in [
        ("vasp2xyz", "VASP"),
        ("abacus2xyz", "ABACUS"),
    ]:
        try:
            mod = __import__(f"ai2pot_cli.menus.preprocessing.converters.{mod_name}", fromlist=["run"])
            func = getattr(mod, f"run_{mod_name}")
            print(f"  ✓ {label}: module and function OK")
        except Exception as e:
            print(f"  ✗ {label}: {e}")

    failed = sum(1 for _, s in results if s == "FAILED")
    if failed:
        print(f"\n{failed} test(s) FAILED!")
        sys.exit(1)
    else:
        print("\nAll tests PASSED!")
