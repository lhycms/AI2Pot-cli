"""Test option 12) Standardize ExtXYZ, including the virial force check."""
import io
import os
import sys
import tempfile
from contextlib import redirect_stdout

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai2pot_cli.menus.preprocessing.standardize_extxyz import standardize_extxyz


def _run(in_path, out_path):
    buf = io.StringIO()
    with redirect_stdout(buf):
        standardize_extxyz(in_path, out_path)
    return buf.getvalue()


def _write(path, frames):
    with open(path, "w") as f:
        f.write("".join(frames))


def _nonperiodic_frame(virial_scale=1.0):
    positions = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.2, 0.0],
        [0.1, 1.1, 0.3],
    ])
    forces = np.array([
        [0.5, -0.1, 0.2],
        [-0.3, 0.4, -0.1],
        [-0.2, -0.3, -0.1],
    ])
    w = np.einsum("ia,ib->ab", positions, forces) * virial_scale
    virial_str = " ".join(f"{v:.12e}" for v in w.flatten(order="F"))
    lines = ["3\n"]
    lines.append(
        "Properties=species:S:1:pos:R:3:forces:R:3 "
        f'virial="{virial_str}" energy=-1.0\n')
    for sym, r, f in zip("HOH", positions, forces):
        lines.append(f"{sym} {r[0]:.10f} {r[1]:.10f} {r[2]:.10f} "
                     f"{f[0]:.10f} {f[1]:.10f} {f[2]:.10f}\n")
    return "".join(lines)


def test_check_pass(tmp):
    inp = os.path.join(tmp, "pass.xyz")
    out = os.path.join(tmp, "pass_out.xyz")
    _write(inp, [_nonperiodic_frame(1.0)])
    text = _run(inp, out)
    assert "Virial Check" in text and "PASS" in text, text
    print("  ✓ non-periodic consistent virial -> PASS")


def test_check_warn(tmp):
    inp = os.path.join(tmp, "warn.xyz")
    out = os.path.join(tmp, "warn_out.xyz")
    _write(inp, [_nonperiodic_frame(0.5)])
    text = _run(inp, out)
    assert "Virial check" in text and "⚠" in text, text
    print("  ✓ non-periodic inconsistent virial -> warning")


def test_check_skipped_periodic(tmp):
    inp = os.path.join(tmp, "pbc.xyz")
    out = os.path.join(tmp, "pbc_out.xyz")
    frame = _nonperiodic_frame(1.0).replace(
        "Properties=",
        'Lattice="10 0 0 0 10 0 0 0 10" pbc="T T T" Properties=')
    _write(inp, [frame])
    text = _run(inp, out)
    assert "skipped" in text and "periodic" in text, text
    print("  ✓ periodic frame -> check skipped with reason")


def test_stress_to_virial(tmp):
    from ase.io import read
    inp = os.path.join(tmp, "stress.xyz")
    out = os.path.join(tmp, "stress_out.xyz")
    stress = np.array([0.01, 0.002, 0.0, 0.002, 0.02, 0.0, 0.0, 0.0, 0.03])
    stress_str = " ".join(f"{v:.12e}" for v in stress)
    frame = (
        "2\n"
        'Lattice="10 0 0 0 10 0 0 0 10" '
        "Properties=species:S:1:pos:R:3:forces:R:3 "
        f'stress="{stress_str}" energy=-1.0\n'
        "H 0.0 0.0 0.0 0.0 0.0 0.0\n"
        "H 1.0 0.0 0.0 0.0 0.0 0.0\n"
    )
    _write(inp, [frame])
    _run(inp, out)
    atoms = read(out)
    expected = -stress.reshape(3, 3) * atoms.get_volume()
    assert np.allclose(atoms.info["virial"], expected), (
        atoms.info["virial"], expected)
    print("  ✓ stress -> virial uses virial = -stress * volume")


def test_virial6_to_9(tmp):
    from ase.io import read
    inp = os.path.join(tmp, "v6.xyz")
    out = os.path.join(tmp, "v6_out.xyz")
    frame = (
        "2\n"
        'Lattice="10 0 0 0 10 0 0 0 10" '
        "Properties=species:S:1:pos:R:3:forces:R:3 "
        'virial="1 2 3 4 5 6" energy=-1.0\n'
        "H 0.0 0.0 0.0 0.0 0.0 0.0\n"
        "H 1.0 0.0 0.0 0.0 0.0 0.0\n"
    )
    _write(inp, [frame])
    _run(inp, out)
    atoms = read(out)
    expected = np.array([[1.0, 6.0, 5.0],
                         [6.0, 2.0, 4.0],
                         [5.0, 4.0, 3.0]])
    assert np.allclose(atoms.info["virial"], expected), atoms.info["virial"]
    print("  ✓ 6-component virial -> 9-component tensor")


def test_energy_dedupe(tmp):
    from ase.io import read
    inp = os.path.join(tmp, "e.xyz")
    out = os.path.join(tmp, "e_out.xyz")
    frame = (
        "1\n"
        "Properties=species:S:1:pos:R:3:forces:R:3 "
        'energy=-10.0 free_energy=-9.5 pbc="F F F"\n'
        "H 0.0 0.0 0.0 0.0 0.0 0.0\n"
    )
    _write(inp, [frame])
    _run(inp, out)
    text = open(out).read()
    assert text.count("energy=") == 1, text
    assert "free_energy" not in text, text
    atoms = read(out)
    assert abs(atoms.get_potential_energy() - (-10.0)) < 1e-12
    print("  ✓ duplicate energy keys -> single energy (kept energy)")


def test_free_energy_only(tmp):
    from ase.io import read
    inp = os.path.join(tmp, "fe.xyz")
    out = os.path.join(tmp, "fe_out.xyz")
    frame = (
        "1\n"
        "Properties=species:S:1:pos:R:3:forces:R:3 "
        'free_energy=-9.5 pbc="F F F"\n'
        "H 0.0 0.0 0.0 0.0 0.0 0.0\n"
    )
    _write(inp, [frame])
    _run(inp, out)
    atoms = read(out)
    assert abs(atoms.get_potential_energy() - (-9.5)) < 1e-12
    print("  ✓ free_energy-only frame -> renamed to energy")


def test_force_balance_and_duplicates(tmp):
    inp = os.path.join(tmp, "qc.xyz")
    out = os.path.join(tmp, "qc_out.xyz")
    frame = (
        "2\n"
        "Properties=species:S:1:pos:R:3:forces:R:3 energy=-1.0\n"
        "H 0.0 0.0 0.0 1.0 0.0 0.0\n"
        "H 1.0 0.0 0.0 0.0 0.0 0.0\n"
    )
    _write(inp, [frame, frame])
    text = _run(inp, out)
    assert "force balance" in text and "|ΣF|" in text, text
    assert "duplicate geometries: 1" in text, text
    print("  ✓ QC reports net force and duplicate geometry")


if __name__ == "__main__":
    tmp = tempfile.mkdtemp(prefix="std_xyz_")
    results = []
    for test in [test_check_pass, test_check_warn, test_check_skipped_periodic,
                 test_stress_to_virial, test_virial6_to_9, test_energy_dedupe,
                 test_free_energy_only, test_force_balance_and_duplicates]:
        try:
            test(tmp)
            results.append((test.__name__, "PASSED"))
        except Exception as e:
            print(f"  ✗ {test.__name__} FAILED: {e}")
            import traceback
            traceback.print_exc()
            results.append((test.__name__, "FAILED"))

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for name, status in results:
        mark = "✓" if status == "PASSED" else "✗"
        print(f"  {mark} {name}: {status}")

    failed = sum(1 for _, s in results if s == "FAILED")
    sys.exit(1 if failed else 0)
