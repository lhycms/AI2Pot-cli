"""Test model-type detection from checkpoints (MTP / NEP / NNMTP).

Uses fake checkpoints: _detect_model_type only reads the ``hyper_parameters``
dict, so no real trained model or AI2Pot C++ operators are required.
"""
import os, sys, tempfile

import torch

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai2pot_cli.menus.postprocessing import plot_parity, plot_descriptors, serialize_model, plot_zbl, plot_eos

# ── helpers ──

def _fake_ckpt(hp: dict) -> str:
    """Save a minimal Lightning-style checkpoint and return its path."""
    fd, path = tempfile.mkstemp(suffix=".ckpt")
    os.close(fd)
    torch.save({"hyper_parameters": hp}, path)
    return path


def _run(module, hp: dict):
    path = _fake_ckpt(hp)
    try:
        return module._detect_model_type(path)
    finally:
        os.remove(path)


def _assert_detect(module, label: str):
    nnmtp = {"mtp_level": 18, "num_neurons": 30, "chebyshev_size": 8, "rmax": 5.0}
    mtp   = {"mtp_level": 18, "chebyshev_size": 8, "rmax": 5.0}
    nep   = {"n_radial_basis": 4, "num_neurons": 30, "rmax_radial": 5.0}
    assert _run(module, nnmtp) == "nnmtp", f"{label}: NNMTP misdetected"
    assert _run(module, mtp) == "mtp", f"{label}: MTP misdetected"
    assert _run(module, nep) == "nep", f"{label}: NEP misdetected"


# ══════════════════════════════════════════════
#  Test: _detect_model_type in all three modules
# ══════════════════════════════════════════════

def test_plot_parity_detect():
    _assert_detect(plot_parity, "plot_parity")


def test_plot_descriptors_detect():
    _assert_detect(plot_descriptors, "plot_descriptors")


def test_serialize_model_detect():
    _assert_detect(serialize_model, "serialize_model")


def test_plot_zbl_detect():
    _assert_detect(plot_zbl, "plot_zbl")


def test_plot_eos_detect():
    _assert_detect(plot_eos, "plot_eos")


if __name__ == "__main__":
    failures = []
    for fn in (test_plot_parity_detect, test_plot_descriptors_detect, test_serialize_model_detect,
               test_plot_zbl_detect, test_plot_eos_detect):
        try:
            fn()
            print(f"  OK  {fn.__name__}")
        except Exception as e:
            failures.append((fn.__name__, e))
            print(f"FAIL  {fn.__name__}: {e}")

    if failures:
        sys.exit(1)
    print("All model-type detection tests passed.")
