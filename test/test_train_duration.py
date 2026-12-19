"""Test training-duration handling for the MTP/NEP/NNMTP training inputs.

Pure text processing: no AI2Pot C++ operators or torch model needed.
"""
import json5
import os
import sys
import tempfile

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai2pot_cli.menus.potential_train.train_input_common import (
    count_extxyz_frames, render_training_input, steps_to_epochs)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATE_DIR = os.path.join(PROJECT_ROOT, "ai2pot_cli", "templates")
TEMPLATES = ["mtp_train.jsonc", "nep_train.jsonc", "nnmtp_train.jsonc"]


def _template_text(name: str) -> str:
    with open(os.path.join(TEMPLATE_DIR, name)) as fp:
        return fp.read()


def test_steps_to_epochs():
    # 1000 frames, batch 16 -> 63 steps/epoch (last partial batch kept).
    assert steps_to_epochs(1000, 1000, 16) == 16
    assert steps_to_epochs(63, 1000, 16) == 1
    assert steps_to_epochs(64, 1000, 16) == 2
    assert steps_to_epochs(1, 8, 16) == 1
    assert steps_to_epochs(1, 16, 16) == 1
    assert steps_to_epochs(17, 16, 16) == 17


def test_count_extxyz_frames():
    frame = "2\ncomment {}\nH 0 0 0\nH 0 0 1\n"
    text = "".join(frame.format(i) for i in range(3)) + "\n"
    fd, path = tempfile.mkstemp(suffix=".xyz")
    with os.fdopen(fd, "w") as fp:
        fp.write(text)
    try:
        assert count_extxyz_frames(path) == 3, "wrong frame count"
    finally:
        os.remove(path)

    bad = "not-a-number\ncomment\n"
    fd, path = tempfile.mkstemp(suffix=".xyz")
    with os.fdopen(fd, "w") as fp:
        fp.write(bad)
    try:
        try:
            count_extxyz_frames(path)
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError for a bad frame header")
    finally:
        os.remove(path)


def test_render_training_input():
    for name in TEMPLATES:
        out = render_training_input(_template_text(name), 42, "./data/custom.xyz", 8)
        config = json5.loads(out)
        assert config["Trainer"]["max_epochs"] == 42, f"{name}: wrong max_epochs"
        assert config["Trainer"]["train_speedup"] == {
            "use_fast_trainer": False,
            "use_tt": True, "use_cuda_graph": True, "use_fused_adamw": True,
        }
        assert config["Dataset"]["train_speedup"] == {"use_tt": True}
        assert config["Dataset"]["trainset_path"] == "./data/custom.xyz", \
            f"{name}: wrong trainset_path"
        assert config["Dataset"]["batch_size"] == 8, f"{name}: wrong batch_size"
        assert "// Maximum number of training epochs." in out, f"{name}: comments lost"


def test_templates_untouched():
    before = {name: _template_text(name) for name in TEMPLATES}
    render_training_input(before["mtp_train.jsonc"], 10, "missing.xyz", 1)
    for name in TEMPLATES:
        assert _template_text(name) == before[name], f"{name}: template changed"


if __name__ == "__main__":
    failures = []
    for fn in (test_steps_to_epochs, test_count_extxyz_frames,
               test_render_training_input, test_templates_untouched):
        try:
            fn()
            print(f"  OK  {fn.__name__}")
        except Exception as e:
            failures.append((fn.__name__, e))
            print(f"FAIL  {fn.__name__}: {e}")

    if failures:
        sys.exit(1)
    print("All training-duration tests passed.")
