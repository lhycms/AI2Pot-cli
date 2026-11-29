"""Test the zbl.in parser (ai2pot_cli.zbl_in).

Pure text -> list conversion: no AI2Pot C++ operators, no torch model needed.
"""
import os
import sys
import tempfile
from typing import Dict, List, Tuple

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai2pot_cli.zbl_in import load_zbl_in

GE, SB, TE = 32, 51, 52
TYPE_MAP = [GE, SB, TE]
SYMBOLS = ["Ge", "Sb", "Te"]
UNIQUE_PAIRS = [("Ge", "Ge"), ("Ge", "Sb"), ("Ge", "Te"),
                ("Sb", "Sb"), ("Sb", "Te"), ("Te", "Te")]

CKS: Dict[Tuple[str, str], List[float]] = {
    pair: [float(4 * k + 1 + n) for n in range(4)] for k, pair in enumerate(UNIQUE_PAIRS)}
DKS: Dict[Tuple[str, str], List[float]] = {
    pair: [v + 100.0 for v in values] for pair, values in CKS.items()}


def _pair(table: Dict[Tuple[str, str], List[float]],
          symbol_i: str,
          symbol_j: str) -> List[float]:
    """Values of an element pair, whichever order it was stored in."""
    if (symbol_i, symbol_j) in table:
        return table[(symbol_i, symbol_j)]
    return table[(symbol_j, symbol_i)]


def _fmt(values: List[float]) -> str:
    return " ".join(str(v) for v in values)


def _write_zbl_in(text: str) -> str:
    fd, path = tempfile.mkstemp(suffix=".in")
    with os.fdopen(fd, "w") as fp:
        fp.write(text)
    return path


def _run(text: str, type_map: List[int] = None):
    path = _write_zbl_in(text)
    try:
        return load_zbl_in(path, TYPE_MAP if type_map is None else type_map)
    finally:
        os.remove(path)


def _expect_error(text: str, label: str, type_map: List[int] = None):
    try:
        _run(text, type_map)
    except ValueError:
        return
    raise AssertionError(f"{label}: expected ValueError")


def _full_text(order=None, keywords: bool = False) -> str:
    """Ge-Sb-Te table with one "E1-E2 cks... dks..." line per element pair."""
    lines = []
    for symbol_i, symbol_j in (order or UNIQUE_PAIRS):
        values = _pair(CKS, symbol_i, symbol_j) + _pair(DKS, symbol_i, symbol_j)
        separator = " cks " if keywords else " "
        line = f"{symbol_i}-{symbol_j}{separator}{_fmt(values[:4])}"
        if keywords:
            line += " dks"
        lines.append(line + f" {_fmt(values[4:])}")
    return "\n".join(lines) + "\n"


def _expected(symbol_order: List[str],
              table: Dict[Tuple[str, str], List[float]] = CKS) -> List[float]:
    """Flat parameter list expected for a type map of the given element order."""
    values: List[float] = []
    for symbol_i in symbol_order:
        for symbol_j in symbol_order:
            values.extend(_pair(table, symbol_i, symbol_j))
    return values


def test_flat_layout_and_size():
    cks, dks, default_pairs = _run(_full_text())
    assert default_pairs == []
    assert len(cks) == len(dks) == len(TYPE_MAP) ** 2 * 4
    assert cks == _expected(SYMBOLS)
    assert dks == _expected(SYMBOLS, DKS)
    # explicit spot check of the (i*ntypes + j)*4 offset convention
    for i, symbol_i in enumerate(SYMBOLS):
        for j, symbol_j in enumerate(SYMBOLS):
            offset = (i * len(SYMBOLS) + j) * 4
            assert cks[offset:offset + 4] == _pair(CKS, symbol_i, symbol_j)


def test_keywords_form():
    cks, dks, _ = _run(_full_text(keywords=True))
    assert cks == _expected(SYMBOLS)
    assert dks == _expected(SYMBOLS, DKS)


def test_type_map_order_follows_config():
    """The same file must be re-mapped for a differently ordered config type map."""
    cks, _, _ = _run(_full_text(), type_map=[TE, GE, SB])
    assert cks == _expected(["Te", "Ge", "Sb"])


def test_pair_spellings_and_keyword_colons():
    ge_ge = _pair(CKS, "Ge", "Ge") + _pair(DKS, "Ge", "Ge")
    ge_sb = _pair(CKS, "Ge", "Sb") + _pair(DKS, "Ge", "Sb")
    text = ("Ge/Ge " + _fmt(ge_ge) + "\n"
            "Ge Sb cks: " + _fmt(ge_sb[:4]) + " dks: " + _fmt(ge_sb[4:]) + "\n"
            + "\n".join(_full_text().splitlines()[2:]) + "\n")
    cks, dks, _ = _run(text)
    assert cks == _expected(SYMBOLS)
    assert dks == _expected(SYMBOLS, DKS)


def test_reversed_orientation():
    reversed_order = [("Sb", "Ge"), ("Te", "Ge"), ("Te", "Sb"),
                      ("Ge", "Ge"), ("Sb", "Sb"), ("Te", "Te")]
    cks, dks, _ = _run(_full_text(order=reversed_order))
    assert cks == _expected(SYMBOLS)
    assert dks == _expected(SYMBOLS, DKS)


def test_atomic_numbers_and_comments():
    ge_ge = _pair(CKS, "Ge", "Ge") + _pair(DKS, "Ge", "Ge")
    lines = _full_text().splitlines()
    text = ("# Ge-Sb-Te ZBL parameters\n"
            "\n"
            "32 32 " + _fmt(ge_ge) + "  // Ge-Ge pair\n"
            + "\n".join(lines[1:]) + "\n"
            "// end of file\n")
    cks, dks, _ = _run(text)
    assert cks == _expected(SYMBOLS)
    assert dks == _expected(SYMBOLS, DKS)


def test_single_element_system():
    cks, dks, _ = _run("Ge-Ge 1 2 3 4 101 102 103 104\n", type_map=[GE])
    assert cks == [1.0, 2.0, 3.0, 4.0]
    assert dks == [101.0, 102.0, 103.0, 104.0]


def test_generate_zbl_input_round_trip():
    """Generated zbl.in text must parse back into the default parameters for every pair."""
    from ai2pot_cli.menus.potential_train.zbl_input import build_zbl_in
    from ai2pot_cli.zbl_in import DEFAULT_ZBL_CKS, DEFAULT_ZBL_DKS

    text = build_zbl_in([TE, GE, SB], dataset_name="train.xyz")
    assert "train.xyz" in text
    pair_lines = [line for line in text.splitlines() if not line.startswith("#") and line.strip()]
    assert len(pair_lines) == 6, "one line per unique element pair expected"

    cks, dks, default_pairs = _run(text, type_map=[TE, GE, SB])
    assert default_pairs == []
    assert len(cks) == len(dks) == 9 * 4
    for offset in range(0, 9 * 4, 4):
        assert cks[offset:offset + 4] == DEFAULT_ZBL_CKS
        assert dks[offset:offset + 4] == DEFAULT_ZBL_DKS

    single_text = build_zbl_in([GE], dataset_name="ge.xyz")
    cks, dks, _ = _run(single_text, type_map=[GE])
    assert cks == DEFAULT_ZBL_CKS and dks == DEFAULT_ZBL_DKS


def test_missing_pairs_use_defaults():
    """Pairs the file does not list keep the AI2Pot built-in ZBL parameters."""
    from ai2pot_cli.zbl_in import DEFAULT_ZBL_CKS, DEFAULT_ZBL_DKS

    dropped = ("Ge-Sb", "Sb-Te", "Te-Te")
    text = "\n".join(line for line in _full_text().splitlines()
                     if line.split()[0] not in dropped) + "\n"
    cks, dks, default_pairs = _run(text)
    assert default_pairs == list(dropped)
    assert len(cks) == len(dks) == len(TYPE_MAP) ** 2 * 4
    for i, symbol_i in enumerate(SYMBOLS):
        for j, symbol_j in enumerate(SYMBOLS):
            offset = (i * len(SYMBOLS) + j) * 4
            if {f"{symbol_i}-{symbol_j}", f"{symbol_j}-{symbol_i}"} & set(dropped):
                assert cks[offset:offset + 4] == DEFAULT_ZBL_CKS
                assert dks[offset:offset + 4] == DEFAULT_ZBL_DKS
            else:
                assert cks[offset:offset + 4] == _pair(CKS, symbol_i, symbol_j)
                assert dks[offset:offset + 4] == _pair(DKS, symbol_i, symbol_j)


def test_no_pairs_listed_uses_defaults():
    """A file without any element pair is accepted: everything falls back to defaults."""
    from ai2pot_cli.zbl_in import DEFAULT_ZBL_CKS, DEFAULT_ZBL_DKS

    cks, dks, default_pairs = _run("# ZBL parameters, to be filled in\n")
    assert default_pairs == ["Ge-Ge", "Ge-Sb", "Ge-Te", "Sb-Sb", "Sb-Te", "Te-Te"]
    assert cks == DEFAULT_ZBL_CKS * len(TYPE_MAP) ** 2
    assert dks == DEFAULT_ZBL_DKS * len(TYPE_MAP) ** 2


def test_errors():
    _expect_error("Ge-Ge 1 2 3 4 5 6 7\n", "seven values")
    _expect_error("Ge-Xx 1 2 3 4 5 6 7 8\n", "unknown element")
    _expect_error("Ge- 1 2 3 4 5 6 7 8\n", "empty element in pair")
    _expect_error("Ge\n", "line without values")
    _expect_error(_full_text() + "Ge-Ge 1 2 3 4 5 6 7 8\n", "duplicate pair")
    _expect_error(_full_text().replace("Sb-Sb", "Au-Au"), "element not in type map")
    _expect_error(_full_text() + "Ge-Ge cks 1 2 3 4\n", "dks keyword missing")
    _expect_error(_full_text() + "Ge-Ge dks 1 2 3 4 cks 5 6 7 8\n", "dks before cks")
    _expect_error("Sb-Sb cks 1 2 3 4 dks 5 6 7 8 9\n", "too many dks values")
    try:
        load_zbl_in("/nonexistent/zbl.in", TYPE_MAP)
    except ValueError:
        pass
    else:
        raise AssertionError("missing file: expected ValueError")


if __name__ == "__main__":
    failures = []
    for fn in (test_flat_layout_and_size, test_keywords_form, test_type_map_order_follows_config,
               test_pair_spellings_and_keyword_colons, test_reversed_orientation,
               test_atomic_numbers_and_comments, test_single_element_system,
               test_generate_zbl_input_round_trip, test_missing_pairs_use_defaults,
               test_no_pairs_listed_uses_defaults, test_errors):
        try:
            fn()
            print(f"  OK  {fn.__name__}")
        except Exception as e:
            failures.append((fn.__name__, e))
            print(f"FAIL  {fn.__name__}: {e}")

    if failures:
        sys.exit(1)
    print("All zbl.in parser tests passed.")
