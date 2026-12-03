"""wsp.rewrite: the spec rewrite, and the claim it rests on: on a feature map of height 1 a tall padded kernel
uses only its centre row, so keeping that row is the same function."""
import numpy as np
import pytest

from wsp import ops, rewrite as R

KRAKEN_PLUS_TAIL = "[1,120,0,1 Cr{C_0}3,13,32 Mp{M_1}2,2 S1(1x0)1,3 Cr{C_20}255,1,85,1,1 O{O_21}1c120]"


def test_spec_rewrite_keeps_label_and_width():
    new, label = R.rewrite_spec(KRAKEN_PLUS_TAIL)
    assert label == "C_20"
    assert "Cr{C_20}1,1,85,1,1" in new and "255" not in new
    assert new.replace("Cr{C_20}1,1,85,1,1", "Cr{C_20}255,1,85,1,1") == KRAKEN_PLUS_TAIL     # nothing else moved


def test_spec_rewrite_without_a_label():
    new, label = R.rewrite_spec("[1,120,0,1 Cr255,1,64,1,1 O1c10]")
    assert label == "" and new == "[1,120,0,1 Cr1,1,64,1,1 O1c10]"


def test_spec_rewrite_refuses_other_specs():
    for spec in ("[1,120,0,1 Cr3,13,32 O1c10]", "[1,120,0,1 Cr255,3,64,1,1 O1c10]"):
        with pytest.raises(ValueError, match="no Cr255"):
            R.rewrite_spec(spec)


def test_only_the_first_such_block_is_rewritten():
    new, _ = R.rewrite_spec("[Cr{A}255,1,8,1,1 Cr{B}255,1,8,1,1]")
    assert new == "[Cr{A}1,1,8,1,1 Cr{B}255,1,8,1,1]"


@pytest.mark.parametrize("rows", [5, 255])
def test_the_centre_row_is_the_whole_function_on_height_one(rows):
    torch = pytest.importorskip("torch")
    g = np.random.default_rng(rows)
    w = g.normal(size=(6, 4, rows, 1)).astype(np.float32); b = g.normal(size=6).astype(np.float32)
    x = torch.from_numpy(g.normal(size=(2, 4, 1, 30)).astype(np.float32))                 # height 1
    full = torch.nn.functional.conv2d(x, torch.from_numpy(w), torch.from_numpy(b), padding=(rows // 2, 0))
    kept = ops.drop_padding_rows(w, keep=rows // 2, axis=2)
    assert kept.shape == (6, 4, 1, 1)
    one = torch.nn.functional.conv2d(x, torch.from_numpy(kept), torch.from_numpy(b), padding=0)
    assert full.shape == one.shape
    np.testing.assert_allclose(one.numpy(), full.numpy(), atol=1e-5)
    assert w.size - kept.size == 6 * 4 * (rows - 1)                                       # what the rewrite drops


def test_another_row_is_not_the_function():
    """The control: the rows beside the centre multiply padding, so keeping one of them changes the output."""
    torch = pytest.importorskip("torch")
    g = np.random.default_rng(7)
    w = g.normal(size=(3, 2, 5, 1)).astype(np.float32)
    x = torch.from_numpy(g.normal(size=(1, 2, 1, 12)).astype(np.float32))
    full = torch.nn.functional.conv2d(x, torch.from_numpy(w), padding=(2, 0)).numpy()
    wrong = torch.nn.functional.conv2d(x, torch.from_numpy(ops.drop_padding_rows(w, keep=1, axis=2)), padding=0).numpy()
    assert np.abs(full - wrong).max() > 1e-2


def test_the_numbers_of_the_docstring():
    assert 85 * 512 * 254 == 11_054_080
