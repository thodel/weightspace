"""wsp.permute on a small network of the group-A shape: reordering the units of a layer, with every weight that
reads them, leaves the function unchanged; the matching recovers a known permutation.

The network here is this file's own (torch), built to the layout the module documents: after the fourth conv a
frame's features are ``h * C + c``; an LSTM layer's output is ``[forward, backward]``. That the layout is kraken's
was checked on kraken itself (module docstring); this test holds the bookkeeping to it.
"""
import numpy as np
import pytest

from wsp import permute as P

torch = pytest.importorskip("torch")

HID, HEIGHT, WIDTH = 4, 16, 24              # input height 16 -> 2 rows after three max-pools
CH = {"C_0": 3, "C_3": 4, "C_6": 5, "C_9": 6}
N_OUT = 7


@pytest.fixture(autouse=True)
def small(monkeypatch):
    monkeypatch.setattr(P, "HID", HID)
    monkeypatch.setattr(P, "H9", HEIGHT // 8)


def tensors(seed: int) -> dict[str, np.ndarray]:
    g = np.random.default_rng(seed)
    t, prev = {}, 1
    for b in P.CONV:
        t[f"{b}.co.weight"] = g.normal(size=(CH[b], prev, 3, 3)).astype(np.float32)
        t[f"{b}.co.bias"] = g.normal(size=CH[b]).astype(np.float32)
        prev = CH[b]
    feat = (HEIGHT // 8) * CH["C_9"]
    for b in P.LSTM:
        for s in ("", "_reverse"):
            t[f"{b}.layer.weight_ih_l0{s}"] = (0.5 * g.normal(size=(4 * HID, feat))).astype(np.float32)
            t[f"{b}.layer.weight_hh_l0{s}"] = (0.5 * g.normal(size=(4 * HID, HID))).astype(np.float32)
            t[f"{b}.layer.bias_ih_l0{s}"] = g.normal(size=4 * HID).astype(np.float32)
            t[f"{b}.layer.bias_hh_l0{s}"] = g.normal(size=4 * HID).astype(np.float32)
        feat = 2 * HID
    t["O_18.lin.weight"] = g.normal(size=(N_OUT, 2 * HID)).astype(np.float32)
    t["O_18.lin.bias"] = g.normal(size=N_OUT).astype(np.float32)
    return t


def forward(t: dict, x: np.ndarray, collect: dict | None = None) -> np.ndarray:
    """x: (height, width) -> (frames, N_OUT). ``collect`` receives per block what ``subject.activations`` gives:
    a conv output flattened channel-major (C*H per frame), an LSTM output as it is."""
    F = torch.nn.functional
    h = torch.from_numpy(x.astype(np.float32))[None, None]
    for k, b in enumerate(P.CONV):
        h = torch.relu(F.conv2d(h, torch.from_numpy(t[f"{b}.co.weight"]), torch.from_numpy(t[f"{b}.co.bias"]), padding=1))
        if collect is not None:
            C, H, W = h.shape[1:]
            collect[b] = h[0].permute(2, 0, 1).reshape(W, C * H).numpy().copy()
        if k < 3:
            h = F.max_pool2d(h, 2)
    C, H, W = h.shape[1:]
    seq = h[0].permute(2, 1, 0).reshape(W, H * C)                    # feature j = h * C + c
    for b in P.LSTM:
        lstm = torch.nn.LSTM(seq.shape[1], HID, bidirectional=True)
        with torch.no_grad():
            for s in ("", "_reverse"):
                for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
                    getattr(lstm, f"{name}_l0{s}").copy_(torch.from_numpy(t[f"{b}.layer.{name}_l0{s}"]))
            seq = lstm(seq[:, None, :])[0][:, 0, :]
        if collect is not None:
            collect[b] = seq.numpy().copy()
    return (seq @ torch.from_numpy(t["O_18.lin.weight"]).T + torch.from_numpy(t["O_18.lin.bias"])).detach().numpy()


def random_perms(seed: int) -> dict[str, np.ndarray]:
    g = np.random.default_rng(seed)
    perms = {b: g.permutation(CH[b]) for b in P.CONV}
    for b in P.LSTM:
        perms[b] = np.concatenate([g.permutation(HID), HID + g.permutation(HID)])
    return perms


def image(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(HEIGHT, WIDTH))


def test_permuting_every_layer_leaves_the_function_unchanged():
    t = tensors(1)
    tp = P.permute_tensors(t, random_perms(2))
    assert any(not np.array_equal(t[n], tp[n]) for n in t)           # it did reorder something
    for s in (3, 4):
        np.testing.assert_allclose(forward(tp, image(s)), forward(t, image(s)), atol=1e-4)


@pytest.mark.parametrize("block", P.CONV + P.LSTM)
def test_permuting_one_layer_alone_leaves_the_function_unchanged(block):
    t = tensors(5)
    tp = P.permute_tensors(t, {block: random_perms(6)[block]})
    np.testing.assert_allclose(forward(tp, image(7)), forward(t, image(7)), atol=1e-4)


def test_permuting_only_the_outputs_of_a_layer_changes_the_function():
    """The control of the test above: without the reader's columns the reordering is not function-preserving."""
    t = tensors(5)
    p = random_perms(6)["C_3"]
    broken = dict(t)
    broken["C_3.co.weight"], broken["C_3.co.bias"] = t["C_3.co.weight"][p], t["C_3.co.bias"][p]
    assert np.abs(forward(broken, image(7)) - forward(t, image(7))).max() > 1e-2


def test_permute_does_not_change_its_input_or_untouched_blocks():
    t = tensors(8); before = {k: v.copy() for k, v in t.items()}
    tp = P.permute_tensors(t, {"C_0": random_perms(9)["C_0"]})
    assert all(np.array_equal(t[k], before[k]) for k in t)
    changed = {k.split(".")[0] for k in t if not np.array_equal(t[k], tp[k])}
    assert changed == {"C_0", "C_3"}                                  # its own rows and the next layer's input side


class Subject:
    """What wsp.permute asks of a subject: tensors() and activations(items, blocks)."""
    def __init__(self, t): self.t = t
    def tensors(self): return self.t
    def activations(self, items, blocks):
        out = {b: [] for b in blocks}
        for x in items:
            got = {}; forward(self.t, x, got)
            for b in blocks: out[b].append(got[b])
        return out


def test_unit_activations_puts_one_unit_per_column():
    t = tensors(10); items = [image(11), image(12)]
    acts = P.unit_activations(Subject(t), items)
    frames = 2 * WIDTH
    assert acts["C_0"].shape == (frames * HEIGHT, CH["C_0"])          # every (height, frame) position is a sample
    assert acts["C_9"].shape == (2 * (WIDTH // 8) * (HEIGHT // 8), CH["C_9"])
    assert acts["L_14"].shape == (2 * (WIDTH // 8), 2 * HID)
    got = {}; forward(t, items[0], got)
    C, H = CH["C_3"], HEIGHT // 2
    one = got["C_3"].reshape(-1, C, H)                                # frame, channel, height
    assert np.allclose(sorted(acts["C_3"][: one.shape[0] * H, 2]), sorted(one[:, 2, :].ravel()))


def test_correlation_matches_numpy_and_a_constant_column_is_zero():
    g = np.random.default_rng(13)
    A, B = g.normal(size=(200, 3)), g.normal(size=(200, 4))
    B[:, 1] = 2 * A[:, 0] + 1; B[:, 3] = 7.0
    C = P.correlation(A, B)
    assert C.shape == (3, 4) and np.isclose(C[0, 1], 1.0)
    assert np.isclose(C[2, 0], np.corrcoef(A[:, 2], B[:, 0])[0, 1])
    assert np.all(C[:, 3] == 0)


def test_match_recovers_the_permutation_and_aligning_undoes_it():
    pytest.importorskip("scipy")
    t = tensors(14); perms = random_perms(15)
    tb = P.permute_tensors(t, perms)                                  # B is A with its units reordered
    items = [image(s) for s in range(20, 26)]
    actsA, actsB = P.unit_activations(Subject(t), items), P.unit_activations(Subject(tb), items)
    m = P.match(actsA, actsB)
    for b in P.CONV + P.LSTM:
        live = ~m[b]["dead_A"]
        assert np.all(m[b]["corr"][live] > 0.999), b                  # every live unit finds itself
        assert np.array_equal(np.argsort(perms[b])[live], m[b]["perm"][live]), b
    aligned = P.permute_tensors(tb, {b: m[b]["perm"] for b in m})
    np.testing.assert_allclose(forward(aligned, image(30)), forward(t, image(30)), atol=1e-4)
    for b in P.LSTM:                                                  # matched within a direction only
        assert set(m[b]["perm"][:HID]) == set(range(HID)) and set(m[b]["perm"][HID:]) == set(range(HID, 2 * HID))


def test_match_refuses_readings_of_different_lines():
    pytest.importorskip("scipy")
    with pytest.raises(ValueError, match="the same lines"):
        P.match({"C_0": np.zeros((10, 3))}, {"C_0": np.zeros((11, 3))})


def test_rescaling_a_conv_channel_scales_its_output():
    t = tensors(16)
    scale = np.array([0.5, 2.0, 1.0, 3.0], dtype=np.float32)
    ts = P.rescale_conv(t, "C_3", scale)
    a, b = {}, {}
    forward(t, image(17), a); forward(ts, image(17), b)
    C, H = CH["C_3"], HEIGHT // 2
    ra, rb = a["C_3"].reshape(-1, C, H), b["C_3"].reshape(-1, C, H)
    np.testing.assert_allclose(rb, ra * scale[None, :, None], rtol=1e-5, atol=1e-5)
    assert t["C_3.co.weight"] is not ts["C_3.co.weight"] and np.array_equal(t["C_0.co.weight"], ts["C_0.co.weight"])


def test_block_tensors_names():
    assert P.block_tensors("C_6") == ["C_6.co.weight", "C_6.co.bias"]
    names = P.block_tensors("L_14")
    assert len(names) == 8 and names[0] == "L_14.layer.weight_ih_l0" and names[-1] == "L_14.layer.bias_hh_l0_reverse"
