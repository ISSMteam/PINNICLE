"""Unit tests for pinnicle.utils.transfer_learning on small torch networks.

These tests do not build a PINN or train anything: they check the weight loading,
prefix stripping and every freezing mode/target directly.
"""
import types

import pytest
from deepxde.backend import backend_name

pytestmark = pytest.mark.skipif(backend_name != "pytorch", reason="transfer learning only supports pytorch")
torch = pytest.importorskip("torch")
nn = torch.nn

from pinnicle.utils import transfer_learning as tl


def make_net():
    """3 Linear layers -> 6 parameters (weight + bias each)."""
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(2, 4), nn.Tanh(), nn.Linear(4, 4), nn.Tanh(), nn.Linear(4, 1))


def frozen_trainable(net):
    params = list(net.parameters())
    return sum(not p.requires_grad for p in params), sum(p.requires_grad for p in params)


# ---- helpers ---------------------------------------------------------------
def test_as_net_accepts_module_and_pinn_like_object():
    net = make_net()
    assert tl._as_net(net) is net
    pinn_like = types.SimpleNamespace(model=types.SimpleNamespace(net=net))
    assert tl._as_net(pinn_like) is net


@pytest.mark.parametrize("bad", [object(), types.SimpleNamespace(model=types.SimpleNamespace(net="not a module"))])
def test_as_net_rejects_other_objects(bad):
    with pytest.raises(TypeError):
        tl._as_net(bad)


@pytest.mark.parametrize("prefix, expected", [
    (None, []),
    ("net.", ["net."]),
    (("net.", "module."), ["net.", "module."]),
])
def test_normalize_prefix_strip(prefix, expected):
    assert tl._normalize_prefix_strip(prefix) == expected


def test_strip_prefixes_handles_nested_prefixes():
    state = {"module.net.0.weight": 1, "0.bias": 2}
    assert tl._strip_prefixes_from_state_dict(state, ["net.", "module."]) == {"0.weight": 1, "0.bias": 2}
    # no prefixes: returns an equal copy, not the same object
    out = tl._strip_prefixes_from_state_dict(state, [])
    assert out == state and out is not state


def test_load_state_dict_file_plain_and_wrapped(tmp_path):
    sd = make_net().state_dict()
    plain, wrapped = tmp_path / "plain.pt", tmp_path / "wrapped.pt"
    torch.save(sd, plain)
    torch.save({"state_dict": sd}, wrapped)
    for f in (plain, wrapped):
        loaded = tl._load_state_dict_file(str(f))
        assert loaded.keys() == sd.keys()


def test_load_state_dict_file_rejects_unsupported_format(tmp_path):
    f = tmp_path / "bad.pt"
    torch.save([1, 2, 3], f)
    with pytest.raises(TypeError):
        tl._load_state_dict_file(str(f))


def test_freeze_helpers_on_net_without_params():
    empty = nn.Sequential()
    assert tl._freeze_by_fraction_params(empty, 0.5) == (0, 0)
    assert tl._freeze_first_n_params(empty, 2) == (0, 0)


def test_freeze_linears_on_net_without_linear_layers():
    net = nn.Module()
    net.w = nn.Parameter(torch.zeros(2))
    assert tl._freeze_linear_layers(net, mode="all") == (0, 1)
    assert net.w.requires_grad


# ---- apply_transfer_learning: loading --------------------------------------
def test_apply_loads_weights_with_prefix_strip(tmp_path):
    src = make_net()
    with torch.no_grad():
        for p in src.parameters():
            p.fill_(0.5)
    f = tmp_path / "w.pt"
    torch.save({"net." + k: v for k, v in src.state_dict().items()}, f)

    dst = make_net()
    report = tl.apply_transfer_learning(dst, {"weights_path": str(f), "prefix_strip": "net."})

    assert report.loaded
    assert report.missing_keys == [] and report.unexpected_keys == []
    assert all(torch.all(p == 0.5) for p in dst.parameters())


def test_apply_non_strict_reports_mismatched_keys(tmp_path):
    sd = make_net().state_dict()
    sd["extra.weight"] = torch.zeros(1)
    del sd["4.bias"]
    f = tmp_path / "w.pt"
    torch.save(sd, f)

    report = tl.apply_transfer_learning(make_net(), {"weights_path": str(f), "strict": False})
    assert report.loaded and not report.used_strict
    assert report.unexpected_keys == ["extra.weight"]
    assert report.missing_keys == ["4.bias"]


def test_apply_strict_raises_on_mismatched_keys(tmp_path):
    sd = make_net().state_dict()
    sd["extra.weight"] = torch.zeros(1)
    f = tmp_path / "w.pt"
    torch.save(sd, f)
    with pytest.raises(RuntimeError):
        tl.apply_transfer_learning(make_net(), {"weights_path": str(f), "strict": True})


def test_apply_disabled_does_nothing(tmp_path):
    f = tmp_path / "w.pt"
    torch.save(make_net().state_dict(), f)
    net = make_net()
    before = [p.detach().clone() for p in net.parameters()]

    report = tl.apply_transfer_learning(net, {"enabled": False, "weights_path": str(f), "freeze": {"mode": "all"}})

    assert not report.loaded and report.how_frozen == "none"
    assert frozen_trainable(net) == (0, 6)
    assert all(torch.equal(a, b) for a, b in zip(before, net.parameters()))


def test_apply_default_cfg_unfreezes_everything():
    net = make_net()
    for p in net.parameters():
        p.requires_grad = False
    report = tl.apply_transfer_learning(net)
    assert not report.loaded
    assert report.how_frozen == "unfreeze_all"
    assert (report.frozen, report.trainable) == (0, 6) == frozen_trainable(net)


# ---- apply_transfer_learning: freezing -------------------------------------
@pytest.mark.parametrize("freeze, expected, how", [
    ({"mode": "all"}, (6, 0), "freeze_all_linears"),
    ({"mode": "fraction", "fraction": 2/3}, (4, 2), "freeze_fraction_linears"),
    ({"mode": "fraction", "fraction": -1.0}, (0, 6), "freeze_fraction_linears"),
    ({"mode": "first_n", "first_n": 1}, (2, 4), "freeze_first_n_linears(1)"),
    ({"mode": "first_n", "first_n": 99}, (6, 0), "freeze_first_n_linears(99)"),
    ({"mode": "FIRST_N", "first_n": 2}, (4, 2), "freeze_first_n_linears(2)"),
])
def test_apply_freeze_linears(freeze, expected, how):
    net = make_net()
    report = tl.apply_transfer_learning(net, {"freeze": freeze})
    assert (report.frozen, report.trainable) == expected == frozen_trainable(net)
    assert report.how_frozen.startswith(how)


@pytest.mark.parametrize("target", ["params", "parameters", "all"])
@pytest.mark.parametrize("freeze, expected, how", [
    ({"mode": "all"}, (6, 0), "freeze_all_params"),
    ({"mode": "fraction", "fraction": 0.5}, (3, 3), "freeze_fraction_params(0.5)"),
    ({"mode": "fraction", "fraction": 1.5}, (6, 0), "freeze_fraction_params(1.5)"),
    ({"mode": "first_n", "first_n": 1}, (1, 5), "freeze_first_n_params(1)"),
])
def test_apply_freeze_params(target, freeze, expected, how):
    net = make_net()
    with pytest.warns(UserWarning, match="Freezing by parameters"):
        report = tl.apply_transfer_learning(net, {"freeze": dict(freeze, target=target)})
    assert (report.frozen, report.trainable) == expected == frozen_trainable(net)
    assert report.how_frozen == how


def test_apply_freeze_params_freezes_in_parameter_order():
    net = make_net()
    with pytest.warns(UserWarning):
        tl.apply_transfer_learning(net, {"freeze": {"mode": "first_n", "first_n": 3, "target": "params"}})
    assert [p.requires_grad for p in net.parameters()] == [False, False, False, True, True, True]


def test_apply_unknown_mode_keeps_current_state():
    net = make_net()
    net[0].weight.requires_grad = False
    report = tl.apply_transfer_learning(net, {"freeze": {"mode": "foo"}})
    assert report.how_frozen == "unknown_mode(foo)"
    assert (report.frozen, report.trainable) == (1, 5) == frozen_trainable(net)
