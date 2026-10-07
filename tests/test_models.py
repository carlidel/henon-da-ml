import math

import numpy as np
import pytest
import torch

from henonda.dataset import Lines
from henonda.models.baselines import (
    fit_fli_threshold,
    fit_lightgbm,
    monotone,
    predict_fli_threshold,
    predict_lightgbm,
)
from henonda.models.knob_regressor import KnobRegressor, tracked_angular_da
from henonda.models.survival import (
    TrainConfig,
    connected_da_torch,
    da_loss,
    survival_from_logits,
    survival_nll,
    train_member,
)


def test_survival_nll_hand_computed():
    logits = torch.tensor([[0.0, 1.0, -1.0], [2.0, -0.5, 0.3], [0.1, 0.2, 0.3], [5.0, 5.0, 5.0]])
    bins = torch.tensor([1, 3, 0, 2])
    valid = torch.tensor([True, True, True, False])

    def sig(x):
        return 1 / (1 + math.exp(-x))

    # event in bin 1: -log(1 - h0) - log h1
    a = -math.log(1 - sig(0.0)) - math.log(sig(1.0))
    # censored (bin = K = 3): -sum_k log(1 - h_k)
    b = -(math.log(1 - sig(2.0)) + math.log(1 - sig(-0.5)) + math.log(1 - sig(0.3)))
    # event in bin 0: -log h0
    c = -math.log(sig(0.1))
    got = survival_nll(logits, bins, valid).item()
    assert got == pytest.approx((a + b + c) / 3, rel=1e-6)


def test_survival_curve_and_da_hand_computed():
    logits = torch.tensor([[[0.0, 0.0]], [[math.log(3), 0.0]]]).reshape(1, 2, 2)
    s = survival_from_logits(logits)
    # orbit 0: h = (1/2, 1/2) -> S = (1/2, 1/4); orbit 1: h = (3/4, 1/2) -> S = (1/4, 1/8)
    np.testing.assert_allclose(s.numpy()[0], [[0.5, 0.25], [0.25, 0.125]], rtol=1e-6)
    r = torch.tensor([[0.2, 0.5]])
    da = connected_da_torch(r, s)
    # DA_k = 0.2 S0 + 0.3 S0 S1
    np.testing.assert_allclose(da.numpy()[0], [0.2 * 0.5 + 0.3 * 0.5 * 0.25,
                                               0.2 * 0.25 + 0.3 * 0.25 * 0.125], rtol=1e-6)
    surv_true = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])
    ld = da_loss(logits, torch.ones(1, 2), r, surv_true).item()
    true_da = np.array([0.5, 0.0])
    expect = np.mean(((da.numpy()[0] - true_da) / 0.5) ** 2)
    assert ld == pytest.approx(expect, rel=1e-6)


def _tiny_lines(n=8, n_r=6, k=3, seed=0):
    """Lines whose survival depends on one feature: overfittable."""
    gen = np.random.default_rng(seed)
    x = gen.normal(size=(n, n_r, 4)).astype(np.float32)
    bins = np.clip((x[..., 0] * 1.5 + 1.5).round().astype(int), 0, k)
    surv = (bins[..., None] > np.arange(k)).astype(np.int8)
    r = np.tile(np.linspace(0.1, 0.6, n_r), (n, 1))
    early = np.zeros((n, n_r), bool)
    early[0, -1] = True
    bins[0, -1] = -1
    return Lines(pair_id=np.array([f"p{i}" for i in range(n)]), config_id=np.arange(n),
                 split=np.array(["train"] * n), ood_family=np.array([""] * n),
                 seed_index=np.zeros(n), angle_index=np.zeros(n, int), x_orbit=x,
                 x_map=gen.normal(size=(n, 3)).astype(np.float32), r=r, early_lost=early,
                 bin_index=bins, surv=surv, time=np.zeros((n, n_r)), event=np.zeros((n, n_r)))


def test_tiny_survival_net_overfits():
    lines = _tiny_lines()
    tc = TrainConfig(epochs=300, lr=3e-3, weight_decay=0.0, batch_lines=8, d_model=32, heads=4,
                     dropout=0.0, lambda_da=0.1, seed=0)
    model, hist = train_member(lines, None, tc)
    assert hist[-1]["train"] < 0.05 * hist[0]["train"]
    from henonda.models.survival import predict_logits

    pred_bin = (survival_from_logits(torch.as_tensor(predict_logits(model, lines))) > 0.5).sum(-1)
    valid = ~lines.early_lost
    acc = (pred_bin.numpy()[valid] == lines.bin_index[valid]).mean()
    assert acc > 0.95


def test_fli_threshold():
    fli = np.array([0.1, 0.2, 0.3, 5.0, 6.0, np.nan])
    surv = np.array([[1, 1], [1, 1], [1, 0], [0, 0], [0, 0], [0, 0]])
    cuts = fit_fli_threshold(fli, surv)
    assert 0.3 < cuts[0] < 5.0 and 0.2 < cuts[1] < 0.3
    pred = predict_fli_threshold(fli, cuts)
    np.testing.assert_array_equal(pred, surv)


def test_lightgbm_separable_and_monotone():
    gen = np.random.default_rng(1)
    x = gen.normal(size=(600, 5))
    t = x[:, 0] + 0.1 * gen.normal(size=600)
    surv = np.stack([(t > c).astype(int) for c in (-1.0, 0.0, 1.0)], axis=1)
    models = fit_lightgbm(x[:400], surv[:400], x[400:500], surv[400:500], rounds=200)
    p = predict_lightgbm(models, x[500:])
    assert np.all(np.diff(p, axis=1) <= 0)
    from sklearn.metrics import roc_auc_score

    for k in range(3):
        assert roc_auc_score(surv[500:, k], p[:, k]) > 0.9
    # a horizon with one class falls back to a constant
    const = fit_lightgbm(x[:50], np.ones((50, 2), int))
    assert const == [1.0, 1.0]


def test_monotone():
    np.testing.assert_array_equal(monotone(np.array([[0.9, 0.95, 0.5, 0.6]])), [[0.9, 0.9, 0.5, 0.5]])


def test_knob_regressor_overfits_and_tracked_da():
    lines = _tiny_lines()
    da = tracked_angular_da(lines)
    assert da.shape == (8, 3) and np.all(np.diff(da, axis=1) <= 1e-12)
    gen = np.random.default_rng(0)
    x = gen.normal(size=(40, 3)).astype(np.float32)
    y = np.column_stack([x[:, 0] ** 2, np.sin(x[:, 1]), x[:, 2]]).astype(np.float32)
    m = KnobRegressor(hidden=64, epochs=1500, lr=3e-3).fit(x, y)
    assert np.mean((m.predict(x) - y) ** 2) < 0.02 * np.var(y)


def test_training_resumes_bit_for_bit(tmp_path):
    """An interruption after epoch 2 + resume from the epoch checkpoint gives
    exactly the weights of an uninterrupted run."""
    lines = _tiny_lines()
    tc = TrainConfig(epochs=5, lr=3e-3, weight_decay=0.01, batch_lines=4, d_model=16, heads=2,
                     dropout=0.1, seed=3)
    ref, _ = train_member(lines, lines, tc)

    class Stop(Exception):
        pass

    def crash(msg):
        if "epoch 2/" in msg:
            raise Stop

    ck = tmp_path / "m.ckpt"
    with pytest.raises(Stop):
        train_member(lines, lines, tc, log=crash, ckpt_path=ck)
    assert ck.exists()
    msgs = []
    resumed, hist = train_member(lines, lines, tc, log=msgs.append, ckpt_path=ck)
    assert any("resuming from epoch 2" in m for m in msgs) and len(hist) == 5
    for (k, a), b in zip(ref.state_dict().items(), resumed.state_dict().values()):
        assert torch.equal(a, b), k
