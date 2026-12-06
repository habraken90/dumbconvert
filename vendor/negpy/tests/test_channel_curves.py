from dataclasses import replace

import numpy as np

from negpy.domain.models import WorkspaceConfig
from negpy.features.lab.logic import apply_channel_curves
from negpy.features.lab.models import CURVE_KNOTS, LabConfig, channel_curves_active

IDENTITY = tuple(np.tile(np.linspace(0.0, 1.0, CURVE_KNOTS), 3))


def _img():
    rng = np.random.default_rng(3)
    return rng.uniform(0.0, 1.0, (8, 8, 3)).astype(np.float32)


def test_off_is_the_identity():
    img = _img()
    assert apply_channel_curves(img, ()) is img


def test_straight_curves_change_nothing():
    img = _img()
    assert np.allclose(apply_channel_curves(img, IDENTITY), img, atol=1e-5)


def test_each_channel_takes_its_own_curve():
    k = np.tile(np.linspace(0.0, 1.0, CURVE_KNOTS), 3).reshape(3, -1)
    k[0] = np.minimum(k[0] * 1.2, 1.0)        # red brighter
    k[2] = k[2] * 0.8                         # blue darker
    grey = np.full((2, 2, 3), 0.2, np.float32)
    out = apply_channel_curves(grey, tuple(k.ravel()))
    assert out[0, 0, 0] > 0.2 > out[0, 0, 2]
    assert abs(float(out[0, 0, 1]) - 0.2) < 1e-5


def test_knots_are_on_the_encoded_scale():
    k = np.tile(np.linspace(0.0, 1.0, CURVE_KNOTS), 3).reshape(3, -1)
    k[:, (CURVE_KNOTS - 1) // 2] = 0.6        # encoded 0.5 -> 0.6
    v = np.float32(0.5 ** (563.0 / 256.0))
    out = apply_channel_curves(np.full((1, 1, 3), v, np.float32), tuple(k.ravel()))
    assert np.allclose(out, 0.6 ** (563.0 / 256.0), atol=1e-5)


def test_a_wrong_length_turns_the_curves_off():
    assert LabConfig(channel_curves=(0.5,) * 10).channel_curves == ()
    assert channel_curves_active(LabConfig(channel_curves=IDENTITY))


def test_the_curves_survive_the_flat_dict():
    cfg = replace(WorkspaceConfig(), lab=LabConfig(channel_curves=IDENTITY))
    again = WorkspaceConfig.from_flat_dict(cfg.to_dict())
    assert np.allclose(again.lab.channel_curves, IDENTITY)
