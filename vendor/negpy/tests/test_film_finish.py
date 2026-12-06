import numpy as np

from negpy.features.lab.logic import _LMS_TO_LAB, _RGB_TO_LMS, apply_film_finish


def _oklab(rgb):
    lms = np.cbrt(np.maximum(np.asarray(rgb, np.float32) @ _RGB_TO_LMS.T, 0.0))
    return lms @ _LMS_TO_LAB.T


def _chroma(rgb):
    lab = _oklab(rgb)
    return float(np.hypot(lab[..., 1], lab[..., 2]).mean())


def _patch(r, g, b):
    return np.full((4, 4, 3), (r, g, b), np.float32)


def test_off_is_the_identity():
    img = _patch(0.4, 0.2, 0.1)
    assert apply_film_finish(img, 0.0, 0.0, 0.0, 0.0) is img


def test_greys_stay_grey():
    grey = _patch(0.3, 0.3, 0.3)
    out = apply_film_finish(grey, 1.0, 1.0, 1.0, 1.0)
    assert np.allclose(out, grey, atol=1e-5)


def test_bright_colours_fade_toward_white_and_keep_their_lightness():
    bright = _patch(0.95, 0.75, 0.55)
    out = apply_film_finish(bright, 1.0, 0.0, 0.0, 0.0)
    assert _chroma(out) < 0.8 * _chroma(bright)
    assert abs(float(_oklab(out)[..., 0].mean()) - float(_oklab(bright)[..., 0].mean())) < 1e-3


def test_deep_shadows_lose_colour_and_midtones_keep_it():
    dark, mid = _patch(0.006, 0.0025, 0.0012), _patch(0.20, 0.12, 0.08)
    assert _chroma(apply_film_finish(dark, 0.0, 1.0, 0.0, 0.0)) < 0.5 * _chroma(dark)
    assert abs(_chroma(apply_film_finish(mid, 0.0, 1.0, 0.0, 0.0)) - _chroma(mid)) < 0.15 * _chroma(mid)


def test_strong_colours_compress_and_subtle_colours_gain():
    strong, subtle, grey = _patch(0.5, 0.05, 0.02), _patch(0.24, 0.17, 0.13), _patch(0.20, 0.195, 0.19)
    assert _chroma(apply_film_finish(strong, 0.0, 0.0, 1.0, 0.0)) < _chroma(strong)
    assert _chroma(apply_film_finish(subtle, 0.0, 0.0, 0.0, 1.0)) > 1.1 * _chroma(subtle)
    assert abs(_chroma(apply_film_finish(strong, 0.0, 0.0, 0.0, 1.0)) - _chroma(strong)) < 0.02 * _chroma(strong)
    assert abs(_chroma(apply_film_finish(grey, 0.0, 0.0, 0.0, 1.0)) - _chroma(grey)) < 0.02 * _chroma(grey)
