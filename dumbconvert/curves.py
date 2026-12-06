"""DC Conversion: three tone curves per photo, one per channel, set by a few rules from the frame itself.

A small render of the frame, converted with the look at its defaults, is measured once. Per channel:
1. Stretch: each channel moves half way toward its own darkest and brightest 0.5 %, which takes out
   a tint that sits in the black or the white end.
2. Balance: each channel's average goes 40 % of the way toward a shared midtone, by a power, so black
   and white stay where they are. A photo leans toward grey without losing its own colour.
3. Balance per tone: shadows, midtones and highlights each go 30 % toward grey. Blue and cyan areas
   (sky, water, shade) never count: they are blue by nature, not a cast.
4. Print: one fixed curve per channel gives the final contrast and character.
5. Rebate: when the scan shows the film's unexposed border, tones at its level print black.
NegPy draws the result (lab `channel_curves`, both engines) after every slider, so the preview, the
full size and the export agree, and the sliders move from it.
"""

from __future__ import annotations

import threading

import numpy as np

ENABLED = True
ANALYSIS_EDGE = 640            # px, long edge of the analysis render
KNOTS = 33                     # per channel: NegPy's lab.models.CURVE_KNOTS
EDGE = 0.05                    # share of each side of the picture left out of the statistics

STRETCH = 0.5                  # share of the way toward the channel's own end points
STRETCH_LOW, STRETCH_HIGH = 0.5, 99.5     # percentiles of those end points
BALANCE = 0.4                  # share of the way each channel's average goes toward the target
TARGET = 0.45                  # the shared midtone, encoded
TONE_BALANCE = 0.3             # share of the way each tone band goes toward grey
TONE_BANDS = (0.2, 0.45, 0.7)  # band centres, encoded
TONE_WIDTH = 0.12              # half width of a band
COOL_BLUE = 0.03               # blue above red by this much (and green above red): sky, water, shade
REBATE_TOE = 0.06              # the smooth transition above the rebate's level, encoded

# The print: output for encoded inputs 0, 1/32, ... 1, per channel (R, G, B).
PRINT = (
    (0.0333, 0.0506, 0.0687, 0.0953, 0.1489, 0.2083, 0.2629, 0.3138, 0.3606, 0.4032, 0.4422, 0.4791, 0.5133,
     0.5453, 0.5736, 0.6003, 0.6261, 0.6527, 0.6775, 0.7018, 0.7252, 0.748, 0.7687, 0.7886, 0.8089, 0.8292,
     0.8504, 0.8725, 0.8959, 0.921, 0.9478, 0.9668, 0.9772),
    (0.0323, 0.0436, 0.0589, 0.0834, 0.1289, 0.1839, 0.2376, 0.2873, 0.3353, 0.3792, 0.4212, 0.4602, 0.4972,
     0.5315, 0.5643, 0.5944, 0.6239, 0.652, 0.6774, 0.702, 0.7256, 0.7489, 0.7715, 0.793, 0.8152, 0.8365,
     0.8584, 0.8817, 0.9052, 0.9296, 0.9545, 0.9735, 0.9798),
    (0.0337, 0.0411, 0.0553, 0.076, 0.1134, 0.1655, 0.2191, 0.2695, 0.3195, 0.366, 0.4109, 0.4537, 0.4933,
     0.5293, 0.563, 0.5958, 0.6288, 0.6614, 0.6914, 0.7176, 0.7428, 0.7686, 0.7932, 0.8157, 0.8383, 0.8593,
     0.88, 0.9017, 0.9232, 0.9456, 0.9651, 0.9731, 0.976),
)
GAMMA = 563.0 / 256.0          # NegPy's encoded scale: the curves' domain
_SRGB_TO_ADOBE = np.linalg.inv(np.array([[0.5767309, 0.1855540, 0.1881852], [0.2973769, 0.6273491, 0.0752741],
                                         [0.0270343, 0.0706872, 0.9911085]])) @ np.array(
    [[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
_GRID = np.linspace(0.0, 1.0, KNOTS)


def encoded(rgb: np.ndarray) -> np.ndarray:
    """sRGB uint8 -> NegPy's working space, encoded (Adobe RGB primaries, 563/256 power)."""
    a = rgb.astype(np.float64) / 255.0
    lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    return np.clip(lin @ _SRGB_TO_ADOBE.T, 0.0, 1.0) ** (1.0 / GAMMA)


def _inner(a: np.ndarray) -> np.ndarray:
    h, w = a.shape[:2]
    return a[int(h * EDGE): int(h * (1 - EDGE)), int(w * EDGE): int(w * (1 - EDGE))]


def rebate_level(e: np.ndarray) -> np.ndarray | None:
    """The film rebate's colour (encoded), when the scan shows one: whole rows or columns in the outer 15 %
    made of dark film and bright sprocket holes. None when there is no rebate."""
    h, w = e.shape[:2]
    lum = e.mean(-1)
    dark = lum < np.percentile(lum, 8) + 0.04
    holes = lum > 0.85
    found = []
    for axis, n in ((1, h), (0, w)):
        either, film = (dark | holes).mean(axis=axis), dark.mean(axis=axis)
        m = int(0.15 * n)
        for i in list(range(m)) + list(range(n - m, n)):
            if either[i] > 0.92 and film[i] > 0.4:
                found.append(e[i][dark[i]] if axis == 1 else e[:, i][dark[:, i]])
    if not found:
        return None
    px = np.concatenate(found)
    return np.median(px, axis=0) if len(px) > 0.01 * h * w else None


def _shape(x: np.ndarray, lo: np.ndarray, hi: np.ndarray, g: np.ndarray) -> np.ndarray:
    return np.clip((x - lo) / np.maximum(hi - lo, 1e-3), 0.0, 1.0) ** g


def choose(picture: np.ndarray, rebate: np.ndarray | None = None) -> tuple:
    """The frame's curves (KNOTS per channel, R then G then B, on NegPy's encoded 0..1 scale) from an sRGB
    uint8 render of its picture, and the rebate's encoded colour when the scan shows one."""
    x = _inner(encoded(picture)).reshape(-1, 3)
    lo = STRETCH * np.percentile(x, STRETCH_LOW, axis=0)
    hi = 1.0 - STRETCH * (1.0 - np.percentile(x, STRETCH_HIGH, axis=0))
    m = np.clip((x.mean(0) - lo) / np.maximum(hi - lo, 1e-3), 0.02, 0.98)
    g = np.maximum(1.0 + BALANCE * (np.log(TARGET) / np.log(m) - 1.0), 0.25)

    v = _shape(x, lo, hi, g)
    lum = v.mean(1)
    counted = ~((v[:, 2] > v[:, 0] + COOL_BLUE) & (v[:, 1] > v[:, 0]))
    at, shift = [0.0], [np.zeros(3)]
    for c in TONE_BANDS:
        band = counted & (np.abs(lum - c) < TONE_WIDTH)
        if band.mean() >= 0.01:
            mean = v[band].mean(0)
            at.append(c)
            shift.append(TONE_BALANCE * (mean.mean() - mean))
    at.append(1.0)
    shift.append(np.zeros(3))
    S = np.array(shift)

    def curve(c: int, inp: np.ndarray) -> np.ndarray:
        u = _shape(inp, lo[c], hi[c], g[c])
        u = np.clip(u + np.interp(u, at, S[:, c]), 0.0, 1.0)
        return np.interp(u, np.linspace(0.0, 1.0, len(PRINT[c])), PRINT[c])

    k = np.array([curve(c, _GRID) for c in range(3)])
    if rebate is not None:
        k = rebate_black(k, rebate)
    k = np.maximum.accumulate(np.clip(k, 0.0, 1.0), axis=1)
    return tuple(float(v) for v in k.ravel())


def rebate_black(k: np.ndarray, rebate: np.ndarray) -> np.ndarray:
    """Curves (3 x KNOTS) changed so the rebate's encoded colour prints black: tones at its level go to 0
    through a short smooth toe, and every brighter tone keeps its value."""
    k = np.array(k, dtype=np.float64)
    for c in range(3):
        r = float(np.interp(rebate[c], _GRID, k[c]))
        top = r + REBATE_TOE
        t = np.clip((k[c] - r) / REBATE_TOE, 0.0, 1.0)
        s = REBATE_TOE / top                           # the toe meets the curve with its value and slope
        k[c] = np.where(k[c] < top, top * ((3 - s) * t * t + (s - 2) * t ** 3), k[c])
    return k


_cache: dict = {}
_lock = threading.Lock()


def cached(key):
    with _lock:
        return _cache.get(key)


def remember(key, value) -> None:
    with _lock:
        if len(_cache) > 512:
            _cache.clear()
        _cache[key] = value
