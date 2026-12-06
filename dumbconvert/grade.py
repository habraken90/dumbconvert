"""The grade of "DC Conversion + Grade": DumbConvert's own finish, layered on DC Conversion (dumbconvert/curves.py).

Every frame:
- 5 % less saturation, with colours kept apart: subtle colours a little stronger, strong ones calmer
  (NegPy's film finish: chroma lift and knee).
Per frame, from the frame as DC Conversion prints it, like the edit before an export:
- brightness: the midtone moves toward a print's (half way; a night frame barely, a bright frame gently);
- warmth: the near-grey parts move toward a slightly warm white (sky, water and shade never count);
- sky detail: when the brightest parts run near white, Highlights come down before the print;
- highlights held back in the print, never blown: a print shoulder always, stronger when the frame's
  highlights run near white, and large bright areas (skies) held back like dodging (NegPy's tone mask);
- shadow and highlight colour: the cast left in the near-grey shadows and highlights after DC Conversion goes
  (sky, water and shade never count), as a change to DC Conversion's curves at those tones;
- skies and water calmer: blues and cyans lose saturation, more when the frame's blues are strong.
Every frame, at the end of the curves:
- a touch of warmth in the shadows (deep blues warm a little) and a faint warm cream in the highlights;
- a gentle roll-off into white, so the brightest tones ease in instead of clipping.
DC Conversion's curves (dumbconvert/curves.py) do the main balance and print the film's border black. Everything is
a control both of NegPy's engines render; the user's sliders add on top.
"""

from __future__ import annotations

import threading

import numpy as np

ANALYSIS_EDGE = 640            # px, long edge of the analysis render
TARGET_L = 54.0                # median L* a frame moves toward
BRIGHTEN = 0.6                 # share of the way a dark frame goes up (a frame is never made darker)
PROTECT = (0.55, 0.95)         # encoded levels over which the brightening fades out: highlights and sky keep
NIGHT_L = 22.0                 # median L* under which a frame is a night or low-key frame: it barely moves
NIGHT_SHARE = 0.15             # ... share of the way it goes
WARM_B = 3.0                   # b* the near-greys move toward: a slightly warm white (never cooler)
WARM_SHARE = 0.7               # share of the way
HIGHLIGHT_HOLD = 0.3           # most Highlights comes down when the frame's brightest run into white
SATURATION = 0.95              # of the saturation
CHROMA_LIFT = 0.35             # NegPy film finish: subtle colours up
CHROMA_KNEE = 0.30             # ... strong colours calmer
SHOULDER = (0.25, 0.65)        # print shoulder: always, up to this when the highlights run near white
TONE_MASK = (0.0, 0.22)        # large bright areas held back: none .. this, by the frame's bright share
SHADOWS_L, HIGHLIGHTS_L = (8.0, 35.0), (70.0, 94.0)   # L* of the two tone bands whose colour is evened out
NEUTRAL_C = 10.0               # C* under which a pixel can tell a cast
COOL = (-1.5, 3.0)             # b* below and a* below: sky, water, shade: blue by nature, never a cast
TONE_STRENGTH = 0.6            # share of a well-evidenced cast that goes
TONE_MAX = 0.04                # largest change per band, encoded
WARM_SHADOWS = (0.18, (0.006, 0.0, -0.010))       # encoded level, R G B change: deep blues warm a touch
WARM_HIGHLIGHTS = (0.80, (0.004, 0.0, -0.006))    # ... a faint warm cream
ROLL_KNEE, ROLL_WHITE = 0.78, 0.99                # the curves ease from this level into this white
BLUE_CHROMA = (14.0, 30.0)     # C* of the frame's strong blues (90th percentile) over which they calm
BLUE_CALM = 0.18               # most saturation the blue band loses (the aqua band 0.8 of it)


def apply(flat: dict, look: dict) -> None:
    """The grade on a frame's NegPy settings: the same for every frame, plus what `look` measured on it
    (auto_grade in engine.py). The tone colour changes the curves already in `flat`."""
    flat["saturation"] = flat.get("saturation", 1.0) * SATURATION
    flat["film_chroma_lift"] = CHROMA_LIFT
    flat["film_chroma_knee"] = CHROMA_KNEE
    for k in ("shoulder", "contrast_mask_strength"):
        if k in look:
            flat[k] = look[k]
    if look.get("highlight_hold"):
        flat["tone_highlights"] = flat.get("tone_highlights", 0.0) - look["highlight_hold"]
    calm = look.get("blue_calm", 0.0)
    if calm:
        sat = list(flat.get("hsl_saturation", (0.0,) * 8))
        sat[4] -= 0.8 * calm                       # aqua
        sat[5] -= calm                             # blue
        flat["hsl_saturation"] = tuple(sat)
    if flat.get("channel_curves"):
        k = np.array(flat["channel_curves"], dtype=np.float64).reshape(3, -1)
        bands = sorted(list(look.get("tone_shift", [])) + [WARM_SHADOWS, WARM_HIGHLIGHTS])
        for c in range(3):
            at = [0.0] + [b[0] for b in bands] + [1.0]
            k[c] = k[c] + np.interp(k[c], at, [0.0] + [b[1][c] for b in bands] + [0.0])
        k = _edit(k, look.get("gamma", 1.0), look.get("warm", 0.0))
        k = np.where(k > ROLL_KNEE, ROLL_KNEE + (1 - ROLL_KNEE) * _ease((k - ROLL_KNEE) / (1 - ROLL_KNEE)), k)
        k = np.maximum.accumulate(np.clip(k, 0.0, 1.0), axis=1)
        flat["channel_curves"] = tuple(float(v) for v in k.ravel())


def _edit(v: np.ndarray, gamma: float, warm: float) -> np.ndarray:
    """Brightness (a power on the shadows and midtones, fading out over PROTECT so highlights keep) and
    warmth (red up, blue down, most in the midtones) on encoded values, R G B along the first axis."""
    v = np.clip(v, 0.0, 1.0)
    t = np.clip((v - PROTECT[0]) / (PROTECT[1] - PROTECT[0]), 0.0, 1.0)
    keep = t * t * (3 - 2 * t)                     # 0 below PROTECT, 1 above: the highlights keep their values
    v = v ** gamma * (1 - keep) + v * keep
    mid = 4.0 * v * (1.0 - v)
    return np.stack([v[0] + warm * mid[0], v[1], v[2] - warm * mid[2]])


def _ease(t: np.ndarray) -> np.ndarray:
    """0..1 -> 0..(white share), slope 1 at 0 (meets the curve below the knee) and gentler toward white."""
    a = 1.0 - (ROLL_WHITE - ROLL_KNEE) / (1.0 - ROLL_KNEE)
    return t - a * t * t


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """CIELAB (D65) of sRGB uint8 values."""
    a = rgb.astype(np.float64) / 255.0
    lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    xyz = lin @ np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750],
                          [0.0193339, 0.1191920, 0.9503041]]).T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    return np.stack([116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])], -1)


def _inner(a: np.ndarray, f: float = 0.04) -> np.ndarray:
    h, w = a.shape[:2]
    return a[int(h * f): int(h * (1 - f)), int(w * f): int(w * (1 - f))]


def highlights(picture: np.ndarray) -> dict:
    """Shoulder and tone mask from how close the frame's highlights run to white and how much of it is bright."""
    x = _inner(picture)
    lum = x.astype(np.float64).mean(-1) / 255.0
    near = float(np.percentile(lum, 99.5))
    clipped = float((x.max(-1) >= 250).mean())
    bright = float((lum > 0.8).mean())
    t = np.clip((near - 0.85) / 0.13, 0, 1) * 0.6 + np.clip(clipped / 0.02, 0, 1) * 0.4
    return dict(shoulder=float(SHOULDER[0] + (SHOULDER[1] - SHOULDER[0]) * t),
                contrast_mask_strength=float(TONE_MASK[0] + (TONE_MASK[1] - TONE_MASK[0])
                                             * np.clip((bright - 0.05) / 0.3, 0, 1)))


def _decoded(e: np.ndarray) -> np.ndarray:
    """Encoded working-space values back to sRGB uint8 (the inverse of curves.encoded)."""
    from dumbconvert.curves import _SRGB_TO_ADOBE, GAMMA
    lin = np.clip(np.clip(e, 0.0, 1.0) ** GAMMA @ np.linalg.inv(_SRGB_TO_ADOBE).T, 0.0, 1.0)
    s = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)
    return (s * 255.0 + 0.5).astype(np.uint8)


def edit(picture: np.ndarray) -> dict:
    """Brightness (a power) and warmth for the frame as DC Conversion prints it, each found by trying it on the
    picture itself: the median toward TARGET_L, the near-greys toward WARM_B."""
    from dumbconvert.curves import encoded
    x = _inner(picture)[::2, ::2]
    e = encoded(x).reshape(-1, 3).T
    lab = srgb_to_lab(x).reshape(-1, 3)
    L0 = float(np.median(lab[:, 0]))
    share = NIGHT_SHARE if L0 < NIGHT_L else BRIGHTEN
    want_L = L0 + share * max(TARGET_L - L0, 0.0)
    gammas = np.exp(np.linspace(np.log(0.6), 0.0, 41))
    gamma = float(min(gammas, key=lambda g: abs(float(np.median(srgb_to_lab(_decoded(_edit(e, g, 0.0).T))[:, 0])) - want_L)))
    sky = (lab[:, 0] > 70) & (lab[:, 2] < COOL[0]) & (lab[:, 1] < COOL[1])      # bright and blue: sky, never a cast
    grey = (np.hypot(lab[:, 1], lab[:, 2]) < 12) & ~sky & (lab[:, 0] > 20) & (lab[:, 0] < 92)
    warm = 0.0
    if grey.mean() > 0.03:
        b0 = float(srgb_to_lab(_decoded(_edit(e[:, grey], gamma, 0.0).T))[:, 2].mean())
        want_b = b0 + WARM_SHARE * max(WARM_B - b0, 0.0)
        warms = np.linspace(0.0, 0.04, 21)
        warm = float(min(warms, key=lambda w: abs(float(srgb_to_lab(_decoded(_edit(e[:, grey], gamma, w).T))[:, 2].mean()) - want_b)))
    return dict(gamma=gamma, warm=warm)


def highlight_hold(picture: np.ndarray) -> float:
    """How far Highlights comes down: by how much of the frame runs into white (sky detail)."""
    lab = srgb_to_lab(_inner(picture)[::2, ::2])
    near = float(np.percentile(lab[..., 0], 99.5))
    bright = float((lab[..., 0] > 90).mean())
    return float(HIGHLIGHT_HOLD * np.clip(np.clip((near - 92) / 6, 0, 1) * 0.6 + np.clip(bright / 0.1, 0, 1) * 0.4, 0, 1))


def tone_shift(picture: np.ndarray) -> list:
    """Per tone band (shadows, highlights) with enough near-grey pixels: (its encoded level, the change per
    channel at that level that takes its cast out). Measured on the frame as DC Conversion prints it."""
    from dumbconvert.curves import encoded
    x = _inner(picture)
    lab = srgb_to_lab(x)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    e = encoded(x)
    grey = (np.hypot(a, b) < NEUTRAL_C) & ~((b < COOL[0]) & (a < COOL[1]))
    out = []
    for lo, hi in (SHADOWS_L, HIGHLIGHTS_L):
        w = grey & (L >= lo) & (L <= hi)
        share = float(w.mean())
        if share < 0.01:
            continue
        m = e[w].mean(0)
        trust = float(np.clip((share - 0.01) / 0.08, 0.0, 1.0))
        shift = np.clip(TONE_STRENGTH * trust * (m.mean() - m), -TONE_MAX, TONE_MAX)
        out.append((float(m.mean()), [float(v) for v in shift]))
    return out


def blue_calm(picture: np.ndarray) -> float:
    """How much saturation the blues and cyans lose: none for quiet blues, BLUE_CALM for strong ones."""
    lab = srgb_to_lab(_inner(picture)[::2, ::2])
    a, b = lab[..., 1], lab[..., 2]
    blue = (b < -6) & (a < 12)
    if blue.mean() < 0.02:
        return 0.0
    c90 = float(np.percentile(np.hypot(a[blue], b[blue]), 90))
    return float(BLUE_CALM * np.clip((c90 - BLUE_CHROMA[0]) / (BLUE_CHROMA[1] - BLUE_CHROMA[0]), 0.0, 1.0))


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
