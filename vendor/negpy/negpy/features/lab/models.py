from dataclasses import dataclass
from enum import StrEnum


class SharpenMethod(StrEnum):
    USM = "usm"
    RL = "rl"


CURVE_KNOTS = 33      # points per channel curve, at 0, 1/32, ... 1 of the encoded scale


@dataclass(frozen=True)
class LabConfig:
    """
    Scanner emulation (Sharpening, CLAHE).

    Spectral crosstalk moved to ProcessConfig (capture-side, negative-density
    domain) — `color_separation`/`crosstalk_*` here are migrated by
    WorkspaceConfig.from_flat_dict.
    """

    saturation: float = 1.0
    skin_protection: float = 0.5
    clahe_strength: float = 0.0
    sharpen: float = 0.25
    sharpen_method: SharpenMethod = SharpenMethod.USM
    sharpen_radius: float = 1.0
    sharpen_masking: float = 0.1
    # On, sharpen_masking is an offset on the grain measured in the buffer being sharpened.
    sharpen_auto_masking: bool = False
    chroma_denoise: float = 2.5
    glow_amount: float = 0.0
    halation_strength: float = 0.0
    # Colour mixer: per hue band (HSL_BANDS: red, orange, yellow, green, aqua, blue, purple, magenta),
    # a hue shift, a saturation change and a luminance change, each -1..1. CPU only (see hsl_active).
    hsl_hue: tuple = (0.0,) * 8
    hsl_saturation: tuple = (0.0,) * 8
    hsl_luminance: tuple = (0.0,) * 8
    # Exposure of the positive, in stops, and the four tone ranges (-1..1), applied last
    # (see logic.apply_exposure and logic.apply_tone): Lightroom-like Highlights, Shadows, Whites, Blacks
    exposure_ev: float = 0.0
    tone_highlights: float = 0.0
    tone_shadows: float = 0.0
    tone_whites: float = 0.0
    tone_blacks: float = 0.0
    # White balance on the positive, like a raw converter's Temp and Tint (-1..1, logic.apply_wb)
    wb_temp: float = 0.0
    wb_tint: float = 0.0
    # Film finish on the positive (logic.apply_film_finish), each 0..1, 0 = off: bright colours fade toward
    # white (film_rolloff), deep shadows hold less colour (film_shadow_chroma), strong colours compress
    # (film_chroma_knee) and subtle colours gain (film_chroma_lift), the way a colour print renders them.
    film_rolloff: float = 0.0
    film_shadow_chroma: float = 0.0
    film_chroma_knee: float = 0.0
    film_chroma_lift: float = 0.0
    # Channel curves on the finished positive (logic.apply_channel_curves): CURVE_KNOTS values per channel
    # (R, then G, then B) on the encoded 0..1 scale, evenly spaced; empty = off. Applied last.
    channel_curves: tuple = ()

    def __post_init__(self) -> None:
        for name in ("hsl_hue", "hsl_saturation", "hsl_luminance"):
            values = tuple(float(v) for v in getattr(self, name))
            object.__setattr__(self, name, (values + (0.0,) * 8)[:8])
        curves = tuple(float(v) for v in self.channel_curves)
        object.__setattr__(self, "channel_curves", curves if len(curves) == 3 * CURVE_KNOTS else ())


def film_finish_active(lab: "LabConfig") -> bool:
    """The film finish changes the picture."""
    return any((lab.film_rolloff, lab.film_shadow_chroma, lab.film_chroma_knee, lab.film_chroma_lift))


def channel_curves_active(lab: "LabConfig") -> bool:
    """The channel curves change the picture."""
    return bool(lab.channel_curves)


def hsl_active(lab: "LabConfig") -> bool:
    """Whether the colour mixer changes anything."""
    return any(v != 0.0 for v in lab.hsl_hue + lab.hsl_saturation + lab.hsl_luminance)
