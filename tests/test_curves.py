"""Auto curves (dumbconvert/curves.py): one tone curve per channel, chosen per photo."""

import unittest

import numpy as np

from support import engine, negative, test_file, TMP
from dumbconvert import curves


class RulesTest(unittest.TestCase):
    def test_curves_rise_and_stay_in_range(self):
        rng = np.random.default_rng(1)
        for rgb in (rng.integers(0, 256, (120, 180, 3), dtype=np.uint8), np.full((60, 90, 3), 128, np.uint8)):
            k = np.array(curves.choose(rgb)).reshape(3, curves.KNOTS)
            self.assertTrue(np.all(np.diff(k, axis=1) >= 0), "a curve turns down")
            self.assertTrue(np.all((k >= 0) & (k <= 1)))

    def test_knots_match_negpy(self):
        from negpy.features.lab.models import CURVE_KNOTS
        self.assertEqual(curves.KNOTS, CURVE_KNOTS)
        self.assertTrue(all(len(p) == curves.KNOTS for p in curves.PRINT))

    def test_a_cast_is_pulled_toward_grey(self):
        rng = np.random.default_rng(2)
        grey = rng.integers(30, 220, (120, 180, 1)).repeat(3, -1).astype(float)
        warm = np.clip(grey * np.array([1.12, 1.0, 0.85]), 0, 255).astype(np.uint8)
        k = np.array(curves.choose(warm)).reshape(3, -1)
        mid = curves.KNOTS // 2
        self.assertLess(k[0, mid] - k[2, mid], 0.0, "the warm cast was not pulled back")

    def test_a_blue_sky_moves_the_ground_only_a_little(self):
        rng = np.random.default_rng(3)
        ground = rng.integers(40, 200, (80, 180, 1)).repeat(3, -1)
        sky = np.tile(np.array([120, 170, 230]), (40, 180, 1))
        with_sky = np.concatenate([sky, ground]).astype(np.uint8)
        a = np.array(curves.choose(with_sky)).reshape(3, -1)
        b = np.array(curves.choose(ground.astype(np.uint8))).reshape(3, -1)
        # the tone balance ignores sky; the overall balance counts it, gently
        self.assertLess(np.abs((a[2] - a[0]) - (b[2] - b[0])).max(), 0.1, "a blue sky turned the ground warm")

    def test_the_rebate_prints_black(self):
        rng = np.random.default_rng(4)
        pic = rng.integers(40, 220, (120, 180, 3), dtype=np.uint8)
        rebate = curves.encoded(np.array([[[40, 30, 24]]], np.uint8))[0, 0]
        plain = np.array(curves.choose(pic)).reshape(3, -1)
        black = np.array(curves.choose(pic, rebate)).reshape(3, -1)
        at = curves.encoded(np.array([[[40, 30, 24]]], np.uint8))[0, 0]
        xs = np.linspace(0, 1, curves.KNOTS)
        self.assertTrue(all(np.interp(at[c], xs, black[c]) < 0.01 for c in range(3)), "the rebate is not black")
        self.assertTrue(np.allclose(black[:, -12:], plain[:, -12:]), "the rebate rule moved the brighter tones")

    def test_rebate_found_only_when_the_scan_shows_one(self):
        rng = np.random.default_rng(5)
        pic = rng.integers(60, 220, (200, 300, 3), dtype=np.uint8)
        self.assertIsNone(curves.rebate_level(curves.encoded(pic)))
        strip = pic.copy()
        strip[:25] = (30, 22, 18)
        strip[5:20, ::30] = 250                       # sprocket holes
        self.assertIsNotNone(curves.rebate_level(curves.encoded(strip)))


class EngineTest(unittest.TestCase):
    def setUp(self):
        curves._cache.clear()

    def test_colour_frames_get_curves_and_bw_does_not(self):
        f = test_file("colour", dust=False)
        look = engine.Settings(develop="look")
        self.assertEqual(len(engine.to_config(look, path=f).lab.channel_curves), 3 * curves.KNOTS)
        self.assertEqual(engine.to_config(engine.Settings(develop="look", grayscale=True), path=f).lab.channel_curves, ())
        self.assertEqual(engine.to_config(look).lab.channel_curves, (), "no scan, nothing to measure")
        self.assertEqual(engine.to_config(engine.Settings(), path=f).lab.channel_curves, (), "Neutral, the default, has curves")

    def test_framing_and_sliders_do_not_change_the_curves(self):
        f = test_file("colour", dust=False)
        base = engine.auto_curves(f, engine.Settings())
        for kw in ({"crop": (0.3, 0.3, 0.7, 0.7)}, {"fine_rotation": 2.2}, {"exposure": 0.8}, {"temp": 0.5}):
            with self.subTest(kw):
                self.assertEqual(engine.auto_curves(f, engine.Settings(**kw)), base)

    def test_a_frame_is_measured_once(self):
        f = negative(TMP / "curves" / "once.tif", exposure=1.0, dust=False)
        ip = engine._processor()
        real, calls = ip.render_display_array, []
        ip.render_display_array = lambda *a, **kw: (calls.append(1), real(*a, **kw))[1]
        try:
            engine.auto_curves(f, engine.Settings())
            engine.auto_curves(f, engine.Settings(exposure=0.5))
        finally:
            ip.render_display_array = real
        self.assertEqual(len(calls), 1)

    def test_preview_and_export_settings_carry_the_same_curves(self):
        f = test_file("colour", dust=False)
        st = engine.Settings()
        self.assertEqual(engine.to_config(st, path=f, long_edge=800).lab.channel_curves,
                         engine.to_config(st, path=f).lab.channel_curves)


if __name__ == "__main__":
    unittest.main()
