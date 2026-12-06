"""Develop presets: Neutral (the plain conversion), DC Conversion (dumbconvert/curves.py), DC Conversion + Grade (dumbconvert/grade.py on top)."""

import unittest

import numpy as np

from support import engine, test_file
from dumbconvert import curves, grade


class GradeRulesTest(unittest.TestCase):
    def test_bright_frames_get_more_highlight_hold(self):
        rng = np.random.default_rng(1)
        mid = rng.integers(40, 180, (120, 180, 3), dtype=np.uint8)
        bright = mid.copy()
        bright[:50] = 252                              # a sky running into white
        a, b = grade.highlights(mid), grade.highlights(bright)
        self.assertGreater(b["shoulder"], a["shoulder"])
        self.assertGreater(b["contrast_mask_strength"], a["contrast_mask_strength"])
        self.assertGreaterEqual(a["shoulder"], grade.SHOULDER[0], "the highlights are always held back a little")


    def test_dark_frames_brighten_bright_ones_stay_and_nights_barely_move(self):
        rng = np.random.default_rng(4)
        dim = rng.integers(25, 110, (120, 180, 3), dtype=np.uint8)
        bright = rng.integers(140, 240, (120, 180, 3), dtype=np.uint8)
        night = rng.integers(0, 45, (120, 180, 3), dtype=np.uint8)
        self.assertLess(grade.edit(dim)["gamma"], 0.9, "a dim frame was not brightened")
        self.assertEqual(grade.edit(bright)["gamma"], 1.0, "a bright frame was changed")
        self.assertGreater(grade.edit(night)["gamma"], grade.edit(dim)["gamma"], "a night frame was lifted like a dim one")

    def test_cool_greys_warm_and_warm_ones_stay(self):
        rng = np.random.default_rng(7)
        grey = rng.integers(60, 200, (120, 180, 1)).repeat(3, -1).astype(float)
        cool = np.clip(grey * np.array([0.96, 1.0, 1.04]), 0, 255).astype(np.uint8)
        warm = np.clip(grey * np.array([1.08, 1.0, 0.9]), 0, 255).astype(np.uint8)
        self.assertGreater(grade.edit(cool)["warm"], 0.0)
        self.assertEqual(grade.edit(warm)["warm"], 0.0)

    def test_a_cast_left_in_the_shadows_goes_but_sky_does_not_count(self):
        rng = np.random.default_rng(5)
        dark = rng.integers(25, 60, (120, 180, 1)).repeat(3, -1).astype(float)
        magenta = np.clip(dark * np.array([1.06, 0.94, 1.06]), 0, 255).astype(np.uint8)
        bands = grade.tone_shift(magenta)
        self.assertTrue(bands, "no shadow band found")
        level, shift = bands[0]
        self.assertGreater(shift[1], 0, "the magenta in the shadows was not pulled toward green")
        sky = np.tile(np.array([170, 200, 235], np.uint8), (120, 180, 1))
        self.assertEqual(grade.tone_shift(sky), [], "a blue sky was taken for a highlight cast")

    def test_the_tone_shift_bends_the_curves_only_near_its_band(self):
        k = tuple(np.tile(np.linspace(0, 1, curves.KNOTS), 3))
        flat = {"channel_curves": k}
        grade.apply(flat, {"tone_shift": [(0.2, [0.02, -0.02, 0.0])]})
        out = np.array(flat["channel_curves"]).reshape(3, -1)
        xs = np.linspace(0, 1, curves.KNOTS)
        self.assertGreater(np.interp(0.2, xs, out[0]), 0.2)
        self.assertLess(np.interp(0.2, xs, out[1]), 0.2)
        self.assertAlmostEqual(out[0, 0], 0.0)

    def test_white_rolls_off_gently_and_shadows_warm_a_touch(self):
        k = tuple(np.tile(np.linspace(0, 1, curves.KNOTS), 3))
        flat = {"channel_curves": k}
        grade.apply(flat, {})
        out = np.array(flat["channel_curves"]).reshape(3, -1)
        xs = np.linspace(0, 1, curves.KNOTS)
        self.assertTrue(np.all(out[:, -1] <= grade.ROLL_WHITE + 1e-9), "white still clips")
        self.assertTrue(np.all(np.diff(out, axis=1) >= 0))
        at = grade.WARM_SHADOWS[0]
        self.assertGreater(np.interp(at, xs, out[0]), np.interp(at, xs, out[2]), "the shadows did not warm")
        self.assertLess(abs(np.interp(0.5, xs, out[1]) - 0.5), 0.01, "the midtones moved")

    def test_strong_blues_calm_and_quiet_ones_stay(self):
        rng = np.random.default_rng(6)
        ground = rng.integers(60, 180, (80, 180, 1), dtype=np.uint8).repeat(3, -1)    # grey ground
        vivid = np.concatenate([np.tile(np.array([40, 140, 230], np.uint8), (40, 180, 1)), ground])
        quiet = np.concatenate([np.tile(np.array([168, 176, 186], np.uint8), (40, 180, 1)), ground])
        self.assertGreater(grade.blue_calm(vivid), 0.15)
        self.assertEqual(grade.blue_calm(quiet), 0.0)
        flat = {"hsl_saturation": (0.0,) * 8}
        grade.apply(flat, {"blue_calm": 0.18})
        self.assertAlmostEqual(flat["hsl_saturation"][5], -0.18)
        self.assertAlmostEqual(flat["hsl_saturation"][0], 0.0)


class DevelopTest(unittest.TestCase):
    def setUp(self):
        curves._cache.clear()
        grade._cache.clear()

    def test_each_preset_sets_its_own_controls(self):
        f = test_file("colour", dust=False)
        classic = engine.to_config(engine.Settings(develop="neutral"), path=f)
        auto = engine.to_config(engine.Settings(develop="look"), path=f)
        graded = engine.to_config(engine.Settings(develop="look_grade"), path=f)
        self.assertEqual(classic.lab.channel_curves, ())
        self.assertEqual(classic.exposure.shoulder, 0.0)
        self.assertEqual(len(auto.lab.channel_curves), 3 * curves.KNOTS)
        self.assertEqual(auto.exposure.shoulder, 0.0)
        self.assertGreaterEqual(graded.exposure.shoulder, grade.SHOULDER[0])
        self.assertEqual(graded.lab.film_chroma_lift, grade.CHROMA_LIFT)
        self.assertAlmostEqual(graded.lab.saturation, classic.lab.saturation * grade.SATURATION)
        look = engine.auto_grade(f, engine.Settings(develop="look_grade"))
        self.assertEqual(len(graded.lab.channel_curves), 3 * curves.KNOTS)
        self.assertAlmostEqual(graded.exposure.density, classic.exposure.density, msg="the grade changed Density")
        self.assertLessEqual(look["gamma"], 1.0, "the grade made the frame darker")
        self.assertGreaterEqual(look["warm"], 0.0, "the grade made the frame cooler")

    def test_bw_never_takes_a_preset(self):
        f = test_file("colour", dust=False)
        for d, _name in engine.DEVELOPS:
            cfg = engine.to_config(engine.Settings(develop=d, grayscale=True), path=f)
            with self.subTest(develop=d):
                self.assertEqual(cfg.lab.channel_curves, ())
                self.assertEqual(cfg.exposure.shoulder, 0.0)

    def test_the_grade_is_measured_once_and_sliders_do_not_change_it(self):
        f = test_file("colour", dust=False)
        a = engine.auto_grade(f, engine.Settings(develop="look_grade"))
        ip = engine._processor()
        real, calls = ip.render_display_array, []
        ip.render_display_array = lambda *x, **k: (calls.append(1), real(*x, **k))[1]
        try:
            b = engine.auto_grade(f, engine.Settings(develop="look_grade", exposure=0.4, crop=(0.2, 0.2, 0.8, 0.8)))
        finally:
            ip.render_display_array = real
        self.assertEqual(a, b)
        self.assertEqual(calls, [], "a slider or crop measured the frame again")

    def test_the_presets_render_differently(self):
        f = test_file("colour", dust=False)
        shots = {d: engine.preview(f, engine.Settings(develop=d), 600).astype(float) for d, _n in engine.DEVELOPS}
        self.assertGreater(np.abs(shots["look"] - shots["neutral"]).mean(), 1.0)
        self.assertGreater(np.abs(shots["look_grade"] - shots["neutral"]).mean(), 1.0)
        self.assertGreater(np.abs(shots["look_grade"] - shots["look"]).mean(), 1.0)


if __name__ == "__main__":
    unittest.main()
