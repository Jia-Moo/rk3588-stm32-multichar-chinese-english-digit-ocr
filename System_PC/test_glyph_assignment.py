from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "handwriting_lab"))
from vendor.glyph_assignment import Assignment, AssignmentSettings, arc_positions, choose_recognition, separate_glyphs

SHAPE = (256, 640)
BOXES = [[25, 40, 120, 135], [140, 40, 235, 135], [255, 40, 350, 135]]
CROSS_THREE = [(34, 50), (110, 50), (35, 112), (110, 111), (145, 85), (225, 50),
               (151, 112), (224, 111), (258, 85), (339, 50), (264, 112), (338, 111)]


def strokes(*paths):
    return [[{"x": x / 639, "y": y / 255} for x, y in path] for path in paths]


class GlyphAssignmentTests(unittest.TestCase):
    def test_three_glyphs_in_one_stroke_uses_unique_contiguous_spans(self):
        result = separate_glyphs(strokes(CROSS_THREE), BOXES, SHAPE)[0]
        self.assertEqual([(cut.owner, cut.neighbor) for cut in result.cuts], [(0, 1), (1, 2)])
        self.assertEqual([len(glyph) for glyph in result.glyphs], [1, 1, 1])
        for a, b in zip(result.spans, result.spans[1:]):
            self.assertEqual(a.end, b.start)
        self.assertEqual(result.spans[0].start, 0.)

    def test_learned_endpoints_are_preserved_across_three_glyphs(self):
        arc = arc_positions(np.asarray(CROSS_THREE))
        proposals = [(0, 1, arc[3] + .35, arc[4] - .67, .99),
                     (1, 2, arc[7] + .45, arc[8] - .23, .99)]
        result = separate_glyphs(strokes(CROSS_THREE), BOXES, SHAPE, learned={0: proposals})[0]
        self.assertEqual([(c.owner, c.neighbor, c.start, c.end) for c in result.cuts],
                         [p[:4] for p in proposals])
        for a, b in zip(result.spans, result.spans[1:]):
            self.assertEqual(a.end, b.start)
        self.assertEqual([len(glyph) for glyph in result.glyphs], [1, 1, 1])

    def test_learned_mode_cannot_cut_without_a_proposal(self):
        result = separate_glyphs(strokes(CROSS_THREE), BOXES, SHAPE, learned={})[0]
        self.assertFalse(result.cuts)
        self.assertEqual(len(result.spans), 1)

    def test_variable_density_changes_neither_owners_nor_cut_positions(self):
        dense = [CROSS_THREE[0]]
        for i, (start, end) in enumerate(zip(CROSS_THREE, CROSS_THREE[1:])):
            start, end = np.asarray(start), np.asarray(end)
            dense.extend(start + fraction * (end - start) for fraction in np.linspace(0, 1, i * 2 + 2)[1:])
        plain, altered = [separate_glyphs(strokes(points), BOXES, SHAPE)[0] for points in (CROSS_THREE, dense)]
        self.assertEqual([(p.owner, p.neighbor) for p in plain.spans], [(p.owner, p.neighbor) for p in altered.spans])
        np.testing.assert_allclose([p.end for p in plain.spans], [p.end for p in altered.spans], atol=1e-6)

    def test_late_dot_can_return_to_an_earlier_glyph(self):
        original = strokes([(50, 68), (78, 76)], [(158, 60), (185, 78)], [(55, 100)])
        result = separate_glyphs(original, BOXES[:2], SHAPE)[0]
        self.assertEqual([p.owner for p in result.spans], [0, 1, 0])
        self.assertEqual(len(result.glyphs[0][-1]), 1)
        self.assertFalse(result.cuts)

    def test_a_returning_stroke_can_keep_its_whole_geometry(self):
        boxes = [[25, 40, 135, 135], [104, 40, 205, 135]]
        original = strokes([(40, 55), (120, 58), (58, 100)], [(151, 60), (190, 95)])
        result = separate_glyphs(original, boxes, SHAPE)[0]
        self.assertEqual([p.owner for p in result.spans], [0, 1])
        self.assertFalse(result.cuts)

    def test_one_or_no_boxes(self):
        original = strokes([(50, 68)], [(158, 60), (185, 78)])
        self.assertEqual(separate_glyphs(original, [], SHAPE)[0].glyphs, [])
        result = separate_glyphs(original, BOXES[:1], SHAPE)[0]
        self.assertEqual(len(result.glyphs[0]), 2)
        self.assertFalse(result.cuts)
        self.assertEqual(separate_glyphs([], BOXES, SHAPE)[0].empty_boxes, [0, 1, 2])

    def test_tiny_recognition_gain_cannot_override_geometry(self):
        options = [Assignment(.0, (), []), Assignment(.01, (), [])]
        self.assertEqual(choose_recognition(options, [-1., -.7], AssignmentSettings()), 0)
        self.assertEqual(choose_recognition(options, [-2., -.4], AssignmentSettings()), 1)

    def test_endpoint_adjustment_preserves_ownership_and_contiguity(self):
        from types import SimpleNamespace
        from refine_glyph_cuts import endpoint_adjustment

        original = strokes(CROSS_THREE)
        initial = separate_glyphs(original, BOXES, SHAPE)[0]
        adjusted = endpoint_adjustment(SimpleNamespace(strokes=original), BOXES, initial, 3.)
        self.assertEqual([(span.owner, span.neighbor) for span in initial.spans],
                         [(span.owner, span.neighbor) for span in adjusted.spans])
        for a, b in zip(adjusted.spans, adjusted.spans[1:]):
            self.assertEqual(a.end, b.start)
        for old, new in zip(initial.cuts, adjusted.cuts, strict=True):
            self.assertLess(new.end - new.start, old.end - old.start)


if __name__ == "__main__":
    unittest.main()
