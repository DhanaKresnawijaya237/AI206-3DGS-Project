"""Check that committed metrics agree with each other and with the report tables."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import report_tables as rt


class ReportTableTests(unittest.TestCase):
    def setUp(self):
        self.comparison = rt.load('reports/three_method_comparison.json')

    def test_scene_means_match_scenes(self):
        scenes = self.comparison['scenes']
        for method, means in self.comparison['scene_means'].items():
            for metric, value in means.items():
                self.assertAlmostEqual(value, sum(s['methods'][method][metric] for s in scenes) / len(scenes), places=9)

    def test_splatad_scene_values_match_views(self):
        for scene in self.comparison['scenes']:
            views = scene['splatad_per_view']
            split = rt.load(f"data/splits/waymo_val_{scene['scene']}.json")
            self.assertEqual([v['frame'] for v in views], split['test_frames'])
            for metric in rt.METRICS:
                self.assertAlmostEqual(scene['methods']['SplatAD'][metric],
                                       sum(v[metric] for v in views) / len(views), places=6)

    def test_committed_tables_are_current(self):
        for name, text in [('results.tex', rt.results_tex()), ('stats.tex', rt.stats_tex())]:
            self.assertEqual((rt.LATEX / name).read_text(encoding='utf-8'), text, name)

    def test_bootstrap_known_cases(self):
        # Two values give means 0, 0.5, 1 with probabilities 1/4, 1/2, 1/4.
        self.assertEqual(rt.bootstrap_interval([0., 1.]), (0., 1.))
        self.assertEqual(rt.bootstrap_interval([0., 1.], level=0.4), (0.5, 0.5))
        self.assertEqual(rt.bootstrap_interval([2.] * 4), (2., 2.))


if __name__ == '__main__':
    unittest.main()
