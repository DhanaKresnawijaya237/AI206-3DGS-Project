import unittest

import torch
from models.object_editing import translate_actor_centers


class TranslationTests(unittest.TestCase):
    def test_only_target_moves_without_mutating_original(self):
        centers = torch.arange(18, dtype=torch.float32).reshape(6, 3)
        original = centers.clone()
        ranges = {'background': (0, 10), 'obj_001': (10, 12), 'obj_006': (12, 16)}
        offset = torch.tensor([1., -0.5, 0.])
        edited = translate_actor_centers(centers, ranges, 'obj_001', offset)
        torch.testing.assert_close(edited[:2], centers[:2] + offset)
        torch.testing.assert_close(edited[2:], centers[2:])
        torch.testing.assert_close(centers, original)

    def test_zero_offset_and_absent_actor(self):
        centers = torch.zeros(4, 3)
        ranges = {'obj_006': (0, 4)}
        torch.testing.assert_close(translate_actor_centers(centers, ranges, 'obj_006', torch.zeros(3)), centers)
        self.assertIs(translate_actor_centers(centers, ranges, 'obj_001', torch.ones(3)), centers)

    def test_invalid_range_fails(self):
        with self.assertRaises(AssertionError):
            translate_actor_centers(torch.zeros(2, 3), {'obj_001': (0, 3)}, 'obj_001', torch.zeros(3))


if __name__ == '__main__':
    unittest.main()
