import unittest
from unittest.mock import patch
import numpy as np
from flow_grpo.ocr import OcrScorer
from flow_grpo.ocr_remote import validate_prompts


class OCRSemantics(unittest.TestCase):
    def score(self, recognized, target):
        s = OcrScorer.__new__(OcrScorer)
        s.strict = True
        s.ocr = type('FakeOCR', (), {'ocr': lambda self, img, cls: [[[[0], (recognized, 1.)]]]})()
        return s([np.zeros((10, 10, 3), np.uint8)], [f'A sign "{target}"'])[0]

    def test_original_reward_semantics(self):
        self.assertEqual(self.score('Hello World', 'HELLOWORLD'), 1.)
        self.assertEqual(self.score('xxhelloxx', 'hello'), 1.)
        self.assertAlmostEqual(self.score('hellx', 'hello'), .8)
        self.assertEqual(self.score('unrelated longer text', 'hi'), 0.)

    def test_invalid_target_fails_before_submission(self):
        for text in ['no quotes', 'one "quote', 'empty ""', 'spaces "  "']:
            with self.assertRaises(ValueError):
                validate_prompts([text])

    def test_inference_failure_is_not_silent_zero(self):
        s = OcrScorer.__new__(OcrScorer)
        s.strict = True
        s.ocr = type('FailingOCR', (), {'ocr': lambda *args, **kwargs: 1/0})()
        with self.assertRaises(RuntimeError):
            s([np.zeros((10, 10, 3), np.uint8)], ['a sign "HELLO"'])


if __name__ == '__main__':
    unittest.main()
