import unittest
import numpy as np
from models.inference import candidate_rankings, fashiongen_adaptive_ranking, fashioniq_fixed_ranking, four_path_scores
from models.gate import CrossPathGate


class InferenceTest(unittest.TestCase):
    def test_endpoints_and_exact_fallback(self):
        rng = np.random.default_rng(4)
        ids = [str(i).zfill(3) for i in range(20)]
        q0,q1 = rng.normal(size=(2,4)).astype('float32')
        g0,g1 = rng.normal(size=(2,20,4)).astype('float32')
        scores = four_path_scores(q0,q1,g0,g1)
        path = candidate_rankings(ids,scores)
        self.assertEqual(path.orders.shape,(17,20))
        np.testing.assert_array_equal(path.orders[0],fashioniq_fixed_ranking(ids,scores))
        np.testing.assert_array_equal(path.orders[8],np.lexsort((ids,-scores['S00'])))
        np.testing.assert_array_equal(path.orders[16],np.lexsort((ids,-scores['S11'])))
        result = fashiongen_adaptive_ranking(ids,scores,q0,g0,CrossPathGate(4),threshold=100.)
        self.assertEqual(result['action'],0)
        np.testing.assert_array_equal(result['order'],path.orders[0])

    def test_nonfinite_inputs_rejected(self):
        with self.assertRaises(ValueError):
            four_path_scores([float('nan')],[1.],[[1.]],[[1.]])
