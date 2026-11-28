import math
import unittest

from training_contract import comparison_contract, cosine_with_warmup


class TrainingContractTests(unittest.TestCase):
    def test_schedule_warms_then_decays_over_full_budget(self):
        peak = 3e-4
        self.assertAlmostEqual(
            cosine_with_warmup(0, 3000, peak, 100), peak / 100)
        self.assertAlmostEqual(
            cosine_with_warmup(99, 3000, peak, 100), peak)
        self.assertGreater(
            cosine_with_warmup(300, 3000, peak, 100), peak * 0.5)
        self.assertAlmostEqual(
            cosine_with_warmup(3000, 3000, peak, 100), peak * 0.1,
            places=12)

    def test_contract_records_all_comparison_relevant_choices(self):
        record = comparison_contract(3000, 3e-4, 100, (0.9, 0.95),
                                     False, 0.0, False)
        self.assertEqual(record["schedule"], "linear_warmup_then_cosine_to_10pct")
        self.assertEqual(record["adamw_betas"], [0.9, 0.95])
        self.assertFalse(record["auxiliary_loss_enabled"])
        self.assertTrue(math.isfinite(record["peak_lr"]))


if __name__ == "__main__":
    unittest.main()
