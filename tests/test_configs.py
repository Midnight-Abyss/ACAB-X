import unittest
from configs.model_configs import ModelScaleConfig


class TestModelConfigs(unittest.TestCase):
    def test_config_retrieval(self):
        config_7b = ModelScaleConfig.get_config("7B")
        self.assertEqual(config_7b["num_layers"], 32)
        self.assertEqual(config_7b["hidden_dim"], 4096)

    def test_memory_estimation(self):
        # Estimate for 70B model
        mem_70b = ModelScaleConfig.estimate_memory_requirements(
            "70B", bits_per_weight=1.6
        )

        # 70B parameters at 1.6 bits/weight should be ~14 GB
        self.assertAlmostEqual(
            mem_70b["weight_memory_gb"], (69.8e9 * 1.6) / 8.0 / 1e9, places=2
        )

        # Cellular activation memory should be significantly lower than standard activation memory
        self.assertLess(
            mem_70b["cellular_activation_memory_gb"],
            mem_70b["standard_activation_memory_gb"],
        )

        # Compressed optimizer memory should be 1/8 of standard optimizer memory
        self.assertAlmostEqual(
            mem_70b["compressed_optimizer_memory_gb"] * 8,
            mem_70b["standard_optimizer_memory_gb"],
            places=2,
        )


if __name__ == "__main__":
    unittest.main()
