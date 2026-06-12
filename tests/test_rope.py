import unittest

# pyrefly: ignore [missing-import]
import torch
from configs.rope_scaling import RoPEScaler


class TestRoPEScaler(unittest.TestCase):
    def test_linear_scaling(self):
        pos_ids = torch.arange(10, dtype=torch.float32)
        scaled_ids = RoPEScaler.linear_scale(pos_ids, scale_factor=2.0)

        # Verify linear scaling is correct
        self.assertAlmostEqual(scaled_ids[2].item(), 1.0)
        self.assertAlmostEqual(scaled_ids[8].item(), 4.0)

    def test_scaling_configuration(self):
        # 1. Sequence within limit -> no scaling
        config = RoPEScaler.configure_attention(
            seq_len=2048, max_position_embeddings=4096
        )
        self.assertEqual(config["scaling_type"], "none")
        self.assertEqual(config["attention_mechanism"], "standard_flash")

        # 2. Moderate scaling -> Linear scaling recommended
        config_linear = RoPEScaler.configure_attention(
            seq_len=8192, max_position_embeddings=4096
        )
        self.assertEqual(config_linear["scaling_type"], "linear")
        self.assertEqual(config_linear["scale_factor"], 2.0)

        # 3. High scaling -> Dynamic NTK & Block Sparse recommended
        config_ntk = RoPEScaler.configure_attention(
            seq_len=32768, max_position_embeddings=4096
        )
        self.assertEqual(config_ntk["scaling_type"], "dynamic_ntk")
        self.assertGreater(config_ntk["scale_factor"], 4.0)


if __name__ == "__main__":
    unittest.main()
