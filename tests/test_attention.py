import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from vecshape.models import attention as attention_module


class AttentionBackendTests(unittest.TestCase):
    def test_sdpa_preserves_flash_attention_layout(self):
        query = torch.randn(2, 7, 4, 8)
        key = torch.randn(2, 9, 4, 8)
        value = torch.randn(2, 9, 4, 8)

        with patch.object(attention_module, "_BACKEND", "sdpa"):
            actual = attention_module.attention(query, key, value)

        expected = F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
        ).transpose(1, 2)

        self.assertEqual(actual.shape, query.shape)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6, rtol=1e-5))

    def test_sdpa_is_explicitly_selectable(self):
        with patch.object(attention_module, "_BACKEND", "sdpa"):
            self.assertEqual(attention_module.get_attention_backend(), "sdpa")


if __name__ == "__main__":
    unittest.main()
