"""CPU-only checks for Unlimited-SVG positional conversion.

Run: python -m unittest discover -s tests -p 'test_unlimited_svg_conversion.py' -v
"""
import json
import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from conversion.deepseek import (
    DeepseekOCRVisionModel,
    DeepseekV2Model,
    UnlimitedSVGVisionModel,
    resample_unlimited_svg_position,
    unlimited_svg_uses_deepseek_v3_pretokenizer,
)


class TestUnlimitedSVGPositions(unittest.TestCase):
    def test_svg_tokenizer_detects_deepseek_v3_pattern_and_rejects_changes(self):
        expressions = [
            r"\p{N}{1,3}", r"[一-龥぀-ゟ゠-ヿ]+",
            "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
        ]
        stages = [{"type": "Split", "pattern": {"Regex": pattern}, "behavior": "Isolated", "invert": False}
                  for pattern in expressions]
        stages.append({"type": "ByteLevel", "add_prefix_space": False, "use_regex": False})
        pre = {"type": "Sequence", "pretokenizers": stages}

        class Pretokenizer:
            def __getstate__(self):
                return json.dumps(pre).encode()

        tokenizer = SimpleNamespace(backend_tokenizer=SimpleNamespace(pre_tokenizer=Pretokenizer()))
        self.assertTrue(unlimited_svg_uses_deepseek_v3_pretokenizer(tokenizer))
        model = DeepseekV2Model.__new__(DeepseekV2Model)
        model.origin_hf_arch = "UnlimitedSVGForCausalLM"
        self.assertEqual(model.get_vocab_base_pre(tokenizer), "deepseek-v3")
        stages[0]["pattern"]["Regex"] = r"\p{N}"
        self.assertFalse(unlimited_svg_uses_deepseek_v3_pretokenizer(tokenizer))

    def test_svg_uses_global_2048_without_changing_ocr_defaults(self):
        model = UnlimitedSVGVisionModel.__new__(UnlimitedSVGVisionModel)
        model.global_config = {"vision_config": {"width": {
            "sam_vit_b": {"layers": 12, "width": 768, "heads": 12},
            "clip-l-14-224": {"image_size": 224, "patch_size": 14, "heads": 16},
        }}}
        self.assertEqual(model.get_vision_config()["image_size"], 2048)
        self.assertEqual((model.preproc_min_tiles, model.preproc_max_tiles), (0, 0))
        self.assertEqual((DeepseekOCRVisionModel.preproc_min_tiles, DeepseekOCRVisionModel.preproc_max_tiles), (2, 9))

    def test_sam_absolute_matches_reference_fp16(self):
        x = torch.arange(1 * 3 * 3 * 2, dtype=torch.float32).reshape(1, 3, 3, 2)
        expected = F.interpolate(x.half().float().permute(0, 3, 1, 2), size=(128, 128),
                                 mode="bicubic", antialias=True, align_corners=False).half().float().permute(0, 2, 3, 1)
        torch.testing.assert_close(resample_unlimited_svg_position(x, "model.sam_model.pos_embed.weight"), expected)

    def test_clip_preserves_cls_and_resamples_grid(self):
        x = torch.arange(17 * 2, dtype=torch.float32).reshape(17, 2)
        patches = F.interpolate(x[1:].half().float().reshape(4, 4, 2).permute(2, 0, 1).unsqueeze(0),
                                size=(32, 32), mode="bicubic", antialias=True, align_corners=False)
        expected = torch.cat((x[:1].half().float(), patches.half().float().squeeze(0).permute(1, 2, 0).reshape(-1, 2)))
        torch.testing.assert_close(resample_unlimited_svg_position(x, "model.vision_model.embeddings.position_embedding.weight"), expected)

    def test_global_relative_resamples_but_window_relative_does_not(self):
        x = torch.arange(127 * 2, dtype=torch.float32).reshape(127, 2)
        expected = F.interpolate(x.half().float().T.unsqueeze(0), size=255, mode="linear", align_corners=False)
        expected = expected.squeeze(0).T.half().float()
        torch.testing.assert_close(resample_unlimited_svg_position(x, "model.sam_model.blocks.2.attn.rel_pos_h.weight"), expected)
        local = x[:27]
        torch.testing.assert_close(resample_unlimited_svg_position(local, "model.sam_model.blocks.0.attn.rel_pos_h.weight"), local)
