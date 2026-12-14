# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for humming's is_layer_skipped handling of compressed-tensors
regex ("re:") ignore entries.

Regression test: compressed-tensors checkpoints (e.g. Kimi-K2.6) list ignored
layers as regex patterns prefixed with "re:" (e.g. "re:vision_tower.*").
humming previously substring-matched these literals, so ignored layers were
never skipped and got (incorrectly) quantized -- which then diverged between
the real weight-load path (falls back to unquantized) and the dummy-load path
(stays quantized), breaking any consumer that byte-compares the two.
"""

import pytest

from vllm.model_executor.layers.quantization.humming import HummingConfig

# The real ignore list from Kimi-K2.6's compressed-tensors quantization_config.
K26_IGNORE = [
    "re:.*self_attn.*",
    "re:.*shared_experts.*",
    r"re:.*mlp\.(gate|up|gate_up|down)_proj.*",
    "re:.*lm_head.*",
    "re:vision_tower.*",
    "re:mm_projector.*",
]


@pytest.mark.parametrize(
    "prefix,expected",
    [
        # ignored layers (must be skipped -> stay unquantized)
        ("vision_tower.encoder.blocks.0.mlp.fc0", True),
        ("vision_tower.encoder.blocks.16.wo", True),
        ("mm_projector.linear_1", True),
        ("language_model.model.layers.0.self_attn.o_proj", True),
        ("language_model.model.layers.0.mlp.gate_up_proj", True),
        ("language_model.model.layers.0.mlp.down_proj", True),
        ("language_model.model.layers.3.mlp.shared_experts.gate_proj", True),
        ("model.lm_head", True),
        # routed experts are NOT ignored -> must be quantized
        ("language_model.model.layers.3.mlp.experts.383.up_proj", False),
        ("language_model.model.layers.3.mlp.experts.0.down_proj", False),
    ],
)
def test_is_layer_skipped_regex_ignore(prefix, expected):
    cfg = HummingConfig(full_config={"ignore": K26_IGNORE})
    assert cfg.is_layer_skipped({"ignore": K26_IGNORE}, prefix) is expected


def test_plain_substring_entries_still_work():
    # bitsandbytes-style modules_to_not_convert use plain substrings.
    cfg = HummingConfig()
    cfg_dict = {"modules_to_not_convert": ["lm_head", "vision"]}
    assert cfg.is_layer_skipped(cfg_dict, "model.vision.encoder.fc") is True
    assert cfg.is_layer_skipped(cfg_dict, "model.layers.0.mlp.up_proj") is False


@pytest.mark.parametrize("bits", [4, 8])
def test_ct_regex_preserves_serialized_weight_width(bits, dist_init):
    import torch

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.linear import ReplicatedLinear

    config = HummingConfig(
        {
            "quant_method": "compressed-tensors",
            "format": "pack-quantized" if bits == 4 else "int-quantized",
            "ignore": ["lm_head"],
            "config_groups": {
                "selected": {
                    "targets": [r"re:model\.layers\.\d+\.mlp\.(gate_proj|up_proj)$"],
                    "weights": {
                        "num_bits": bits,
                        "type": "int",
                        "strategy": "channel",
                        "symmetric": True,
                        "dynamic": False,
                    },
                    "input_activations": {
                        "num_bits": 8,
                        "type": "int",
                        "strategy": "token",
                        "symmetric": True,
                        "dynamic": True,
                        "group_size": None,
                    },
                }
            },
        }
    )
    config.packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
    with set_current_vllm_config(VllmConfig()):
        layer = ReplicatedLinear(
            128,
            128,
            bias=False,
            params_dtype=torch.bfloat16,
            disable_tp=True,
        )
        method = config.get_quant_method(layer, "model.layers.0.mlp.gate_up_proj")
    assert method.weight_schema.num_bits == bits
    tensors = method.weight_schema.get_tensors_attrs(128, 128, torch.bfloat16)
    weight = tensors[method.weight_schema.weight_key]
    assert (
        torch.empty(weight["shape"], dtype=weight["dtype"]).nbytes
        == 128 * 128 * bits // 8
    )
    assert (
        method.input_schema.to_humming_schema(torch.bfloat16).input_scale_group_size
        == 0
    )
