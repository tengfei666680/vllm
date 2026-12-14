# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact INT4 expansion for CUDA INT8 MoE kernels (no requantization)."""

import torch
from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32

from .compressed_tensors_moe_w8a8_int8 import CompressedTensorsW8A8Int8MoEMethod


class CompressedTensorsW4A8Int8CudaMoEMethod(CompressedTensorsW8A8Int8MoEMethod):
    def __init__(self, weight_quant, input_quant, moe, layer_name=None):
        if weight_quant.num_bits != 4 or not weight_quant.symmetric:
            raise ValueError("CUDA INT4 expansion requires symmetric 4-bit weights")
        super().__init__(weight_quant, input_quant, moe, layer_name)

    def create_weights(
        self,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        params_dtype,
        **extra_weight_attrs,
    ):
        super().create_weights(
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            **extra_weight_attrs,
        )
        for stem in ("w13", "w2"):
            param = getattr(layer, stem + "_weight")
            original_loader = param.weight_loader

            def loader(
                param, value, weight_name, *args, _loader=original_loader, **kwargs
            ):
                if value.dtype == torch.int32:
                    shape = torch.Size((*value.shape[:-1], value.shape[-1] * 8))
                    value = unpack_from_int32(value, 4, shape)
                return _loader(
                    param,
                    value,
                    weight_name.replace("_weight_packed", "_weight"),
                    *args,
                    **kwargs,
                )

            param.weight_loader = loader
            layer.register_parameter(stem + "_weight_packed", param)
            shape_param = torch.nn.Parameter(
                torch.zeros(num_experts, 2, dtype=torch.int64), requires_grad=False
            )
            for key, value in extra_weight_attrs.items():
                setattr(shape_param, key, value)
            layer.register_parameter(stem + "_weight_shape", shape_param)

    def process_weights_after_loading(self, layer):
        for stem in ("w13", "w2"):
            del layer._parameters[stem + "_weight_packed"]
            del layer._parameters[stem + "_weight_shape"]
        super().process_weights_after_loading(layer)
