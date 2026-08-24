# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AutoGPTQ MoE W4A16 using the fused RDNA3 (gfx1100) HIP kernel.

Routes GPTQ (incl. AutoRound ``packing_format: auto_round:auto_gptq``)
MoE experts to ``moe_gptq_gemm_rdna3`` — the same fused HIP kernel the
compressed-tensors RDNA3 MoE path uses. Supported configurations: int4
symmetric (``uint4b8``), group_size > 0, no activation order
(``desc_act=false``). Everything else falls through to the default
Moe WNA16 / Triton path.

vLLM's GPTQ MoE weights already use the per-expert ``[E, K/8, N]`` packed
layout the kernel expects; the only conversion needed is the exllama
nibble shuffle and synthesizing the GPTQv1 zero points (bias - 1) for the
symmetric case, mirroring ``RDNA3W4A16LinearKernel`` and the CT RDNA3 MoE
path.
"""

import os

import torch

from vllm import _custom_ops as ops
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import FusedMoEConfig, RoutedExperts
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.quantization.auto_gptq import (
    AutoGPTQConfig,
    AutoGPTQMoEMethod,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    pack_quantized_values_into_int32,
)
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types

logger = init_logger(__name__)


def _synthesize_qzeros(
    groups: int, out_features: int, device: torch.device
) -> torch.Tensor:
    """Packed zero points for symmetric int4 (GPTQv1 +1 quirk).

    The kernel adds 1 to the stored zero, so encode (bias - 1) = 7 for
    uint4b8 (bias = 8) — identical to the CT RDNA3 MoE path.
    """
    zeros = torch.full(
        (groups, out_features),
        scalar_types.uint4b8.bias - 1,
        dtype=torch.int32,
        device=device,
    )
    return pack_quantized_values_into_int32(zeros, scalar_types.uint4b8, packed_dim=1)


def maybe_rdna3_gptq_moe_method(
    quant_config: AutoGPTQConfig,
    layer: RoutedExperts,
) -> "GPTQWNA16RDNA3MoEMethod | None":
    """Return the RDNA3 HIP MoE method when the config is supported.

    Supported: gfx1100, int4 symmetric (uint4b8), group_size > 0 with
    shapes aligned to the kernel (K % 8 == 0, K % group_size == 0,
    N % 8 == 0), no activation order. Otherwise None (caller falls back).
    Disable with env ``VLLM_RDNA3_GPTQ_MOE=0``.
    """
    if os.environ.get("VLLM_RDNA3_GPTQ_MOE", "1") == "0":
        return None
    if not current_platform.is_rocm():
        return None
    from vllm.platforms.rocm import on_gfx1100

    if not on_gfx1100():
        return None
    if not (
        hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "moe_gptq_gemm_rdna3")
    ):
        return None
    if quant_config.quant_type.size_bits != 4 or not quant_config.is_sym:
        return None
    if quant_config.desc_act:
        return None
    group_size = quant_config.group_size
    if group_size <= 0:
        return None
    # Kernel shape contract: K % 8 == 0 (packing), K % group_size == 0
    # (group bookkeeping), N % 8 == 0 (qzeros packing).
    moe = layer.moe_config
    for k, n in (
        (moe.hidden_dim, moe.w13_num_shards * moe.intermediate_size_per_partition),
        (moe.intermediate_size_per_partition, moe.hidden_dim),
    ):
        if k % 8 != 0 or k % group_size != 0 or n % 8 != 0:
            return None

    logger.info_once(
        "Using GPTQWNA16RDNA3MoEMethod (RDNA3 HIP MoE kernel) for %s.",
        getattr(layer, "layer_name", "MoE layer"),
    )
    return GPTQWNA16RDNA3MoEMethod(quant_config, moe)


class GPTQWNA16RDNA3MoEMethod(AutoGPTQMoEMethod):
    """GPTQ (AutoRound) MoE via the fused RDNA3 HIP kernel."""

    def __init__(self, quant_config: AutoGPTQConfig, moe: FusedMoEConfig) -> None:
        # Skip AutoGPTQMoEMethod.__init__: it selects the marlin/Triton experts
        # backend and allocates a marlin workspace this path never uses.
        super(AutoGPTQMoEMethod, self).__init__(moe)
        self.quant_config = quant_config
        self.input_dtype = None
        self.use_marlin = False
        self.experts_cls = None
        self.wna16_moe_backend = None

    @property
    def is_monolithic(self) -> bool:
        # This method dispatches through _rdna3_fused_moe (per-layer apply),
        # not the monolithic modular-kernel path.
        return False

    def create_weights(
        self,
        layer: RoutedExperts,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        # RoutedExperts only passes ``intermediate_size_full`` for quant
        # methods it recognizes (marlin/WNA16). This path rejects act-order
        # (desc_act=false), so the full pre-sharding size is never needed:
        # is_k_full is True and w2 scales use the per-partition size.
        extra_weight_attrs.setdefault(
            "intermediate_size_full", intermediate_size_per_partition
        )
        super().create_weights(
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            **extra_weight_attrs,
        )

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        device = layer.w13_qweight.device
        num_experts = layer.w13_qweight.shape[0]
        act_dtype = layer.w13_scales.dtype
        empty_g_idx = torch.empty(0, dtype=torch.int32, device=device)

        # Exllama nibble shuffle per expert (in place), same as the dense
        # RDNA3W4A16LinearKernel and the CT RDNA3 MoE path.
        for name in ("w13_qweight", "w2_qweight"):
            w = getattr(layer, name)
            for e in range(num_experts):
                w_e = w.data[e].contiguous()
                ops.gptq_shuffle(w_e, empty_g_idx, 4)
                w.data[e] = w_e

        # Scales -> activation dtype, contiguous ([E, groups, N] already).
        layer.w13_weight_scale = torch.nn.Parameter(
            layer.w13_scales.to(dtype=act_dtype).contiguous(), requires_grad=False
        )
        layer.w2_weight_scale = torch.nn.Parameter(
            layer.w2_scales.to(dtype=act_dtype).contiguous(), requires_grad=False
        )

        # Symmetric zero points: synthesized GPTQv1 (bias - 1) = 7, identical
        # across experts (same as the CT RDNA3 MoE path).
        group_size = self.quant_config.group_size
        k13 = layer.w13_qweight.shape[1] * 8
        n13 = layer.w13_qweight.shape[2]
        k2 = layer.w2_qweight.shape[1] * 8
        n2 = layer.w2_qweight.shape[2]
        w13_qz = _synthesize_qzeros(k13 // group_size, n13, device)
        w2_qz = _synthesize_qzeros(k2 // group_size, n2, device)
        layer.w13_qzeros = torch.nn.Parameter(
            w13_qz.unsqueeze(0).expand(num_experts, -1, -1).contiguous(),
            requires_grad=False,
        )
        layer.w2_qzeros = torch.nn.Parameter(
            w2_qz.unsqueeze(0).expand(num_experts, -1, -1).contiguous(),
            requires_grad=False,
        )

        # Aliases consumed by _rdna3_fused_moe.
        layer.w13_weight_packed = layer.w13_qweight
        layer.w2_weight_packed = layer.w2_qweight

        # Reusable decode buffers (same sizing as the CT RDNA3 MoE path).
        N_gate_up = n13
        hidden_size = n2
        intermediate = N_gate_up // 2
        buf_size = 16 * 8
        layer.rdna3_w1_buf = torch.zeros(
            buf_size, N_gate_up, dtype=act_dtype, device=device
        )
        layer.rdna3_act_buf = torch.empty(
            buf_size, intermediate, dtype=act_dtype, device=device
        )
        layer.rdna3_out_buf = torch.zeros(
            16, hidden_size, dtype=act_dtype, device=device
        )
        layer.rdna3_empty_tw = torch.empty(0, device=device)

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts=None,
        shared_experts_input=None,
    ) -> torch.Tensor:
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_wna16_rdna3 import (  # noqa: E501
            _rdna3_fused_moe,
        )

        activation = (
            layer.activation
            if isinstance(layer.activation, MoEActivation)
            else MoEActivation.from_str(layer.activation)
        )
        return _rdna3_fused_moe(
            x,
            topk_weights,
            topk_ids,
            layer=layer,
            activation=activation,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            global_num_experts=layer.global_num_experts,
            expert_map=layer.expert_map,
        )
