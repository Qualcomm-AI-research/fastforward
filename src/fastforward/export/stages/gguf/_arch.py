# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear

"""Built-in :class:`ArchAdapter` instances for the model families FastForward ships out of the box.

Only these constants — and the private helpers backing them — should know
about HuggingFace parameter paths, llama.cpp's RoPE row-interleave, or the
various llama.cpp tokenizer-pre discriminators. Users targeting an unsupported
architecture should construct their own :class:`ArchAdapter` from
:mod:`fastforward.export.stages.gguf.adapter` rather than editing this file.

- **Llama (llama3-family)** stores attention Q/K projections in an interleaved
  RoPE layout that llama.cpp undoes with a row permutation. It has no per-head
  query/key norm and uses the ``llama-bpe`` pre-tokenizer. Llama 3.1+ RoPE
  scaling is exported as per-frequency factors in ``rope_freqs.weight``.
- **Qwen3** does *not* permute Q/K, carries per-head ``q_norm``/``k_norm``
  RMSNorm tensors, and (typically) tied input/output embeddings.
- **Qwen2 / Qwen2.5** does not permute Q/K either, but carries additive biases
  on the Q/K/V projections.
- **Gemma4** (dense text decoder) mixes sliding-window and full-attention
  layers with different head dims, shares KV across its last layers, feeds
  per-layer input embeddings, and needs a synthesized ``rope_freqs`` tensor.
  It uses a byte-fallback BPE vocabulary with no pre-tokenizer.
- **Qwen2.5-VL / Qwen3-VL** text decoders are Qwen2 / Qwen3 decoders nested
  in a vision-language checkpoint. They add multimodal RoPE sections and, for
  Qwen3-VL, the deepstack layer count, and take the top-level config.
- **LFM2** mixes gated short-convolution layers with grouped-query attention
  layers. Conv layers are marked by zero KV heads, the depthwise conv kernels
  stay F32, and the FFN width is derived from the config's auto-adjust rule.
- **Qwen3.5** (text decoder, also of the Qwen3.5 VLMs) interleaves Gated
  DeltaNet linear-attention layers with gated full-attention layers. Its
  RMSNorms scale by ``1 + w`` (folded into the weights), ``A_log`` is exported
  as ``-exp(A_log)``, the depthwise conv kernels stay F32, and it rotates only
  part of each head with multimodal RoPE sections. When value heads outnumber
  key heads, they are reordered from grouped to tiled order.
"""

from __future__ import annotations

import math
import re

from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import torch

from gguf import GGUFWriter, RopeScalingType

from fastforward.exceptions import ExportError
from fastforward.export.stages.gguf._config import GgufSourceConfig, text_config_view
from fastforward.export.stages.gguf._naming import (
    gemma4_name_map,
    lfm2_name_map,
    llama_name_map,
    qwen2_name_map,
    qwen2vl_name_map,
    qwen3_name_map,
    qwen3vl_name_map,
    qwen35_name_map,
)
from fastforward.export.stages.gguf._vocab import make_llama_hf_vocab_writer
from fastforward.export.stages.gguf.adapter import ArchAdapter
from fastforward.export.stages.gguf.rules import (
    DROP_TIED_LM_HEAD,
    Drop,
    Rename,
    Synthesize,
    Transform,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fastforward.export.stages.gguf._extract import ExtractedTensor

_Q_PROJ_RE = re.compile(r"model\.layers\.\d+\.self_attn\.q_proj\.weight$")
_K_PROJ_RE = re.compile(r"model\.layers\.\d+\.self_attn\.k_proj\.weight$")
_QK_PROJ_PATTERN = r"model\.layers\.\d+\.self_attn\.[qk]_proj\.weight"

# The Qwen-VL vision towers (``model.visual.`` in transformers 5, ``visual.``
# before), exported separately as an mmproj file.
_DROP_QWENVL_VISION = Drop(r"(?:model\.)?visual\..*")


def _rope_permute_row_index(n_rows: int, n_head: int) -> torch.Tensor:
    """Return the row permutation llama.cpp applies to undo interleaved RoPE.

    The transform is a pure reordering of weight rows, so it can be expressed as
    an index tensor and applied identically to integer codes and their per-row
    scales — preserving FastForward's learned scale/code pairing.
    """
    if n_rows % (n_head * 2) != 0:
        msg = (
            f"Cannot apply RoPE permute: row count {n_rows} is not divisible by "
            + f"2 * n_head ({2 * n_head})"
        )
        raise ExportError(msg)
    index = torch.arange(n_rows).reshape(n_head, 2, n_rows // n_head // 2)
    return index.swapaxes(1, 2).reshape(n_rows).contiguous()


def _apply_row_permute(
    tensor: ExtractedTensor, row_index: torch.Tensor, block_size: int
) -> ExtractedTensor:
    """Reorder a quantized tensor's rows, keeping code/scale/offset pairing and shapes intact."""
    assert tensor.int_codes is not None and tensor.scales is not None
    assert tensor.cols is not None
    if tensor.cols % block_size != 0:
        msg = (
            f"Cannot apply row permute to '{tensor.hf_name}': column count "
            + f"{tensor.cols} is not divisible by block_size {block_size}"
        )
        raise ExportError(msg)
    blocks_per_row = tensor.cols // block_size

    codes = tensor.int_codes.reshape(tensor.rows, blocks_per_row, block_size)
    scales = tensor.scales.reshape(tensor.rows, blocks_per_row)
    permuted_codes = codes[row_index].reshape(tensor.int_codes.shape)
    permuted_scales = scales[row_index].reshape(tensor.scales.shape)
    permuted_offsets = None
    if tensor.offsets is not None:
        offsets = tensor.offsets.reshape(tensor.rows, blocks_per_row)
        permuted_offsets = offsets[row_index].reshape(tensor.offsets.shape)
    return replace(
        tensor, int_codes=permuted_codes, scales=permuted_scales, offsets=permuted_offsets
    )


def _permute_rows(tensor: ExtractedTensor, row_index: torch.Tensor) -> ExtractedTensor:
    """Reorder the rows (first dim) of a float or quantized tensor by ``row_index``."""
    if tensor.kind != "quantized":
        assert tensor.float_data is not None
        return replace(tensor, float_data=tensor.float_data[row_index])
    assert tensor.quant_format is not None
    return _apply_row_permute(tensor, row_index, tensor.quant_format.block_size)


def _permute_column_blocks(tensor: ExtractedTensor, col_index: torch.Tensor) -> ExtractedTensor:
    """Reorder the columns of a 2-D float or quantized tensor by ``col_index``.

    For a quantized tensor, ``col_index`` must move whole quantization blocks
    to whole blocks (the caller checks this): the codes are reordered along the
    columns and the per-block scales and offsets along the block axis, so every
    code keeps its scale.
    """
    if tensor.kind != "quantized":
        assert tensor.float_data is not None
        return replace(tensor, float_data=tensor.float_data[:, col_index])
    assert tensor.int_codes is not None and tensor.scales is not None
    assert tensor.quant_format is not None
    block_index = col_index[:: tensor.quant_format.block_size] // tensor.quant_format.block_size

    def permute(data: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        return data.reshape(tensor.rows, -1)[:, index].reshape(data.shape)

    offsets = permute(tensor.offsets, block_index) if tensor.offsets is not None else None
    return replace(
        tensor,
        int_codes=permute(tensor.int_codes, col_index),
        scales=permute(tensor.scales, block_index),
        offsets=offsets,
    )


def llama_rope_permute(tensor: ExtractedTensor, config: GgufSourceConfig) -> ExtractedTensor:
    """RoPE de-interleave transform for llama.cpp's Llama loader.

    Permutes rows of Q projections by ``num_attention_heads`` and K projections
    by ``num_key_value_heads``, both quantized and float. Non-matching tensors
    are returned unchanged.

    This is a :data:`~fastforward.export.stages.gguf.rules.TensorTransformT`
    for use with a :class:`~fastforward.export.stages.gguf.rules.Transform`
    rule.
    """
    if _Q_PROJ_RE.match(tensor.hf_name):
        row_index = _rope_permute_row_index(tensor.rows, config.num_attention_heads)
    elif _K_PROJ_RE.match(tensor.hf_name):
        n_head_kv = getattr(config, "num_key_value_heads", config.num_attention_heads)
        row_index = _rope_permute_row_index(tensor.rows, n_head_kv)
    else:
        return tensor
    return _permute_rows(tensor, row_index)


def _rope_theta(config: GgufSourceConfig) -> float:
    """Return the RoPE base frequency.

    transformers>=5 moves ``rope_theta`` into ``config.rope_parameters``; older
    configs (and plain namespaces) carry it as an attribute.

    Raises:
        ExportError: If the config carries neither.
    """
    rope_parameters = getattr(config, "rope_parameters", None) or {}
    rope_theta = rope_parameters.get("rope_theta", getattr(config, "rope_theta", None))
    if rope_theta is None:
        msg = "model_config has neither rope_parameters['rope_theta'] nor rope_theta"
        raise ExportError(msg)
    return float(rope_theta)


def _rope_scaling(config: GgufSourceConfig) -> dict[str, Any]:
    """Return the config's RoPE scaling parameters (empty for unscaled legacy configs).

    transformers 5 aliases ``rope_scaling`` to ``rope_parameters``, which is always
    set and has ``rope_type="default"`` for unscaled RoPE; older configs set
    ``rope_scaling`` only when scaled.
    """
    rope_parameters = getattr(config, "rope_parameters", None) or {}
    return rope_parameters or getattr(config, "rope_scaling", None) or {}


# Multimodal RoPE splits plain RoPE into sections without scaling it; Qwen2-VL
# configs name it in the legacy ``type`` key. The sections are written separately.
_ROPE_TYPE_ALIASES = {"mrope": "default"}


def _rope_scaling_type(rope_scaling: dict[str, Any]) -> str:
    """Return the RoPE scaling type, preferring ``rope_type`` over the legacy ``type``.

    transformers 5 sets ``rope_type`` on every config but can keep a stale
    legacy ``type`` next to it (Qwen2.5-VL: ``type="mrope"``, ``rope_type="default"``).
    """
    rope_type = str(rope_scaling.get("rope_type", rope_scaling.get("type", "default")))
    return _ROPE_TYPE_ALIASES.get(rope_type, rope_type)


def _head_dim(config: GgufSourceConfig) -> int:
    return getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads


def _rotary_dim(config: GgufSourceConfig) -> int:
    """Return the number of rotated dimensions per attention head.

    That is the head dimension scaled by ``partial_rotary_factor``, read from
    ``rope_parameters`` (transformers 5) or the config (default 1).
    """
    factor = _rope_scaling(config).get("partial_rotary_factor")
    if factor is None:
        factor = getattr(config, "partial_rotary_factor", None)
    if factor is None:
        factor = 1.0
    return int(_head_dim(config) * factor)


def llama3_rope_freqs(config: GgufSourceConfig) -> dict[str, torch.Tensor]:
    """Synthesize llama.cpp's ``rope_freqs.weight`` for Llama 3 RoPE scaling.

    Llama 3.1+ (``rope_type="llama3"``) scales each RoPE frequency by a
    wavelength-dependent factor: short wavelengths are kept, long ones divided
    by ``factor``, and the band in between interpolated. llama.cpp has no
    metadata for this and reads the per-frequency divisors from
    ``rope_freqs.weight`` instead. Mirrors llama.cpp's
    ``LlamaModel.generate_extra_tensors``.

    Returns an empty mapping for configs without Llama 3 RoPE scaling, so
    ``Synthesize(llama3_rope_freqs)`` is safe for every Llama config.

    Note:
        llama.cpp only loads ``rope_freqs.weight`` as F32. Exports with a lower
        ``float_type`` should pin it to F32 via a
        ``float_type_overrides`` entry matching ``rope_freqs.weight``.
    """
    rope_scaling = _rope_scaling(config)
    if _rope_scaling_type(rope_scaling) != "llama3":
        return {}

    head_dim = _head_dim(config)
    exponents = torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim
    inv_freq = 1.0 / _rope_theta(config) ** exponents

    factor = rope_scaling.get("factor", 8.0)
    low_freq_factor = rope_scaling.get("low_freq_factor", 1.0)
    high_freq_factor = rope_scaling.get("high_freq_factor", 4.0)
    old_context_len = rope_scaling.get("original_max_position_embeddings", 8192)

    wavelen = 2 * math.pi / inv_freq
    smooth = (old_context_len / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
    interpolated = 1 / ((1 - smooth) / factor + smooth)
    freq_factors = torch.where(
        wavelen < old_context_len / high_freq_factor,
        1.0,
        torch.where(wavelen > old_context_len / low_freq_factor, factor, interpolated),
    )
    return {"rope_freqs.weight": freq_factors.float()}


# llama.cpp divides each RoPE frequency by its factor; a huge factor drives the
# rotation angle to ~0, leaving that dimension pair unrotated.
_UNROTATED_FREQ_FACTOR = 1e30


def gemma4_rope_freqs(config: GgufSourceConfig) -> dict[str, torch.Tensor]:
    """Synthesize llama.cpp's ``rope_freqs.weight`` for Gemma4's full-attention layers.

    Gemma4's full-attention layers use "proportional" RoPE with a
    ``partial_rotary_factor``: only the leading ``n_rot`` frequency pairs of
    each NEOX half rotate (``cc000000ss000000``). ggml's NEOX RoPE can only
    rotate a contiguous prefix (``ccss000000000000``), and the head dims cannot
    be reordered without breaking Gemma4's KV sharing. llama.cpp instead
    rotates the full head and receives per-frequency divisors: the RoPE
    scaling ``factor`` (``1.0`` when absent) for rotated pairs,
    :data:`_UNROTATED_FREQ_FACTOR` for the rest.

    The tensor is derived from config alone (``global_head_dim`` and
    ``rope_parameters["full_attention"]``) and mirrors llama.cpp's
    ``Gemma4Model.generate_extra_tensors``. Use it as
    ``Synthesize(gemma4_rope_freqs)`` in an adapter's ``tensor_rules``.

    Note:
        llama.cpp only loads ``rope_freqs.weight`` as F32, and the unrotated
        factors overflow to infinity in F16, so :data:`GEMMA4_ADAPTER` pins it
        to F32 whatever the export's ``float_type``. A matching
        ``float_type_overrides`` entry still takes precedence.

    Raises:
        ExportError: If the config has no proportional full-attention RoPE
            parameters, no ``global_head_dim``, or a non-positive ``factor``.
    """
    rope_parameters = getattr(config, "rope_parameters", None) or {}
    full_attention = rope_parameters.get("full_attention")
    if full_attention is None or full_attention.get("rope_type") != "proportional":
        msg = (
            "Gemma4 rope_freqs requires rope_parameters['full_attention'] with "
            + f"rope_type='proportional', got {full_attention!r}"
        )
        raise ExportError(msg)
    head_dim = getattr(config, "global_head_dim", None)
    if head_dim is None:
        msg = "Gemma4 rope_freqs requires 'global_head_dim' on the model config"
        raise ExportError(msg)

    # Transformers divides the proportional inverse frequencies by ``factor``,
    # which matches llama.cpp's divisor semantics.
    factor = full_attention.get("factor", 1.0)
    if not isinstance(factor, int | float) or isinstance(factor, bool) or factor <= 0:
        msg = f"Gemma4 rope_freqs requires a positive RoPE scaling 'factor', got {factor!r}"
        raise ExportError(msg)
    partial_rotary_factor = full_attention.get("partial_rotary_factor", 1.0)
    n_freqs = head_dim // 2
    n_rot = int(head_dim * partial_rotary_factor / 2)
    freq_factors = torch.full((n_freqs,), _UNROTATED_FREQ_FACTOR, dtype=torch.float32)
    freq_factors[:n_rot] = float(factor)
    return {"rope_freqs.weight": freq_factors}


def _write_common_metadata(writer: GGUFWriter, config: GgufSourceConfig) -> None:
    """Write metadata shared by all supported Llama-family architectures."""
    writer.add_context_length(config.max_position_embeddings)
    writer.add_embedding_length(config.hidden_size)
    writer.add_block_count(config.num_hidden_layers)
    writer.add_feed_forward_length(config.intermediate_size)
    writer.add_head_count(config.num_attention_heads)
    writer.add_head_count_kv(getattr(config, "num_key_value_heads", config.num_attention_heads))
    writer.add_rope_freq_base(_rope_theta(config))
    writer.add_layer_norm_rms_eps(config.rms_norm_eps)
    writer.add_vocab_size(config.vocab_size)

    rope_scaling = _rope_scaling(config)
    scaling_type = _rope_scaling_type(rope_scaling)
    type_map = {member.value: member for member in RopeScalingType}
    if scaling_type in ("default", "llama3"):
        # Llama 3 scaling lives in rope_freqs.weight (see `llama3_rope_freqs`);
        # a bare factor would make llama.cpp apply linear scaling instead.
        writer.add_rope_scaling_type(RopeScalingType.NONE)
    elif scaling_type in type_map:
        writer.add_rope_scaling_type(type_map[scaling_type])
        if "factor" in rope_scaling:
            writer.add_rope_scaling_factor(rope_scaling["factor"])
    else:
        msg = f"GGUF export does not support RoPE scaling type '{scaling_type}'"
        raise ExportError(msg)


def _write_qwen3_metadata(writer: GGUFWriter, config: GgufSourceConfig) -> None:
    """Write Qwen3 metadata (common set plus attention head dimension)."""
    _write_common_metadata(writer, config)
    head_dim = getattr(config, "head_dim", None)
    if head_dim is not None:
        writer.add_key_length(head_dim)
        writer.add_value_length(head_dim)


def _require_multimodal_config(config: Any) -> GgufSourceConfig:
    """Resolve the top-level config of a vision-language checkpoint to its text view.

    Rejects a bare ``text_config``: it lacks ``vision_config`` and, in
    transformers 5, may lack ``tie_word_embeddings``, which would silently
    change the export.
    """
    if (
        getattr(config, "text_config", None) is None
        or getattr(config, "vision_config", None) is None
    ):
        msg = (
            "Vision-language GGUF export needs the top-level model config (with "
            + "'text_config' and 'vision_config'), e.g. model.config, not its text_config"
        )
        raise ExportError(msg)
    return text_config_view(config)


# llama.cpp's multimodal RoPE sections: [time, height, width, extra].
_N_MROPE_SECTIONS = 4


# transformers' fallback when a Qwen3-VL config omits ``mrope_section``.
_QWEN3VL_DEFAULT_MROPE_SECTION = (24, 20, 20)


def _mrope_sections(config: GgufSourceConfig, default: Sequence[int] = ()) -> list[int]:
    """Return the config's multimodal RoPE sections, checked against the head.

    Each section is a number of rotary frequency pairs, so together they must
    cover half the rotated part of the head (see :func:`_rotary_dim`).
    ``default`` is used if the config sets none.

    Raises:
        ExportError: If there are not 1 to 4 sections or they don't cover
            the rotary dimensions.
    """
    sections = [int(n) for n in _rope_scaling(config).get("mrope_section") or default]
    if not 0 < len(sections) <= _N_MROPE_SECTIONS:
        msg = (
            f"Multimodal RoPE export needs 1 to {_N_MROPE_SECTIONS} entries in "
            + f"rope_parameters['mrope_section'], got {sections}"
        )
        raise ExportError(msg)
    rotary_dim = _rotary_dim(config)
    if 2 * sum(sections) != rotary_dim:
        msg = (
            f"rope_parameters['mrope_section'] {sections} covers {2 * sum(sections)} "
            + f"rotary dims, but the head dimension is {_head_dim(config)} with "
            + f"{rotary_dim} rotary dims"
        )
        raise ExportError(msg)
    return sections


def _write_mrope_sections(
    writer: GGUFWriter, config: GgufSourceConfig, default: Sequence[int] = ()
) -> None:
    """Write the multimodal RoPE sections, padded to llama.cpp's four.

    Raises:
        ExportError: If the sections are invalid (see :func:`_mrope_sections`).
    """
    sections = _mrope_sections(config, default)
    writer.add_rope_dimension_sections(sections + [0] * (_N_MROPE_SECTIONS - len(sections)))


def _write_qwen2vl_metadata(writer: GGUFWriter, config: GgufSourceConfig) -> None:
    """Write Qwen2.5-VL text-decoder metadata (Qwen2 set plus multimodal RoPE sections)."""
    _write_common_metadata(writer, config)
    _write_mrope_sections(writer, config)


def _write_qwen3vl_metadata(writer: GGUFWriter, config: GgufSourceConfig) -> None:
    """Write Qwen3-VL text-decoder metadata.

    Adds the multimodal RoPE sections (transformers' ``[24, 20, 20]`` if the
    config sets none) and the number of deepstack layers, i.e. the vision
    features injected into the first decoder layers, to the Qwen3 set. Mirrors
    llama.cpp's ``Qwen3VLTextModel`` converter.

    Raises:
        ExportError: If the deepstack layers are not fewer than the decoder
            layers. llama.cpp keeps only the output rows at the last layer
            and then adds the full-length deepstack features to them, which
            crashes multi-token decoding.
    """
    _write_qwen3_metadata(writer, config)
    _write_mrope_sections(writer, config, _QWEN3VL_DEFAULT_MROPE_SECTION)
    vision_config = getattr(config, "vision_config", None)
    deepstack_visual_indexes = getattr(vision_config, "deepstack_visual_indexes", None) or ()
    n_deepstack_layers = len(deepstack_visual_indexes)
    if n_deepstack_layers >= config.num_hidden_layers:
        msg = (
            f"Qwen3-VL has {n_deepstack_layers} deepstack layers but only "
            + f"{config.num_hidden_layers} decoder layers; llama.cpp needs more decoder "
            + "layers than deepstack layers"
        )
        raise ExportError(msg)
    writer.add_num_deepstack_layers(n_deepstack_layers)


def _require_config(config: GgufSourceConfig, name: str, arch: str) -> Any:
    value = getattr(config, name, None)
    if value is None:
        msg = f"{arch} GGUF export requires '{name}' on the model config"
        raise ExportError(msg)
    return value


def _write_gemma4_metadata(writer: GGUFWriter, config: GgufSourceConfig) -> None:
    """Write Gemma4 text-decoder metadata, mirroring llama.cpp's ``Gemma4Model`` converter.

    Expects the text config (``Gemma4TextConfig``, i.e. ``config.text_config``
    of a multimodal checkpoint). Full-attention layers use ``global_head_dim``
    and ``rope_parameters["full_attention"]``; sliding-window layers use
    ``head_dim`` and ``rope_parameters["sliding_attention"]``.

    Raises:
        ExportError: If a required Gemma4 config field is missing, the config
            enables the MoE block (not supported), or its KV-shared layers
            follow a layout llama.cpp cannot load.
    """
    if getattr(config, "enable_moe_block", False):
        msg = "Gemma4 GGUF export does not support MoE variants (enable_moe_block=True)"
        raise ExportError(msg)
    layer_types = _require_config(config, "layer_types", "Gemma4")
    rope_parameters = _require_config(config, "rope_parameters", "Gemma4")
    num_kv_shared_layers = _require_config(config, "num_kv_shared_layers", "Gemma4")
    head_dim_full = _require_config(config, "global_head_dim", "Gemma4")
    head_dim_swa = _require_config(config, "head_dim", "Gemma4")
    n_layers = config.num_hidden_layers
    swa_layers = [layer_type == "sliding_attention" for layer_type in layer_types]

    # llama.cpp points KV-shared sliding-window layers at the second-to-last
    # non-shared layer and full-attention ones at the last, so those two layers
    # must be one sliding-window and one full-attention layer, in that order.
    first_shared_layer = n_layers - num_kv_shared_layers
    if num_kv_shared_layers and (
        first_shared_layer < 2
        or swa_layers[first_shared_layer - 2 : first_shared_layer] != [True, False]
    ):
        msg = (
            "llama.cpp requires the last two non-KV-shared Gemma4 layers to be a "
            + "sliding-window layer followed by a full-attention layer"
        )
        raise ExportError(msg)

    writer.add_block_count(n_layers)
    writer.add_context_length(config.max_position_embeddings)
    writer.add_embedding_length(config.hidden_size)
    writer.add_head_count(config.num_attention_heads)
    writer.add_layer_norm_rms_eps(config.rms_norm_eps)

    # Double-wide MLPs only apply to the KV-shared layers.
    n_ff = config.intermediate_size
    if getattr(config, "use_double_wide_mlp", False):
        writer.add_feed_forward_length([
            n_ff if layer < first_shared_layer else 2 * n_ff for layer in range(n_layers)
        ])
    else:
        writer.add_feed_forward_length(n_ff)

    n_head_kv_swa = getattr(config, "num_key_value_heads", config.num_attention_heads)
    n_head_kv_full = getattr(config, "num_global_key_value_heads", None)
    if n_head_kv_full is None:
        writer.add_head_count_kv(n_head_kv_swa)
    else:
        writer.add_head_count_kv([n_head_kv_swa if swa else n_head_kv_full for swa in swa_layers])

    writer.add_key_length(head_dim_full)
    writer.add_value_length(head_dim_full)
    writer.add_key_length_swa(head_dim_swa)
    writer.add_value_length_swa(head_dim_swa)
    writer.add_sliding_window(_require_config(config, "sliding_window", "Gemma4"))
    writer.add_sliding_window_pattern(swa_layers)
    writer.add_shared_kv_layers(num_kv_shared_layers)
    writer.add_embedding_length_per_layer_input(
        getattr(config, "hidden_size_per_layer_input", None) or 0
    )
    if final_logit_softcap := getattr(config, "final_logit_softcapping", None):
        writer.add_final_logit_softcapping(final_logit_softcap)

    # Full-attention layers rotate the whole head; their partial rotation is
    # encoded in the synthesized rope_freqs tensor (see gemma4_rope_freqs).
    rope_swa = rope_parameters.get("sliding_attention", {})
    rope_theta = (rope_parameters.get("full_attention") or {}).get("rope_theta")
    if rope_theta is None:
        msg = "Gemma4 GGUF export requires rope_parameters['full_attention']['rope_theta']"
        raise ExportError(msg)
    writer.add_rope_freq_base(rope_theta)
    if (rope_theta_swa := rope_swa.get("rope_theta")) is not None:
        writer.add_rope_freq_base_swa(rope_theta_swa)
    writer.add_rope_dimension_count(head_dim_full)
    writer.add_rope_dimension_count_swa(
        int(head_dim_swa * rope_swa.get("partial_rotary_factor", 1.0))
    )


_SHORT_CONV_PATTERN = r"model\.layers\.\d+\.conv\.conv\.weight"


def _squeeze_short_conv(tensor: ExtractedTensor, config: GgufSourceConfig) -> ExtractedTensor:
    """Squeeze a depthwise short-conv kernel ``[C, 1, L]`` to llama.cpp's ``[C, L]``.

    Raises:
        ExportError: If the kernel is quantized (its length-``L`` rows can't
            hold a quantization block, and llama.cpp only loads it as F32) or
            is not a depthwise kernel.
    """
    del config
    # The pipeline's extraction already rejects quantized 3-D weights; this
    # guards tensors passed to the rule directly.
    if tensor.kind == "quantized" or tensor.float_data is None:
        msg = (
            f"GGUF export needs the short-conv kernel '{tensor.hf_name}' in float; "
            + "exclude it from quantization"
        )
        raise ExportError(msg)
    data = tensor.float_data
    if data.ndim != 3 or data.shape[1] != 1:
        msg = (
            f"Expected a depthwise short-conv kernel [C, 1, L] for '{tensor.hf_name}', "
            + f"got shape {list(data.shape)}"
        )
        raise ExportError(msg)
    return replace(tensor, float_data=data.squeeze(1))


def _pin_short_conv_float_type(gguf_name: str, ndim: int, float_type: str) -> str | None:
    """Pin the tensors llama.cpp's short-conv loaders only read as F32.

    Mirrors llama.cpp's converter: 1-D tensors (norms) and the short-conv kernels.
    """
    del float_type
    if ndim <= 1 or gguf_name.endswith(".shortconv.conv.weight"):
        return "F32"
    return None


_LFM2_LAYER_TYPES = frozenset({"conv", "full_attention"})
_LFM2_MODEL_TYPE = "lfm2"


def _resolve_lfm2_config(config: Any) -> GgufSourceConfig:
    """Reject configs llama.cpp's LFM2 loader can't run before extraction.

    LFM2-MoE (``lfm2_moe``) is a separate llama.cpp architecture, and LFM2-VL
    (``lfm2_vl``) nests its decoder next to a vision tower. Configs without a
    ``model_type`` (e.g. a ``SimpleNamespace``) are accepted.

    Raises:
        ExportError: If the config's ``model_type`` is set and is not ``lfm2``,
            ``layer_types`` is missing, or the config enables a variant
            llama.cpp's LFM2 loader can't run (see :func:`_validate_lfm2_config`).
    """
    model_type = getattr(config, "model_type", None)
    if model_type is not None and model_type != _LFM2_MODEL_TYPE:
        msg = (
            f"LFM2 GGUF export supports model_type {_LFM2_MODEL_TYPE!r} "
            + f"(Lfm2ForCausalLM), got {model_type!r}"
        )
        raise ExportError(msg)
    resolved = cast(GgufSourceConfig, config)
    _validate_lfm2_config(resolved, list(_require_config(resolved, "layer_types", "LFM2")))
    return resolved


def _lfm2_feed_forward_length(config: GgufSourceConfig) -> int:
    """Return the FFN width of LFM2's SwiGLU blocks.

    Mirrors transformers' ``Lfm2MLP``, which shapes the FFN weights: with
    ``block_auto_adjust_ff_dim`` the configured ``intermediate_size`` is cut
    to two thirds, scaled by ``block_ffn_dim_multiplier``, and rounded up to
    a multiple of ``block_multiple_of``.
    """
    n_ff = int(config.intermediate_size)
    if not _require_config(config, "block_auto_adjust_ff_dim", "LFM2"):
        return n_ff
    n_ff = int(2 * n_ff / 3)
    multiplier = getattr(config, "block_ffn_dim_multiplier", None)
    if multiplier is not None:
        multiple_of = _require_config(config, "block_multiple_of", "LFM2")
        n_ff = int(multiplier * n_ff)
        n_ff = multiple_of * ((n_ff + multiple_of - 1) // multiple_of)
    return n_ff


def _validate_lfm2_config(config: GgufSourceConfig, layer_types: list[str]) -> None:
    """Reject LFM2 variants llama.cpp's LFM2 loader can't run.

    Raises:
        ExportError: On unknown layer types, a layer-type count that differs
            from the layer count, conv biases, a head dim other than
            ``hidden_size / num_attention_heads``, or scaled RoPE.
    """
    head_dim = getattr(config, "head_dim", None)
    default_head_dim = config.hidden_size // config.num_attention_heads
    scaling_type = _rope_scaling_type(_rope_scaling(config))
    msg = None
    if unknown := sorted(set(layer_types) - _LFM2_LAYER_TYPES):
        msg = f"does not support layer types {unknown}"
    elif len(layer_types) != config.num_hidden_layers:
        msg = f"got {len(layer_types)} layer_types for {config.num_hidden_layers} layers"
    elif getattr(config, "conv_bias", False):
        msg = "does not support conv_bias=True"
    elif head_dim is not None and head_dim != default_head_dim:
        msg = f"requires head_dim == hidden_size / num_attention_heads, got {head_dim}"
    elif scaling_type != "default":
        msg = f"does not support RoPE scaling type '{scaling_type}'"
    if msg is not None:
        msg = f"LFM2 GGUF export {msg}"
        raise ExportError(msg)


def _write_lfm2_metadata(writer: GGUFWriter, config: GgufSourceConfig) -> None:
    """Write LFM2 text-decoder metadata, mirroring llama.cpp's ``LFM2Model`` converter.

    Conv layers are marked by zero KV heads; the FFN width follows the
    weights (see :func:`_lfm2_feed_forward_length`), not ``intermediate_size``.
    Expects a config already checked by :func:`_resolve_lfm2_config`.

    Raises:
        ExportError: If a required LFM2 config field is missing.
    """
    layer_types = list(_require_config(config, "layer_types", "LFM2"))
    n_head_kv = getattr(config, "num_key_value_heads", config.num_attention_heads)

    writer.add_block_count(config.num_hidden_layers)
    writer.add_context_length(config.max_position_embeddings)
    writer.add_embedding_length(config.hidden_size)
    writer.add_feed_forward_length(_lfm2_feed_forward_length(config))
    writer.add_head_count(config.num_attention_heads)
    writer.add_head_count_kv([0 if lt == "conv" else n_head_kv for lt in layer_types])
    writer.add_rope_freq_base(_rope_theta(config))
    writer.add_layer_norm_rms_eps(_require_config(config, "norm_eps", "LFM2"))
    writer.add_vocab_size(config.vocab_size)
    writer.add_shortconv_l_cache(_require_config(config, "conv_L_cache", "LFM2"))


# Chat-template markers llama.cpp's chat parser must see in the output, so they
# are typed USER_DEFINED (always rendered) rather than CONTROL.
_GEMMA4_VISIBLE_TOKENS = frozenset({
    "<|channel>",
    "<channel|>",
    "<|tool_call>",
    "<tool_call|>",
    "<|tool_response>",
    "<tool_response|>",
    '<|"|>',
})


# Matches the text decoder under both the text-only and the multimodal layout.
_QWEN35_LAYERS = r"model\.(?:language_model\.)?layers\.\d+"
# Every Qwen3.5 RMSNorm except the gated ``linear_attn.norm`` scales by ``1 + w``.
_QWEN35_SHIFTED_NORM_PATTERN = (
    r"model\.(?:language_model\.)?(?:norm|layers\.\d+\."
    + r"(?:input_layernorm|post_attention_layernorm|self_attn\.[qk]_norm))\.weight"
)
_QWEN35_A_LOG_PATTERN = _QWEN35_LAYERS + r"\.linear_attn\.A_log"
_QWEN35_CONV_PATTERN = _QWEN35_LAYERS + r"\.linear_attn\.conv1d\.weight"
# The Gated DeltaNet tensors with a value-head axis.
_QWEN35_V_HEAD_PATTERN = (
    _QWEN35_LAYERS
    + r"\.linear_attn\.(?:(?:in_proj_(?:qkv|z|a|b)|conv1d|out_proj)\.weight|A_log|dt_bias)"
)
# transformers' default when a Qwen3.5 config omits ``mrope_section``.
_QWEN35_DEFAULT_MROPE_SECTION = (11, 11, 10)
# The text decoder's model_type, for both the VLM (``qwen3_5``) and the text-only model.
_QWEN35_MODEL_TYPE = "qwen3_5_text"


def _float_data(tensor: ExtractedTensor) -> torch.Tensor:
    # Extraction only quantizes 2-D weights, so the 1-D and 3-D tensors the
    # qwen35 rules rewrite are always float.
    assert tensor.kind != "quantized" and tensor.float_data is not None
    return tensor.float_data


def _shift_norm_weight(tensor: ExtractedTensor, config: GgufSourceConfig) -> ExtractedTensor:
    """Fold an RMSNorm that scales by ``1 + w`` into llama.cpp's plain ``w`` scale.

    Computed in float32, as transformers' ``Qwen3_5RMSNorm`` does.
    """
    del config
    return replace(tensor, float_data=_float_data(tensor).float() + 1.0)


def _qwen35_ssm_a(tensor: ExtractedTensor, config: GgufSourceConfig) -> ExtractedTensor:
    """Turn the Gated DeltaNet ``A_log`` into the decay rate ``-exp(A_log)`` llama.cpp reads.

    Computed in float32, as transformers' ``Qwen3_5GatedDeltaNet`` does.
    """
    del config
    return replace(tensor, float_data=-torch.exp(_float_data(tensor).float()))


def _qwen35_v_head_index(config: GgufSourceConfig, head_dim: int) -> torch.Tensor:
    """Return the index that reorders value heads from grouped to tiled order.

    transformers groups the value heads by the key head they share,
    ``(n_k_heads, v_per_k)``; llama.cpp's ``qwen35`` graph expects them tiled,
    ``(v_per_k, n_k_heads)``. Each head spans ``head_dim`` consecutive entries.
    """
    n_k_heads = _require_config(config, "linear_num_key_heads", "Qwen3.5")
    n_v_heads = _require_config(config, "linear_num_value_heads", "Qwen3.5")
    index = torch.arange(n_v_heads * head_dim).reshape(n_k_heads, n_v_heads // n_k_heads, head_dim)
    return index.transpose(0, 1).reshape(-1)


def _check_v_head_axis(hf_name: str, axis: str, size: int, expected: int) -> None:
    if size != expected:
        msg = (
            f"Cannot reorder the value heads of '{hf_name}': it has {size} {axis}, but the "
            + f"config implies {expected}"
        )
        raise ExportError(msg)


def _qwen35_reorder_v_heads(tensor: ExtractedTensor, config: GgufSourceConfig) -> ExtractedTensor:
    """Reorder the value heads of a Gated DeltaNet tensor into llama.cpp's tiled order.

    Mirrors ``_LinearAttentionVReorderBase`` in llama.cpp's converter: the
    value-head rows of ``in_proj_qkv`` (its query and key rows stay put),
    ``in_proj_z``, ``in_proj_a``/``in_proj_b``, ``A_log``, ``dt_bias``, and the
    conv kernel's value channels are reordered, and so are the input columns of
    ``out_proj``. A no-op when there are as many key heads as value heads.

    Raises:
        ExportError: If a tensor's size doesn't match the config, or
            ``linear_value_head_dim`` isn't a multiple of a quantized
            ``out_proj``'s block size.
    """
    n_k_heads = _require_config(config, "linear_num_key_heads", "Qwen3.5")
    if n_k_heads == _require_config(config, "linear_num_value_heads", "Qwen3.5"):
        return tensor
    head_v_dim = _require_config(config, "linear_value_head_dim", "Qwen3.5")
    name = tensor.hf_name
    if name.endswith("out_proj.weight"):
        index = _qwen35_v_head_index(config, head_v_dim)
        if tensor.kind == "quantized":
            assert tensor.cols is not None and tensor.quant_format is not None
            n_cols, block_size = tensor.cols, tensor.quant_format.block_size
            if head_v_dim % block_size != 0:
                msg = (
                    f"Cannot reorder the value heads of '{name}': linear_value_head_dim "
                    + f"{head_v_dim} is not a multiple of its quantization block size "
                    + f"{block_size}"
                )
                raise ExportError(msg)
        else:
            n_cols = _float_data(tensor).shape[-1]
        _check_v_head_axis(name, "columns", n_cols, len(index))
        return _permute_column_blocks(tensor, index)

    if name.endswith(("in_proj_qkv.weight", "conv1d.weight")):
        # Query and key rows (or channels) come first; only the value part moves.
        n_qk = 2 * n_k_heads * _require_config(config, "linear_key_head_dim", "Qwen3.5")
        v_index = _qwen35_v_head_index(config, head_v_dim)
        index = torch.cat([torch.arange(n_qk), n_qk + v_index])
    elif name.endswith("in_proj_z.weight"):
        index = _qwen35_v_head_index(config, head_v_dim)
    else:  # in_proj_a, in_proj_b, A_log, dt_bias: one entry per value head.
        index = _qwen35_v_head_index(config, 1)
    n_rows = tensor.rows if tensor.kind == "quantized" else len(_float_data(tensor))
    _check_v_head_axis(name, "rows", n_rows, len(index))
    return _permute_rows(tensor, index)


def _pin_qwen35_float_type(gguf_name: str, ndim: int, float_type: str) -> str | None:
    """Pin the tensors llama.cpp's converter writes as F32.

    Those are the 1-D tensors (norms, ``ssm_a``, ``ssm_dt.bias``) and the conv kernels.
    """
    del float_type
    if ndim <= 1 or gguf_name.endswith(".ssm_conv1d.weight"):
        return "F32"
    return None


def _qwen35_full_attention_interval(layer_types: list[str], n_layers: int) -> int:
    """Return the full-attention interval that reproduces ``layer_types``.

    The export writes the layer pattern as ``full_attention_interval`` only,
    from which llama.cpp's ``qwen35`` loader derives the layer types: layer
    ``i`` is full attention iff ``(i + 1) % interval == 0``. (The loader also
    accepts a per-layer ``recurrent_layers`` array, which is not written.)

    Raises:
        ExportError: If ``layer_types`` has the wrong length or no such interval.
    """
    if len(layer_types) != n_layers:
        msg = f"Qwen3.5 GGUF export got {len(layer_types)} layer_types for {n_layers} layers"
        raise ExportError(msg)
    interval = layer_types.index("full_attention") + 1 if "full_attention" in layer_types else 0
    expected = [
        "full_attention" if interval and (i + 1) % interval == 0 else "linear_attention"
        for i in range(n_layers)
    ]
    if interval == 0 or layer_types != expected:
        msg = (
            "Qwen3.5 GGUF export needs a full-attention layer every N layers "
            + "(it writes the layer pattern as full_attention_interval), "
            + f"got layer_types {layer_types}"
        )
        raise ExportError(msg)
    return interval


def _validate_qwen35_config(config: GgufSourceConfig) -> None:
    """Reject Qwen3.5 variants llama.cpp's ``qwen35`` loader can't run.

    Qwen3.5-MoE (``qwen3_5_moe_text``) is a separate llama.cpp architecture.
    Configs without a ``model_type`` (e.g. a ``SimpleNamespace``) are accepted.

    Raises:
        ExportError: If the config's ``model_type`` is set and is not
            ``qwen3_5_text``, ``layer_types`` is missing or doesn't repeat with
            a fixed full-attention interval, the linear-attention layers have
            no key or value heads or different key and value head dimensions
            (llama.cpp reads both as ``ssm.state_size``), their value heads
            aren't a multiple of the key heads, or the multimodal RoPE sections don't
            cover the rotary dimensions (see :func:`_mrope_sections`).
    """
    model_type = getattr(config, "model_type", None)
    if model_type is not None and model_type != _QWEN35_MODEL_TYPE:
        msg = (
            f"Qwen3.5 GGUF export supports the dense model_type {_QWEN35_MODEL_TYPE!r}, "
            + f"got {model_type!r}"
        )
        raise ExportError(msg)
    layer_types = list(_require_config(config, "layer_types", "Qwen3.5"))
    _qwen35_full_attention_interval(layer_types, config.num_hidden_layers)
    n_k_heads = _require_config(config, "linear_num_key_heads", "Qwen3.5")
    n_v_heads = _require_config(config, "linear_num_value_heads", "Qwen3.5")
    if n_k_heads < 1 or n_v_heads < 1:
        msg = (
            "Qwen3.5 GGUF export needs linear-attention key and value heads, got "
            + f"{n_k_heads} key and {n_v_heads} value heads"
        )
        raise ExportError(msg)
    head_k_dim = _require_config(config, "linear_key_head_dim", "Qwen3.5")
    head_v_dim = _require_config(config, "linear_value_head_dim", "Qwen3.5")
    if head_k_dim != head_v_dim:
        msg = (
            "Qwen3.5 GGUF export needs equal linear-attention key and value head "
            + f"dimensions (llama.cpp reads both from ssm.state_size), got {head_k_dim} "
            + f"and {head_v_dim}"
        )
        raise ExportError(msg)
    if n_v_heads % n_k_heads != 0:
        msg = (
            "Qwen3.5 GGUF export needs the linear-attention value heads to be a "
            + f"multiple of the key heads, got {n_k_heads} key and {n_v_heads} value heads"
        )
        raise ExportError(msg)
    _mrope_sections(config, _QWEN35_DEFAULT_MROPE_SECTION)


def _write_qwen35_metadata(writer: GGUFWriter, config: GgufSourceConfig) -> None:
    """Write Qwen3.5 text-decoder metadata, mirroring llama.cpp's ``Qwen3_5TextModel`` converter.

    Adds the attention head dimension, the partial and multimodal RoPE
    dimensions, the Gated DeltaNet sizes, and the full-attention interval to
    the common set. Writes no multi-token-prediction (MTP) layers: transformers
    does not load them. Expects a config already checked by
    :func:`_resolve_qwen35_config`.

    Raises:
        ExportError: If a required Qwen3.5 config field is missing.
    """
    layer_types = list(_require_config(config, "layer_types", "Qwen3.5"))
    interval = _qwen35_full_attention_interval(layer_types, config.num_hidden_layers)
    n_k_heads = _require_config(config, "linear_num_key_heads", "Qwen3.5")
    n_v_heads = _require_config(config, "linear_num_value_heads", "Qwen3.5")
    head_v_dim = _require_config(config, "linear_value_head_dim", "Qwen3.5")

    _write_common_metadata(writer, config)
    head_dim = _head_dim(config)
    writer.add_key_length(head_dim)
    writer.add_value_length(head_dim)
    writer.add_rope_dimension_count(_rotary_dim(config))
    _write_mrope_sections(writer, config, _QWEN35_DEFAULT_MROPE_SECTION)
    writer.add_ssm_conv_kernel(_require_config(config, "linear_conv_kernel_dim", "Qwen3.5"))
    writer.add_ssm_state_size(_require_config(config, "linear_key_head_dim", "Qwen3.5"))
    writer.add_ssm_group_count(n_k_heads)
    writer.add_ssm_time_step_rank(n_v_heads)
    writer.add_ssm_inner_size(head_v_dim * n_v_heads)
    writer.add_full_attention_interval(interval)


class _Qwen35VlmConfig:
    """A Qwen3.5 VLM's text view whose ``tie_word_embeddings`` is the top-level one.

    Unlike the Qwen-VL text configs, ``Qwen3_5TextConfig`` has its own
    ``tie_word_embeddings`` (default false), but transformers ties the VLM's
    head by the top-level flag.
    """

    __slots__ = ("_text_view", "tie_word_embeddings")

    def __init__(self, text_view: GgufSourceConfig, tie_word_embeddings: bool) -> None:
        self._text_view = text_view
        self.tie_word_embeddings = tie_word_embeddings

    def __getattr__(self, name: str) -> Any:
        if name in self.__slots__:
            # Unset slot, e.g. while copying: don't recurse into ourselves.
            raise AttributeError(name)
        return getattr(self._text_view, name)


def _resolve_qwen35_config(config: Any) -> GgufSourceConfig:
    """Accept a Qwen3.5 VLM's top-level config or a text-only decoder config.

    Rejects variants llama.cpp's ``qwen35`` loader can't run before extraction.

    Raises:
        ExportError: If the config is not supported (see
            :func:`_validate_qwen35_config`).
    """
    if getattr(config, "text_config", None) is None:
        resolved = cast(GgufSourceConfig, config)
    else:
        text_view = _require_multimodal_config(config)
        tie = bool(getattr(config, "tie_word_embeddings", False))
        resolved = cast(GgufSourceConfig, _Qwen35VlmConfig(text_view, tie))
    _validate_qwen35_config(resolved)
    return resolved


LLAMA_ADAPTER = ArchAdapter(
    gguf_arch="llama",
    tensor_rules=(
        DROP_TIED_LM_HEAD,
        Transform(_QK_PROJ_PATTERN, llama_rope_permute),
        Rename(llama_name_map),
        Synthesize(llama3_rope_freqs),
    ),
    write_metadata=_write_common_metadata,
    tokenizer_model="gpt2",
    tokenizer_pre="llama-bpe",
)
"""Built-in adapter for llama3-family models.

Uses llama.cpp's ``llama-bpe`` pre-tokenizer. For llama2, construct a variant
with ``tokenizer_pre="default"``.
"""

QWEN2_ADAPTER = ArchAdapter(
    gguf_arch="qwen2",
    tensor_rules=(DROP_TIED_LM_HEAD, Rename(qwen2_name_map)),
    write_metadata=_write_common_metadata,
    tokenizer_model="gpt2",
    tokenizer_pre="qwen2",
)
"""Built-in adapter for Qwen2 / Qwen2.5 models."""

QWEN3_ADAPTER = ArchAdapter(
    gguf_arch="qwen3",
    tensor_rules=(DROP_TIED_LM_HEAD, Rename(qwen3_name_map)),
    write_metadata=_write_qwen3_metadata,
    tokenizer_model="gpt2",
    tokenizer_pre="qwen2",
)
"""Built-in adapter for Qwen3 models."""

QWEN25VL_ADAPTER = ArchAdapter(
    gguf_arch="qwen2vl",
    tensor_rules=(_DROP_QWENVL_VISION, DROP_TIED_LM_HEAD, Rename(qwen2vl_name_map)),
    write_metadata=_write_qwen2vl_metadata,
    tokenizer_model="gpt2",
    tokenizer_pre="qwen2",
    resolve_config=_require_multimodal_config,
)
"""Built-in adapter for Qwen2.5-VL text decoders.

Exports the text decoder of ``Qwen2_5_VLForConditionalGeneration``; export the
vision tower with :data:`~fastforward.export.stages.gguf.QWEN25VL_MMPROJ_ADAPTER`.
Pass the top-level config (``model.config``) as
``model_config``: transformers 5 keeps ``tie_word_embeddings`` there, not on
``text_config``.
"""

QWEN3VL_ADAPTER = ArchAdapter(
    gguf_arch="qwen3vl",
    tensor_rules=(_DROP_QWENVL_VISION, DROP_TIED_LM_HEAD, Rename(qwen3vl_name_map)),
    write_metadata=_write_qwen3vl_metadata,
    tokenizer_model="gpt2",
    tokenizer_pre="qwen2",
    resolve_config=_require_multimodal_config,
)
"""Built-in adapter for Qwen3-VL text decoders.

Exports the text decoder of ``Qwen3VLForConditionalGeneration``; export the
vision tower with :data:`~fastforward.export.stages.gguf.QWEN3VL_MMPROJ_ADAPTER`.
Pass the top-level config (``model.config``) as
``model_config``: the deepstack layer count comes from its ``vision_config``.
"""


def _pin_gemma4_float_type(gguf_name: str, ndim: int, float_type: str) -> str | None:
    """Pin the tensors llama.cpp only loads as F32 (``rope_freqs.weight``)."""
    del ndim, float_type
    return "F32" if gguf_name == "rope_freqs.weight" else None


GEMMA4_ADAPTER = ArchAdapter(
    gguf_arch="gemma4",
    tensor_rules=(
        DROP_TIED_LM_HEAD,
        Rename(gemma4_name_map),
        Synthesize(gemma4_rope_freqs),
    ),
    write_metadata=_write_gemma4_metadata,
    tokenizer_model="gemma4",
    tokenizer_pre=None,
    write_vocab=make_llama_hf_vocab_writer(
        user_defined_tokens=_GEMMA4_VISIBLE_TOKENS, add_bos_token=True, add_space_prefix=False
    ),
    pin_float_type=_pin_gemma4_float_type,
)
"""Built-in adapter for dense Gemma4 text decoders (e.g. ``gemma-4-E4B``).

Works with both ``Gemma4ForCausalLM`` and ``Gemma4ForConditionalGeneration``;
the vision and audio towers of the latter are not exported. Pass the text
config (``config.text_config`` for multimodal checkpoints) as ``model_config``.
"""

LFM2_ADAPTER = ArchAdapter(
    gguf_arch="lfm2",
    tensor_rules=(
        DROP_TIED_LM_HEAD,
        Transform(_SHORT_CONV_PATTERN, _squeeze_short_conv),
        Rename(lfm2_name_map),
    ),
    write_metadata=_write_lfm2_metadata,
    tokenizer_model="gpt2",
    tokenizer_pre="lfm2",
    pin_float_type=_pin_short_conv_float_type,
    resolve_config=_resolve_lfm2_config,
)
"""Built-in adapter for LFM2 / LFM2.5 text decoders (``Lfm2ForCausalLM``).

Pass ``model.config`` as ``model_config``; LFM2-MoE and LFM2-VL configs are
rejected. Leave the short-conv kernels (``conv.conv``) unquantized: llama.cpp loads them
as F32.
"""

QWEN35_ADAPTER = ArchAdapter(
    gguf_arch="qwen35",
    tensor_rules=(
        _DROP_QWENVL_VISION,
        DROP_TIED_LM_HEAD,
        Transform(_QWEN35_SHIFTED_NORM_PATTERN, _shift_norm_weight),
        Transform(_QWEN35_A_LOG_PATTERN, _qwen35_ssm_a),
        Transform(_QWEN35_CONV_PATTERN, _squeeze_short_conv),
        Transform(_QWEN35_V_HEAD_PATTERN, _qwen35_reorder_v_heads),
        Rename(qwen35_name_map),
    ),
    write_metadata=_write_qwen35_metadata,
    tokenizer_model="gpt2",
    tokenizer_pre="qwen35",
    resolve_config=_resolve_qwen35_config,
    pin_float_type=_pin_qwen35_float_type,
)
"""Built-in adapter for dense Qwen3.5 text decoders (e.g. ``Qwen3.5-2B``).

Works with both ``Qwen3_5ForConditionalGeneration`` (pass the top-level
``model.config``) and ``Qwen3_5ForCausalLM``; export the vision tower of the
former with :data:`~fastforward.export.stages.gguf.QWEN3VL_MMPROJ_ADAPTER`.
Checkpoints with more linear-attention value heads than key heads (Qwen3.5-4B
and up) have their value heads reordered for llama.cpp; a quantized
``out_proj`` then needs ``linear_value_head_dim`` to be a multiple of the
quantization block size. Leave the conv kernels (``linear_attn.conv1d``)
unquantized: llama.cpp loads them as F32. Checkpoints whose ``out_proj`` has a
Hadamard rotation folded in are not supported.
"""
