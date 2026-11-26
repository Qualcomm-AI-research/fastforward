# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear

"""HuggingFace -> GGUF tensor-name mapping for supported architectures.

The mapping is architecture-specific because different model families expose
different submodules (for example Qwen3 carries per-head ``q_norm``/``k_norm``
tensors that Llama does not). Each map returns the GGUF tensor name for a given
HuggingFace parameter name, or ``None`` when the parameter has no GGUF
counterpart and should be skipped.
"""

import re

from typing import Callable, TypeAlias

_NameMapT: TypeAlias = Callable[[str], str | None]

_STATIC_MAP = {
    "model.embed_tokens.weight": "token_embd.weight",
    "model.norm.weight": "output_norm.weight",
    "lm_head.weight": "output.weight",
}

# Layer-local tensors shared by every currently-supported architecture.
_COMMON_LAYER_PATTERNS = {
    r"model\.layers\.(\d+)\.input_layernorm\.weight$": "blk.{}.attn_norm.weight",
    r"model\.layers\.(\d+)\.self_attn\.q_proj\.weight$": "blk.{}.attn_q.weight",
    r"model\.layers\.(\d+)\.self_attn\.k_proj\.weight$": "blk.{}.attn_k.weight",
    r"model\.layers\.(\d+)\.self_attn\.v_proj\.weight$": "blk.{}.attn_v.weight",
    r"model\.layers\.(\d+)\.self_attn\.o_proj\.weight$": "blk.{}.attn_output.weight",
    r"model\.layers\.(\d+)\.post_attention_layernorm\.weight$": "blk.{}.ffn_norm.weight",
    r"model\.layers\.(\d+)\.mlp\.gate_proj\.weight$": "blk.{}.ffn_gate.weight",
    r"model\.layers\.(\d+)\.mlp\.up_proj\.weight$": "blk.{}.ffn_up.weight",
    r"model\.layers\.(\d+)\.mlp\.down_proj\.weight$": "blk.{}.ffn_down.weight",
}

# Qwen3 additionally carries per-head query/key RMSNorm weights.
_QWEN3_EXTRA_PATTERNS = {
    r"model\.layers\.(\d+)\.self_attn\.q_norm\.weight$": "blk.{}.attn_q_norm.weight",
    r"model\.layers\.(\d+)\.self_attn\.k_norm\.weight$": "blk.{}.attn_k_norm.weight",
}

# Qwen2 (and Qwen2.5) instead carry additive biases on the Q/K/V projections;
# llama.cpp's ``qwen2`` architecture requires these bias tensors.
_QWEN2_EXTRA_PATTERNS = {
    r"model\.layers\.(\d+)\.self_attn\.q_proj\.bias$": "blk.{}.attn_q.bias",
    r"model\.layers\.(\d+)\.self_attn\.k_proj\.bias$": "blk.{}.attn_k.bias",
    r"model\.layers\.(\d+)\.self_attn\.v_proj\.bias$": "blk.{}.attn_v.bias",
}


# Gemma4 names its norms differently from Llama (``post_attention_layernorm`` is a
# post-norm, ``pre_feedforward_layernorm`` the FFN pre-norm), adds the per-layer
# input embedding path, and stores the per-layer output scale as a buffer.
_GEMMA4_STATIC_MAP = {
    **_STATIC_MAP,
    "model.embed_tokens_per_layer.weight": "per_layer_token_embd.weight",
    "model.per_layer_model_projection.weight": "per_layer_model_proj.weight",
    "model.per_layer_projection_norm.weight": "per_layer_proj_norm.weight",
}

_GEMMA4_LAYER_PATTERNS = {
    r"model\.layers\.(\d+)\.input_layernorm\.weight$": "blk.{}.attn_norm.weight",
    r"model\.layers\.(\d+)\.self_attn\.q_proj\.weight$": "blk.{}.attn_q.weight",
    r"model\.layers\.(\d+)\.self_attn\.k_proj\.weight$": "blk.{}.attn_k.weight",
    r"model\.layers\.(\d+)\.self_attn\.v_proj\.weight$": "blk.{}.attn_v.weight",
    r"model\.layers\.(\d+)\.self_attn\.o_proj\.weight$": "blk.{}.attn_output.weight",
    r"model\.layers\.(\d+)\.self_attn\.q_norm\.weight$": "blk.{}.attn_q_norm.weight",
    r"model\.layers\.(\d+)\.self_attn\.k_norm\.weight$": "blk.{}.attn_k_norm.weight",
    r"model\.layers\.(\d+)\.post_attention_layernorm\.weight$": "blk.{}.post_attention_norm.weight",
    r"model\.layers\.(\d+)\.pre_feedforward_layernorm\.weight$": "blk.{}.ffn_norm.weight",
    r"model\.layers\.(\d+)\.post_feedforward_layernorm\.weight$": "blk.{}.post_ffw_norm.weight",
    r"model\.layers\.(\d+)\.mlp\.gate_proj\.weight$": "blk.{}.ffn_gate.weight",
    r"model\.layers\.(\d+)\.mlp\.up_proj\.weight$": "blk.{}.ffn_up.weight",
    r"model\.layers\.(\d+)\.mlp\.down_proj\.weight$": "blk.{}.ffn_down.weight",
    r"model\.layers\.(\d+)\.per_layer_input_gate\.weight$": "blk.{}.inp_gate.weight",
    r"model\.layers\.(\d+)\.per_layer_projection\.weight$": "blk.{}.proj.weight",
    r"model\.layers\.(\d+)\.post_per_layer_input_norm\.weight$": "blk.{}.post_norm.weight",
    r"model\.layers\.(\d+)\.layer_scalar$": "blk.{}.layer_output_scale.weight",
}

# LFM2 mixes gated short-convolution layers (``conv.*``) with grouped-query
# attention layers (``self_attn.*``); every layer has an operator pre-norm and
# a SwiGLU FFN. The final norm is ``embedding_norm``, which llama.cpp's
# ``lfm2`` loader reads as ``token_embd_norm``.
_LFM2_STATIC_MAP = {
    "model.embed_tokens.weight": "token_embd.weight",
    "model.embedding_norm.weight": "token_embd_norm.weight",
    "lm_head.weight": "output.weight",
}

_LFM2_LAYER_PATTERNS = {
    r"model\.layers\.(\d+)\.operator_norm\.weight$": "blk.{}.attn_norm.weight",
    r"model\.layers\.(\d+)\.ffn_norm\.weight$": "blk.{}.ffn_norm.weight",
    r"model\.layers\.(\d+)\.self_attn\.q_proj\.weight$": "blk.{}.attn_q.weight",
    r"model\.layers\.(\d+)\.self_attn\.k_proj\.weight$": "blk.{}.attn_k.weight",
    r"model\.layers\.(\d+)\.self_attn\.v_proj\.weight$": "blk.{}.attn_v.weight",
    r"model\.layers\.(\d+)\.self_attn\.out_proj\.weight$": "blk.{}.attn_output.weight",
    r"model\.layers\.(\d+)\.self_attn\.q_layernorm\.weight$": "blk.{}.attn_q_norm.weight",
    r"model\.layers\.(\d+)\.self_attn\.k_layernorm\.weight$": "blk.{}.attn_k_norm.weight",
    r"model\.layers\.(\d+)\.conv\.conv\.weight$": "blk.{}.shortconv.conv.weight",
    r"model\.layers\.(\d+)\.conv\.in_proj\.weight$": "blk.{}.shortconv.in_proj.weight",
    r"model\.layers\.(\d+)\.conv\.out_proj\.weight$": "blk.{}.shortconv.out_proj.weight",
    r"model\.layers\.(\d+)\.feed_forward\.w1\.weight$": "blk.{}.ffn_gate.weight",
    r"model\.layers\.(\d+)\.feed_forward\.w3\.weight$": "blk.{}.ffn_up.weight",
    r"model\.layers\.(\d+)\.feed_forward\.w2\.weight$": "blk.{}.ffn_down.weight",
}

# Qwen3.5 interleaves Gated DeltaNet linear-attention layers (``linear_attn.*``)
# with gated full-attention layers (``self_attn.*``). Its FFN pre-norm is
# ``post_attention_layernorm``, which llama.cpp's ``qwen35`` loader reads as
# ``post_attention_norm``. ``A_log`` and ``dt_bias`` are bare parameters;
# llama.cpp names them ``ssm_a`` (no suffix) and ``ssm_dt.bias``.
_QWEN35_LAYER_PATTERNS = {
    r"model\.layers\.(\d+)\.input_layernorm\.weight$": "blk.{}.attn_norm.weight",
    r"model\.layers\.(\d+)\.post_attention_layernorm\.weight$": "blk.{}.post_attention_norm.weight",
    r"model\.layers\.(\d+)\.self_attn\.q_proj\.weight$": "blk.{}.attn_q.weight",
    r"model\.layers\.(\d+)\.self_attn\.k_proj\.weight$": "blk.{}.attn_k.weight",
    r"model\.layers\.(\d+)\.self_attn\.v_proj\.weight$": "blk.{}.attn_v.weight",
    r"model\.layers\.(\d+)\.self_attn\.o_proj\.weight$": "blk.{}.attn_output.weight",
    r"model\.layers\.(\d+)\.self_attn\.q_norm\.weight$": "blk.{}.attn_q_norm.weight",
    r"model\.layers\.(\d+)\.self_attn\.k_norm\.weight$": "blk.{}.attn_k_norm.weight",
    r"model\.layers\.(\d+)\.linear_attn\.in_proj_qkv\.weight$": "blk.{}.attn_qkv.weight",
    r"model\.layers\.(\d+)\.linear_attn\.in_proj_z\.weight$": "blk.{}.attn_gate.weight",
    r"model\.layers\.(\d+)\.linear_attn\.in_proj_b\.weight$": "blk.{}.ssm_beta.weight",
    r"model\.layers\.(\d+)\.linear_attn\.in_proj_a\.weight$": "blk.{}.ssm_alpha.weight",
    r"model\.layers\.(\d+)\.linear_attn\.conv1d\.weight$": "blk.{}.ssm_conv1d.weight",
    r"model\.layers\.(\d+)\.linear_attn\.dt_bias$": "blk.{}.ssm_dt.bias",
    r"model\.layers\.(\d+)\.linear_attn\.A_log$": "blk.{}.ssm_a",
    r"model\.layers\.(\d+)\.linear_attn\.norm\.weight$": "blk.{}.ssm_norm.weight",
    r"model\.layers\.(\d+)\.linear_attn\.out_proj\.weight$": "blk.{}.ssm_out.weight",
    r"model\.layers\.(\d+)\.mlp\.gate_proj\.weight$": "blk.{}.ffn_gate.weight",
    r"model\.layers\.(\d+)\.mlp\.up_proj\.weight$": "blk.{}.ffn_up.weight",
    r"model\.layers\.(\d+)\.mlp\.down_proj\.weight$": "blk.{}.ffn_down.weight",
}

# Multimodal ``*ForConditionalGeneration`` models (Gemma4, Qwen2.5-VL, Qwen3-VL)
# nest the text decoder under this prefix, next to the vision (and audio)
# towers; the text-only ``*ForCausalLM`` models use plain ``model.``.
_MULTIMODAL_TEXT_PREFIX = "model.language_model."


def _build_name_map(
    layer_patterns: dict[str, str], static_map: dict[str, str] = _STATIC_MAP
) -> _NameMapT:
    compiled = [(re.compile(pattern), template) for pattern, template in layer_patterns.items()]

    def name_map(hf_name: str) -> str | None:
        if hf_name in static_map:
            return static_map[hf_name]
        for pattern, template in compiled:
            match = pattern.match(hf_name)
            if match:
                return template.format(*match.groups())
        return None

    return name_map


def _with_multimodal_text_layout(name_map: _NameMapT) -> _NameMapT:
    """Extend a text-decoder name map to the multimodal checkpoint layout.

    The returned map accepts both the text-only (``model.layers...``) and the
    multimodal (``model.language_model.layers...``) names. Vision and audio
    tower tensors don't match the text patterns and map to ``None``, so they
    are not exported.
    """

    def multimodal_name_map(hf_name: str) -> str | None:
        if hf_name.startswith(_MULTIMODAL_TEXT_PREFIX):
            hf_name = "model." + hf_name.removeprefix(_MULTIMODAL_TEXT_PREFIX)
        return name_map(hf_name)

    return multimodal_name_map


llama_name_map: _NameMapT = _build_name_map(_COMMON_LAYER_PATTERNS)
qwen3_name_map: _NameMapT = _build_name_map({**_COMMON_LAYER_PATTERNS, **_QWEN3_EXTRA_PATTERNS})
qwen2_name_map: _NameMapT = _build_name_map({**_COMMON_LAYER_PATTERNS, **_QWEN2_EXTRA_PATTERNS})
lfm2_name_map: _NameMapT = _build_name_map(_LFM2_LAYER_PATTERNS, _LFM2_STATIC_MAP)
qwen35_name_map: _NameMapT = _with_multimodal_text_layout(_build_name_map(_QWEN35_LAYER_PATTERNS))

# The Qwen2.5-VL and Qwen3-VL text decoders are Qwen2 and Qwen3 decoders.
qwen2vl_name_map: _NameMapT = _with_multimodal_text_layout(qwen2_name_map)
qwen3vl_name_map: _NameMapT = _with_multimodal_text_layout(qwen3_name_map)

gemma4_name_map: _NameMapT = _with_multimodal_text_layout(
    _build_name_map(_GEMMA4_LAYER_PATTERNS, _GEMMA4_STATIC_MAP)
)


# Qwen2.5-VL vision tower and merger, as llama.cpp's ``clip`` (mmproj) loader
# names them. The fused ``attn.qkv`` and the Conv3D patch embedding are split
# by the adapter's ``Split`` rules before renaming, into ``attn.{q,k,v}`` and
# ``patch_embed.proj.weight.{0,1}``. transformers 5 nests the tower under
# ``model.visual.``, older releases under ``visual.``; both are accepted.

_QWEN25VL_VISION_STATIC_MAP = {
    "visual.patch_embed.proj.weight.0": "v.patch_embd.weight",
    "visual.patch_embed.proj.weight.1": "v.patch_embd.weight.1",
    "visual.merger.ln_q.weight": "v.post_ln.weight",
    "visual.merger.mlp.0.weight": "mm.0.weight",
    "visual.merger.mlp.0.bias": "mm.0.bias",
    "visual.merger.mlp.2.weight": "mm.2.weight",
    "visual.merger.mlp.2.bias": "mm.2.bias",
}

_QWEN25VL_VISION_BLOCK_PATTERNS = {
    r"visual\.blocks\.(\d+)\.norm1\.weight$": "v.blk.{}.ln1.weight",
    r"visual\.blocks\.(\d+)\.norm2\.weight$": "v.blk.{}.ln2.weight",
    r"visual\.blocks\.(\d+)\.attn\.q\.(weight|bias)$": "v.blk.{}.attn_q.{}",
    r"visual\.blocks\.(\d+)\.attn\.k\.(weight|bias)$": "v.blk.{}.attn_k.{}",
    r"visual\.blocks\.(\d+)\.attn\.v\.(weight|bias)$": "v.blk.{}.attn_v.{}",
    r"visual\.blocks\.(\d+)\.attn\.proj\.(weight|bias)$": "v.blk.{}.attn_out.{}",
    r"visual\.blocks\.(\d+)\.mlp\.gate_proj\.(weight|bias)$": "v.blk.{}.ffn_gate.{}",
    r"visual\.blocks\.(\d+)\.mlp\.up_proj\.(weight|bias)$": "v.blk.{}.ffn_up.{}",
    r"visual\.blocks\.(\d+)\.mlp\.down_proj\.(weight|bias)$": "v.blk.{}.ffn_down.{}",
}

_qwen25vl_vision_blocks_name_map = _build_name_map(
    _QWEN25VL_VISION_BLOCK_PATTERNS, _QWEN25VL_VISION_STATIC_MAP
)


def qwen25vl_vision_name_map(hf_name: str) -> str | None:
    """Map a Qwen2.5-VL vision-tower tensor name to its llama.cpp mmproj name."""
    return _qwen25vl_vision_blocks_name_map(hf_name.removeprefix("model."))


# Qwen3-VL vision tower and merger, as llama.cpp's ``clip`` (mmproj) loader
# names them. Unlike Qwen2.5-VL, ``attn.qkv`` stays fused and the norms are
# LayerNorms with biases. The Conv3D patch embedding is split by the adapter's
# ``Split`` rule into ``patch_embed.proj.weight.{0,1}`` before renaming, and the
# deepstack mergers are renamed by the adapter, since their GGUF block index
# comes from the config.

_QWEN3VL_VISION_STATIC_MAP = {
    "visual.patch_embed.proj.weight.0": "v.patch_embd.weight",
    "visual.patch_embed.proj.weight.1": "v.patch_embd.weight.1",
    "visual.patch_embed.proj.bias": "v.patch_embd.bias",
    "visual.pos_embed.weight": "v.position_embd.weight",
    "visual.merger.norm.weight": "v.post_ln.weight",
    "visual.merger.norm.bias": "v.post_ln.bias",
    "visual.merger.linear_fc1.weight": "mm.0.weight",
    "visual.merger.linear_fc1.bias": "mm.0.bias",
    "visual.merger.linear_fc2.weight": "mm.2.weight",
    "visual.merger.linear_fc2.bias": "mm.2.bias",
}

_QWEN3VL_VISION_BLOCK_PATTERNS = {
    r"visual\.blocks\.(\d+)\.norm1\.(weight|bias)$": "v.blk.{}.ln1.{}",
    r"visual\.blocks\.(\d+)\.norm2\.(weight|bias)$": "v.blk.{}.ln2.{}",
    r"visual\.blocks\.(\d+)\.attn\.qkv\.(weight|bias)$": "v.blk.{}.attn_qkv.{}",
    r"visual\.blocks\.(\d+)\.attn\.proj\.(weight|bias)$": "v.blk.{}.attn_out.{}",
    r"visual\.blocks\.(\d+)\.mlp\.linear_fc1\.(weight|bias)$": "v.blk.{}.ffn_up.{}",
    r"visual\.blocks\.(\d+)\.mlp\.linear_fc2\.(weight|bias)$": "v.blk.{}.ffn_down.{}",
}

_qwen3vl_vision_blocks_name_map = _build_name_map(
    _QWEN3VL_VISION_BLOCK_PATTERNS, _QWEN3VL_VISION_STATIC_MAP
)


def qwen3vl_vision_name_map(hf_name: str) -> str | None:
    """Map a Qwen3-VL vision-tower tensor name to its llama.cpp mmproj name.

    The deepstack mergers (``visual.deepstack_merger_list.*``) map to ``None``:
    their names depend on ``vision_config.deepstack_visual_indexes``.
    """
    return _qwen3vl_vision_blocks_name_map(hf_name.removeprefix("model."))
