# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear

"""Tests for the multimodal projector (``mmproj``) adapters and their source config."""

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from fastforward.exceptions import ExportError
from fastforward.export.stages.gguf import (
    QWEN25VL_MMPROJ_ADAPTER,
    ArchAdapter,
    ExtractedTensor,
    MmprojSourceConfig,
)
from fastforward.export.stages.gguf._mmproj import (
    _pin_clip_float_type,
    _qwen25vl_window_attention_pattern,
)
from fastforward.export.stages.gguf._naming import (
    qwen25vl_vision_name_map,
)
from fastforward.export.stages.gguf.rules import apply_tensor_rules
from gguf import GGUFWriter
from tests.export.stages.gguf.conftest import make_quantized_tensor

_PREPROCESSOR = {"image_mean": [0.5, 0.25, 0.125], "image_std": [1, 2, 3]}


def _qwen25vl_config(**vision_overrides: Any) -> SimpleNamespace:
    """A top-level Qwen2.5-VL-shaped config with a tiny vision tower."""
    vision_config = SimpleNamespace(
        depth=2,
        hidden_size=32,
        intermediate_size=64,
        num_heads=2,
        patch_size=14,
        temporal_patch_size=2,
        fullatt_block_indexes=[1],
    )
    for key, value in vision_overrides.items():
        setattr(vision_config, key, value)
    return SimpleNamespace(
        model_type="qwen2_5_vl",
        text_config=SimpleNamespace(hidden_size=64),
        vision_config=vision_config,
    )


def _write_metadata(config: Any, adapter: ArchAdapter = QWEN25VL_MMPROJ_ADAPTER) -> dict[str, Any]:
    writer = GGUFWriter(None, arch=adapter.gguf_arch)
    adapter.write_metadata(writer, adapter.resolve_config(config))
    return {key: value.value for key, value in writer.kv_data[0].items()}


@pytest.mark.parametrize(
    ("gguf_name", "ndim", "float_type", "expected"),
    [
        ("v.blk.0.attn_q.bias", 1, "F16", "F32"),
        ("v.blk.0.ln1.weight", 1, "BF16", "F32"),
        ("v.blk.0.attn_q_norm.weight", 2, "F16", "F32"),
        ("v.position_embd.weight", 2, "F16", "F32"),
        ("v.patch_embd.weight", 4, "F16", "F16"),
        ("v.patch_embd.weight.1", 4, "F16", "F16"),
        ("v.patch_embd.weight", 4, "BF16", "F32"),
        ("v.patch_embd.weight", 4, "F32", "F32"),
        ("v.blk.0.attn_q.weight", 2, "F16", None),
        ("mm.0.weight", 2, "BF16", None),
    ],
)
def test_pin_clip_float_type_matches_llama_cpp_converter(
    gguf_name: str, ndim: int, float_type: str, expected: str | None
) -> None:
    # GIVEN: a tensor of an mmproj file and the export's default float type.
    # WHEN: asking which type clip.cpp requires for it.
    pinned = _pin_clip_float_type(gguf_name, ndim, float_type)

    # THEN: 1-D tensors, norms, and position embeddings are F32, patch
    # embeddings are F16 only in F16 files, and other tensors are not pinned.
    assert pinned == expected


@pytest.mark.parametrize(
    ("indexes", "depth", "expected"),
    [([7, 15, 23, 31], 32, 8), ([1], 2, 2), ((3, 7), 8, 4), ([0, 1], 2, 1)],
)
def test_qwen25vl_window_attention_pattern(indexes: Any, depth: int, expected: int) -> None:
    # GIVEN/WHEN/THEN: full-attention blocks at every n-th block through the
    # last one map onto llama.cpp's every-n-th-block pattern.
    assert _qwen25vl_window_attention_pattern(indexes, depth) == expected


@pytest.mark.parametrize(
    ("indexes", "match"),
    [
        (None, "requires vision_config.fullatt_block_indexes"),
        ([], "requires vision_config.fullatt_block_indexes"),
        ([7, 15, 24], r"got \[7, 15, 24\] \(n = 8 needs \[7, 15, 23, 31\]\)"),
        ([3, 11], r"got \[3, 11\] \(n = 4 needs \[3, 7, 11, 15, 19, 23, 27, 31\]\)"),
        ([7, 15], r"got \[7, 15\] \(n = 8 needs \[7, 15, 23, 31\]\)"),
        ([0], r"got \[0\] \(n = 1 needs \[0, 1, 2,"),
        ([-1], r"through all 32 blocks, got \[-1\]$"),
    ],
)
def test_qwen25vl_window_attention_pattern_rejects_unrepresentable(
    indexes: Any, match: str
) -> None:
    # GIVEN: full-attention blocks of a 32-block vision tower that llama.cpp
    # cannot express, including patterns that stop early or start at block 0.
    # WHEN/THEN: deriving the pattern raises.
    with pytest.raises(ExportError, match=match):
        _qwen25vl_window_attention_pattern(indexes, 32)


class _ImageProcessor:
    def to_dict(self) -> dict[str, Any]:
        return dict(_PREPROCESSOR)


@pytest.mark.parametrize(
    "processor",
    [
        _PREPROCESSOR,
        _ImageProcessor(),
        SimpleNamespace(image_processor=_ImageProcessor()),
        {"processor_class": "Qwen2_5_VLProcessor", "image_processor": _PREPROCESSOR},
    ],
    ids=["mapping", "image-processor", "processor", "nested-mapping"],
)
def test_mmproj_source_config_reads_preprocessing_parameters(processor: Any) -> None:
    # GIVEN: a multimodal config and a processor in any of the accepted forms.
    model_config = _qwen25vl_config()

    # WHEN: building the source config.
    config = MmprojSourceConfig.from_hf(model_config, processor)

    # THEN: the preprocessing parameters are flat, read-only, and the encoder
    # and text configs are reachable.
    assert config.preprocessor_config["image_mean"] == _PREPROCESSOR["image_mean"]
    assert config.preprocessor_config["image_std"] == _PREPROCESSOR["image_std"]
    with pytest.raises(TypeError):
        config.preprocessor_config["image_mean"] = []  # type: ignore[index]
    assert config.vision_config is model_config.vision_config
    assert config.audio_config is None
    assert config.text_config.hidden_size == 64


def test_mmproj_source_config_rejects_config_without_encoders() -> None:
    # GIVEN: a text-only config, as when passing model.config.text_config.
    text_config = SimpleNamespace(hidden_size=64)

    # WHEN/THEN: building the source config raises.
    with pytest.raises(ExportError, match="top-level model config"):
        MmprojSourceConfig.from_hf(text_config, _PREPROCESSOR)


def test_mmproj_source_config_rejects_unknown_processor() -> None:
    # GIVEN/WHEN/THEN: a processor that is neither a mapping nor a processor raises.
    with pytest.raises(ExportError, match="got int"):
        MmprojSourceConfig.from_hf(_qwen25vl_config(), 0)


@pytest.mark.parametrize(
    ("adapter", "model_config"),
    [
        (QWEN25VL_MMPROJ_ADAPTER, _qwen25vl_config()),
    ],
    ids=["qwen2.5-vl"],
)
def test_mmproj_adapter_rejects_raw_model_config(adapter: ArchAdapter, model_config: Any) -> None:
    # GIVEN/WHEN/THEN: the adapter rejects model.config without the processor.
    with pytest.raises(ExportError, match=r"MmprojSourceConfig\.from_hf"):
        adapter.resolve_config(model_config)


@pytest.mark.parametrize(
    ("hf_name", "expected"),
    [
        ("model.visual.patch_embed.proj.weight.0", "v.patch_embd.weight"),
        ("visual.patch_embed.proj.weight.1", "v.patch_embd.weight.1"),
        ("model.visual.blocks.3.norm1.weight", "v.blk.3.ln1.weight"),
        ("visual.blocks.0.norm2.weight", "v.blk.0.ln2.weight"),
        ("model.visual.blocks.1.attn.k.bias", "v.blk.1.attn_k.bias"),
        ("model.visual.blocks.1.attn.proj.weight", "v.blk.1.attn_out.weight"),
        ("model.visual.blocks.2.mlp.gate_proj.bias", "v.blk.2.ffn_gate.bias"),
        ("model.visual.blocks.2.mlp.down_proj.weight", "v.blk.2.ffn_down.weight"),
        ("model.visual.merger.ln_q.weight", "v.post_ln.weight"),
        ("model.visual.merger.mlp.2.bias", "mm.2.bias"),
        ("model.visual.blocks.1.attn.qkv.weight", None),
        ("model.visual.patch_embed.proj.weight", None),
        ("model.language_model.layers.0.self_attn.q_proj.weight", None),
        ("lm_head.weight", None),
    ],
)
def test_qwen25vl_vision_name_map(hf_name: str, expected: str | None) -> None:
    # GIVEN/WHEN/THEN: split vision-tower names map onto clip.cpp's names, with
    # and without transformers 5's `model.` prefix; unsplit and text names don't.
    assert qwen25vl_vision_name_map(hf_name) == expected


def _float(hf_name: str, *shape: int) -> ExtractedTensor:
    data = torch.arange(torch.Size(shape).numel(), dtype=torch.float32).reshape(shape)
    return ExtractedTensor(hf_name=hf_name, kind="float", rows=shape[0], float_data=data)


def test_qwen25vl_mmproj_rules_split_qkv_and_patch_embedding() -> None:
    # GIVEN: a fused QKV projection, a two-frame Conv3D patch embedding, and a
    # text-decoder tensor.
    qkv = _float("model.visual.blocks.0.attn.qkv.weight", 6, 4)
    patch = _float("model.visual.patch_embed.proj.weight", 4, 3, 2, 2, 2)
    text = _float("model.language_model.norm.weight", 4)
    config = QWEN25VL_MMPROJ_ADAPTER.resolve_config(
        MmprojSourceConfig.from_hf(_qwen25vl_config(), _PREPROCESSOR)
    )

    # WHEN: applying the adapter's tensor rules.
    tensors = apply_tensor_rules([qkv, patch, text], QWEN25VL_MMPROJ_ADAPTER.tensor_rules, config)

    # THEN: QKV is split into Q, K, and V, the patch embedding into one Conv2D
    # kernel per frame, and the text decoder is dropped.
    by_name = {tensor.gguf_name: tensor.float_data for tensor in tensors}
    assert set(by_name) == {
        "v.blk.0.attn_q.weight",
        "v.blk.0.attn_k.weight",
        "v.blk.0.attn_v.weight",
        "v.patch_embd.weight",
        "v.patch_embd.weight.1",
    }
    assert qkv.float_data is not None and patch.float_data is not None
    torch.testing.assert_close(by_name["v.blk.0.attn_k.weight"], qkv.float_data[2:4])
    torch.testing.assert_close(by_name["v.patch_embd.weight"], patch.float_data[:, :, 0])
    torch.testing.assert_close(by_name["v.patch_embd.weight.1"], patch.float_data[:, :, 1])


def test_qwen25vl_mmproj_rules_keep_quantized_vision_weights() -> None:
    # GIVEN: a quantized fused QKV projection and a quantized MLP weight.
    qkv = make_quantized_tensor("model.visual.blocks.0.attn.qkv.weight", 6, 32)
    up = make_quantized_tensor("model.visual.blocks.0.mlp.up_proj.weight", 4, 32)
    config = QWEN25VL_MMPROJ_ADAPTER.resolve_config(
        MmprojSourceConfig.from_hf(_qwen25vl_config(), _PREPROCESSOR)
    )

    # WHEN: applying the adapter's tensor rules.
    tensors = apply_tensor_rules([qkv, up], QWEN25VL_MMPROJ_ADAPTER.tensor_rules, config)

    # THEN: both stay quantized under clip.cpp's names, and QKV is split by
    # rows with each part keeping its own blocks.
    by_name = {tensor.gguf_name: tensor for tensor in tensors}
    assert set(by_name) == {
        "v.blk.0.attn_q.weight",
        "v.blk.0.attn_k.weight",
        "v.blk.0.attn_v.weight",
        "v.blk.0.ffn_up.weight",
    }
    assert {tensor.kind for tensor in tensors} == {"quantized"}
    assert qkv.int_codes is not None
    k_codes = by_name["v.blk.0.attn_k.weight"].int_codes
    assert k_codes is not None
    torch.testing.assert_close(k_codes, qkv.int_codes[2:4])


def test_qwen25vl_mmproj_metadata() -> None:
    # GIVEN: a Qwen2.5-VL source config.
    config = MmprojSourceConfig.from_hf(_qwen25vl_config(), _PREPROCESSOR)

    # WHEN: writing the mmproj metadata.
    metadata = _write_metadata(config)

    # THEN: the clip keys describe the vision tower and its merger.
    expected = {
        "general.type": "mmproj",
        "clip.has_vision_encoder": True,
        "clip.projector_type": "qwen2.5vl_merger",
        "clip.use_silu": True,
        "clip.vision.projection_dim": 64,
        "clip.vision.image_size": 560,
        "clip.vision.patch_size": 14,
        "clip.vision.embedding_length": 32,
        "clip.vision.feed_forward_length": 64,
        "clip.vision.block_count": 2,
        "clip.vision.attention.head_count": 2,
        "clip.vision.image_mean": [0.5, 0.25, 0.125],
        "clip.vision.image_std": [1.0, 2.0, 3.0],
        "clip.vision.n_wa_pattern": 2,
    }
    assert {key: metadata.get(key) for key in expected} == expected
    assert metadata["clip.vision.attention.layer_norm_epsilon"] == pytest.approx(1e-6)
    assert not any(key.startswith("tokenizer.") for key in metadata)


@pytest.mark.parametrize(
    ("model_config", "preprocessor", "match"),
    [
        (
            SimpleNamespace(model_type="qwen3_vl", vision_config=SimpleNamespace()),
            _PREPROCESSOR,
            "model_type 'qwen2_5_vl'",
        ),
        (_qwen25vl_config(temporal_patch_size=1), _PREPROCESSOR, "temporal_patch_size 2"),
        (_qwen25vl_config(), {"image_std": [1, 1, 1]}, "'image_mean'"),
        (_qwen25vl_config(patch_size=None), _PREPROCESSOR, r"\['patch_size'\]"),
    ],
    ids=["qwen3-vl", "single-frame", "no-image-mean", "no-patch-size"],
)
def test_qwen25vl_mmproj_metadata_rejects_unsupported_config(
    model_config: Any, preprocessor: Any, match: str
) -> None:
    # GIVEN: a config llama.cpp's Qwen2.5-VL loader does not support, or that
    # lacks a required field.
    config = MmprojSourceConfig.from_hf(model_config, preprocessor)

    # WHEN/THEN: writing the metadata raises.
    with pytest.raises(ExportError, match=match):
        _write_metadata(config)
