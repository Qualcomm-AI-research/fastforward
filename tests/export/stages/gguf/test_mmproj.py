# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear

"""Tests for the multimodal projector (``mmproj``) adapters and their source config."""

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from fastforward.exceptions import ExportError
from fastforward.export.stages.gguf import (
    QWEN3VL_MMPROJ_ADAPTER,
    QWEN25VL_MMPROJ_ADAPTER,
    ArchAdapter,
    ExtractedTensor,
    MmprojSourceConfig,
)
from fastforward.export.stages.gguf._mmproj import (
    _pin_clip_float_type,
    _qwen3vl_deepstack_indexes,
    _qwen3vl_image_size,
    _qwen25vl_window_attention_pattern,
)
from fastforward.export.stages.gguf._naming import (
    qwen3vl_vision_name_map,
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


def _qwen3vl_config(**vision_overrides: Any) -> SimpleNamespace:
    """A top-level Qwen3-VL-shaped config with a tiny vision tower."""
    vision_config = SimpleNamespace(
        depth=4,
        hidden_size=32,
        intermediate_size=64,
        num_heads=2,
        patch_size=16,
        temporal_patch_size=2,
        spatial_merge_size=2,
        num_position_embeddings=64,
        deepstack_visual_indexes=[1, 3],
    )
    for key, value in vision_overrides.items():
        setattr(vision_config, key, value)
    return SimpleNamespace(
        model_type="qwen3_vl",
        text_config=SimpleNamespace(hidden_size=64),
        vision_config=vision_config,
    )


def _qwen35_config(**vision_overrides: Any) -> SimpleNamespace:
    """A top-level Qwen3.5-shaped config: Qwen3-VL's vision tower without deepstack."""
    config = _qwen3vl_config(**{"deepstack_visual_indexes": [], **vision_overrides})
    config.model_type = "qwen3_5"
    return config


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
        config.preprocessor_config["image_mean"] = []  # pyrefly: ignore[unsupported-operation]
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
        (QWEN3VL_MMPROJ_ADAPTER, _qwen3vl_config()),
    ],
    ids=["qwen2.5-vl", "qwen3-vl"],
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


@pytest.mark.parametrize(
    ("hf_name", "expected"),
    [
        ("model.visual.patch_embed.proj.weight.0", "v.patch_embd.weight"),
        ("visual.patch_embed.proj.weight.1", "v.patch_embd.weight.1"),
        ("model.visual.patch_embed.proj.bias", "v.patch_embd.bias"),
        ("model.visual.pos_embed.weight", "v.position_embd.weight"),
        ("model.visual.blocks.3.norm1.bias", "v.blk.3.ln1.bias"),
        ("visual.blocks.0.norm2.weight", "v.blk.0.ln2.weight"),
        ("model.visual.blocks.1.attn.qkv.weight", "v.blk.1.attn_qkv.weight"),
        ("model.visual.blocks.1.attn.proj.bias", "v.blk.1.attn_out.bias"),
        ("model.visual.blocks.2.mlp.linear_fc1.weight", "v.blk.2.ffn_up.weight"),
        ("model.visual.blocks.2.mlp.linear_fc2.bias", "v.blk.2.ffn_down.bias"),
        ("model.visual.merger.norm.weight", "v.post_ln.weight"),
        ("model.visual.merger.linear_fc1.bias", "mm.0.bias"),
        ("model.visual.merger.linear_fc2.weight", "mm.2.weight"),
        ("model.visual.deepstack_merger_list.0.linear_fc1.weight", None),
        ("model.visual.patch_embed.proj.weight", None),
        ("model.language_model.layers.0.self_attn.q_proj.weight", None),
    ],
)
def test_qwen3vl_vision_name_map(hf_name: str, expected: str | None) -> None:
    # GIVEN/WHEN/THEN: vision-tower names map onto clip.cpp's names, with and
    # without transformers 5's `model.` prefix; QKV stays fused, while the
    # deepstack mergers, the unsplit patch embedding, and text names don't map.
    assert qwen3vl_vision_name_map(hf_name) == expected


def _qwen3vl_rule_config(**vision_overrides: Any) -> Any:
    return QWEN3VL_MMPROJ_ADAPTER.resolve_config(
        MmprojSourceConfig.from_hf(_qwen3vl_config(**vision_overrides), _PREPROCESSOR)
    )


def test_qwen3vl_mmproj_rules_name_deepstack_mergers_after_their_vision_block() -> None:
    # GIVEN: deepstack merger tensors, one quantized, whose mergers read vision
    # blocks 3 and 1, a fused QKV projection, a two-frame Conv3D patch
    # embedding, and a text-decoder tensor.
    fc1 = make_quantized_tensor("model.visual.deepstack_merger_list.0.linear_fc1.weight", 4, 32)
    norm = _float("model.visual.deepstack_merger_list.1.norm.bias", 4)
    fc2 = _float("visual.deepstack_merger_list.1.linear_fc2.weight", 2, 4)
    qkv = _float("model.visual.blocks.0.attn.qkv.weight", 6, 4)
    patch = _float("model.visual.patch_embed.proj.weight", 4, 3, 2, 2, 2)
    text = _float("model.language_model.norm.weight", 4)
    config = _qwen3vl_rule_config(deepstack_visual_indexes=[3, 1])

    # WHEN: applying the adapter's tensor rules.
    tensors = apply_tensor_rules(
        [fc1, norm, fc2, qkv, patch, text], QWEN3VL_MMPROJ_ADAPTER.tensor_rules, config
    )

    # THEN: merger j is named after the j-th deepstack block, keeps its kind,
    # QKV stays fused, the patch embedding is split into one Conv2D kernel per
    # frame, and the text decoder is dropped.
    by_name = {tensor.gguf_name: tensor for tensor in tensors}
    assert set(by_name) == {
        "v.deepstack.3.fc1.weight",
        "v.deepstack.1.norm.bias",
        "v.deepstack.1.fc2.weight",
        "v.blk.0.attn_qkv.weight",
        "v.patch_embd.weight",
        "v.patch_embd.weight.1",
    }
    assert by_name["v.deepstack.3.fc1.weight"].kind == "quantized"
    assert by_name["v.deepstack.3.fc1.weight"].int_codes is fc1.int_codes
    assert by_name["v.blk.0.attn_qkv.weight"].float_data is qkv.float_data
    assert patch.float_data is not None
    for frame, name in enumerate(("v.patch_embd.weight", "v.patch_embd.weight.1")):
        torch.testing.assert_close(by_name[name].float_data, patch.float_data[:, :, frame])


def test_qwen3vl_mmproj_rules_reject_merger_without_vision_block() -> None:
    # GIVEN: a second deepstack merger, but only one deepstack block.
    merger = _float("model.visual.deepstack_merger_list.1.norm.weight", 4)
    config = _qwen3vl_rule_config(deepstack_visual_indexes=[1])

    # WHEN/THEN: applying the adapter's tensor rules raises instead of
    # writing a merger clip.cpp would not load.
    with pytest.raises(ExportError, match="lists 1 merger"):
        apply_tensor_rules([merger], QWEN3VL_MMPROJ_ADAPTER.tensor_rules, config)


@pytest.mark.parametrize(
    ("num_position_embeddings", "patch_size", "expected"),
    [(2304, 16, 768), (64, 16, 128), (1, 14, 14)],
)
def test_qwen3vl_image_size(num_position_embeddings: int, patch_size: int, expected: int) -> None:
    # GIVEN/WHEN/THEN: the image size is the side of the square position-
    # embedding grid in pixels.
    vision_config = SimpleNamespace(
        num_position_embeddings=num_position_embeddings, patch_size=patch_size
    )
    assert _qwen3vl_image_size(vision_config, "Qwen3-VL") == expected


@pytest.mark.parametrize(
    ("indexes", "expected"),
    [([5, 11, 17], [5, 11, 17]), ((3, 0), [3, 0]), ([], []), (None, [])],
)
def test_qwen3vl_deepstack_indexes(indexes: Any, expected: list[int]) -> None:
    # GIVEN/WHEN/THEN: deepstack blocks within the tower are kept in merger order.
    vision_config = SimpleNamespace(depth=24, deepstack_visual_indexes=indexes)
    assert _qwen3vl_deepstack_indexes(vision_config, "Qwen3-VL") == expected


def test_qwen3vl_mmproj_metadata() -> None:
    # GIVEN: a Qwen3-VL source config without an image size.
    config = MmprojSourceConfig.from_hf(_qwen3vl_config(), _PREPROCESSOR)

    # WHEN: writing the mmproj metadata.
    metadata = _write_metadata(config, QWEN3VL_MMPROJ_ADAPTER)

    # THEN: the clip keys describe the vision tower, its merger, and which
    # blocks feed a deepstack merger; the image size covers the 8x8 grid of
    # position embeddings.
    expected = {
        "general.type": "mmproj",
        "clip.has_vision_encoder": True,
        "clip.projector_type": "qwen3vl_merger",
        "clip.use_gelu": True,
        "clip.vision.projection_dim": 64,
        "clip.vision.image_size": 128,
        "clip.vision.patch_size": 16,
        "clip.vision.embedding_length": 32,
        "clip.vision.feed_forward_length": 64,
        "clip.vision.block_count": 4,
        "clip.vision.attention.head_count": 2,
        "clip.vision.spatial_merge_size": 2,
        "clip.vision.image_mean": [0.5, 0.25, 0.125],
        "clip.vision.image_std": [1.0, 2.0, 3.0],
        "clip.vision.is_deepstack_layers": [False, True, False, True],
    }
    assert {key: metadata.get(key) for key in expected} == expected
    assert metadata["clip.vision.attention.layer_norm_epsilon"] == pytest.approx(1e-6)
    assert "clip.use_silu" not in metadata
    assert not any(key.startswith("tokenizer.") for key in metadata)


def test_qwen3vl_mmproj_metadata_prefers_configured_image_size() -> None:
    # GIVEN: a Qwen3-VL config that sets an image size and whose position
    # embeddings don't form a square grid.
    config = MmprojSourceConfig.from_hf(
        _qwen3vl_config(image_size=224, num_position_embeddings=60), _PREPROCESSOR
    )

    # WHEN: writing the mmproj metadata.
    metadata = _write_metadata(config, QWEN3VL_MMPROJ_ADAPTER)

    # THEN: the configured image size is written and the grid isn't checked.
    assert metadata["clip.vision.image_size"] == 224


@pytest.mark.parametrize("has_deepstack_field", [True, False], ids=["empty", "missing"])
def test_qwen3vl_mmproj_metadata_for_qwen35(has_deepstack_field: bool) -> None:
    # GIVEN: a Qwen3.5 source config, whose vision tower has no deepstack
    # mergers: checkpoints set deepstack_visual_indexes to [], transformers'
    # default config omits it.
    model_config = _qwen35_config()
    if not has_deepstack_field:
        del model_config.vision_config.deepstack_visual_indexes
    config = MmprojSourceConfig.from_hf(model_config, _PREPROCESSOR)

    # WHEN: writing the mmproj metadata with the Qwen3-VL adapter.
    metadata = _write_metadata(config, QWEN3VL_MMPROJ_ADAPTER)

    # THEN: the header is Qwen3-VL's, with no block marked as a deepstack
    # layer; llama.cpp's converter writes the all-False list too.
    assert metadata["clip.projector_type"] == "qwen3vl_merger"
    assert metadata["clip.vision.block_count"] == 4
    assert metadata["clip.vision.image_size"] == 128
    assert metadata["clip.vision.is_deepstack_layers"] == [False] * 4


@pytest.mark.parametrize(
    ("model_config", "match"),
    [
        (_qwen25vl_config(), "model_type 'qwen3_vl' or 'qwen3_5', got 'qwen2_5_vl'"),
        (_qwen3vl_config(temporal_patch_size=1), "temporal_patch_size 2"),
        (_qwen3vl_config(spatial_merge_size=4), "spatial_merge_size 2, got 4"),
        (_qwen3vl_config(num_position_embeddings=60), "square grid"),
        (_qwen35_config(num_position_embeddings=60), "Qwen3.5 mmproj export requires"),
        (_qwen3vl_config(num_position_embeddings=0), "non-empty square grid"),
        (_qwen3vl_config(num_position_embeddings=-4), "non-empty square grid"),
        (_qwen3vl_config(num_position_embeddings=None), r"\['num_position_embeddings'\]"),
        (_qwen3vl_config(deepstack_visual_indexes=[1, 4]), "distinct vision blocks 0 to 3"),
        (_qwen3vl_config(deepstack_visual_indexes=[-1]), "distinct vision blocks 0 to 3"),
        (_qwen3vl_config(deepstack_visual_indexes=[1, 1]), "distinct vision blocks 0 to 3"),
    ],
    ids=[
        "qwen2.5-vl",
        "single-frame",
        "spatial-merge-4",
        "non-square-grid",
        "qwen3.5-non-square-grid",
        "empty-grid",
        "negative-grid",
        "no-position-embeddings",
        "deepstack-past-tower",
        "negative-deepstack",
        "repeated-deepstack",
    ],
)
def test_qwen3vl_mmproj_metadata_rejects_unsupported_config(model_config: Any, match: str) -> None:
    # GIVEN: a config llama.cpp's Qwen3-VL loader does not support, or that
    # lacks a required field.
    config = MmprojSourceConfig.from_hf(model_config, _PREPROCESSOR)

    # WHEN/THEN: writing the metadata raises.
    with pytest.raises(ExportError, match=match):
        _write_metadata(config, QWEN3VL_MMPROJ_ADAPTER)
