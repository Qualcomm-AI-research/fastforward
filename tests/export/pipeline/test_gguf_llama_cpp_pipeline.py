# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear

"""End-to-end test for the FastForward -> GGUF (llama.cpp) export pipeline.

Builds a tiny 2-layer Llama-shaped model, quantizes its linears with
FastForward, runs the pipeline, and reads the produced GGUF back with the
``gguf`` reader.
"""

import logging
import pathlib
import re

from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast, override

import fastforward as ff
import gguf
import pytest
import torch

from fastforward.export.pipeline import ExportRequest, GgufLlamaCppOptions, export_with_pipeline
from fastforward.export.stages.gguf import (
    GGUF_Q4_0,
    LFM2_ADAPTER,
    LLAMA_ADAPTER,
    QWEN3VL_MMPROJ_ADAPTER,
    QWEN25VL_MMPROJ_ADAPTER,
    QWEN35_ADAPTER,
    ArchAdapter,
    MmprojSourceConfig,
    Rename,
)
from fastforward.nn.linear import QuantizedLinear

_PER_BLOCK = ff.granularity.PerBlock(block_dims=1, block_sizes=32, per_channel_dims=0)


class _Attention(torch.nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.q_proj = torch.nn.Linear(hidden, hidden, bias=False)
        self.k_proj = torch.nn.Linear(hidden, hidden, bias=False)
        self.v_proj = torch.nn.Linear(hidden, hidden, bias=False)
        self.o_proj = torch.nn.Linear(hidden, hidden, bias=False)


class _Mlp(torch.nn.Module):
    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.gate_proj = torch.nn.Linear(hidden, inter, bias=False)
        self.up_proj = torch.nn.Linear(hidden, inter, bias=False)
        self.down_proj = torch.nn.Linear(inter, hidden, bias=False)


class _Layer(torch.nn.Module):
    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.input_layernorm = torch.nn.LayerNorm(hidden)
        self.self_attn = _Attention(hidden)
        self.post_attention_layernorm = torch.nn.LayerNorm(hidden)
        self.mlp = _Mlp(hidden, inter)


class _Inner(torch.nn.Module):
    def __init__(self, vocab: int, hidden: int, inter: int, n_layers: int) -> None:
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(vocab, hidden)
        self.layers = torch.nn.ModuleList([_Layer(hidden, inter) for _ in range(n_layers)])
        self.norm = torch.nn.LayerNorm(hidden)


class _TinyLlama(ff.nn.QuantizedModule):
    def __init__(self, vocab: int, hidden: int, inter: int, n_layers: int) -> None:
        super().__init__()
        self.model = _Inner(vocab, hidden, inter, n_layers)
        self.lm_head = torch.nn.Linear(hidden, vocab, bias=False)

    @override
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            layer = cast(_Layer, layer)
            residual = hidden
            hidden = layer.input_layernorm(hidden)
            attn = layer.self_attn.o_proj(layer.self_attn.v_proj(hidden))
            hidden = residual + attn
            residual = hidden
            hidden = layer.post_attention_layernorm(hidden)
            hidden = layer.mlp.down_proj(layer.mlp.up_proj(hidden))
            hidden = residual + hidden
        hidden = self.model.norm(hidden)
        return cast(torch.Tensor, self.lm_head(hidden))


def _quantize_linears(
    model: torch.nn.Module, query: str = "**/layers/**/[cls:ff.nn.QuantizedLinear]"
) -> None:
    for module in model.modules():
        for child_name, child in list(module.named_children()):
            if type(child) is torch.nn.Linear:
                child.__class__ = QuantizedLinear
                cast(QuantizedLinear, child).__init_quantization__()
    targets = ff.mpath.query(query)
    weight_quantizers = ff.find_quantizers(model, targets / "[quantizer:parameter/weight]")
    weight_quantizers.initialize(
        ff.nn.LinearQuantizer, num_bits=4, granularity=_PER_BLOCK, symmetric=True
    )
    with ff.estimate_ranges(model, ff.range_setting.running_minmax), torch.no_grad():
        for module in model.modules():
            quantizer = getattr(module, "weight_quantizer", None)
            if isinstance(quantizer, ff.nn.LinearQuantizer):
                quantizer(module.weight)


@pytest.mark.slow
def test_gguf_llama_cpp_pipeline_writes_readable_file(
    tmp_path: pathlib.Path, _seed_prngs: int
) -> None:
    # GIVEN: a tiny 2-layer Llama-shaped model with FF-quantized linears.
    vocab, hidden, inter, n_layers = 64, 32, 64, 2
    model = _TinyLlama(vocab, hidden, inter, n_layers)
    _quantize_linears(model)
    model.eval()

    config = SimpleNamespace(
        max_position_embeddings=128,
        hidden_size=hidden,
        num_hidden_layers=n_layers,
        intermediate_size=inter,
        num_attention_heads=4,
        num_key_value_heads=4,
        rope_theta=10000.0,
        rms_norm_eps=1e-5,
        vocab_size=vocab,
        tie_word_embeddings=False,
        rope_scaling=None,
    )
    sample_inputs: list[tuple[tuple[Any, ...], dict[str, Any]]] = [
        ((torch.randint(0, vocab, (1, 8)),), {})
    ]

    # WHEN: exporting through the registered gguf/llama_cpp pipeline.
    options = GgufLlamaCppOptions(
        arch_adapter=LLAMA_ADAPTER, quant_format=GGUF_Q4_0, model_config=config
    )
    artifacts = export_with_pipeline(
        ExportRequest(
            model=model,
            sample_inputs=sample_inputs,
            output_dir=tmp_path,
            model_name="tiny-llama",
            target="gguf",
            format="llama_cpp",
            options=options.to_context(),
        )
    )

    # THEN: the pipeline reports the written path and the file exists.
    output_path = artifacts.stage_outputs["write_gguf"]
    assert output_path == tmp_path / "tiny-llama.gguf"
    assert output_path.exists()

    # THEN: the GGUF reader can parse it, sees the llama architecture, and the
    # attention/MLP projections are stored as Q4_0 block tensors.
    reader = gguf.GGUFReader(str(output_path))
    arch_field = reader.get_field("general.architecture")
    assert arch_field is not None

    tensor_names = {tensor.name for tensor in reader.tensors}
    assert "blk.0.attn_q.weight" in tensor_names
    assert "blk.1.ffn_down.weight" in tensor_names
    assert "token_embd.weight" in tensor_names

    q_tensor = next(t for t in reader.tensors if t.name == "blk.0.attn_q.weight")
    assert q_tensor.tensor_type == gguf.GGMLQuantizationType.Q4_0


@pytest.mark.slow
def test_gguf_pipeline_skips_tied_lm_head(tmp_path: pathlib.Path, _seed_prngs: int) -> None:
    # GIVEN: a tiny Llama model with tie_word_embeddings=True.
    vocab, hidden, inter, n_layers = 64, 32, 64, 2
    model = _TinyLlama(vocab, hidden, inter, n_layers)
    _quantize_linears(model)
    model.eval()

    config = SimpleNamespace(
        max_position_embeddings=128,
        hidden_size=hidden,
        num_hidden_layers=n_layers,
        intermediate_size=inter,
        num_attention_heads=4,
        num_key_value_heads=4,
        rope_theta=10000.0,
        rms_norm_eps=1e-5,
        vocab_size=vocab,
        tie_word_embeddings=True,
        rope_scaling=None,
    )
    sample_inputs: list[tuple[tuple[Any, ...], dict[str, Any]]] = [
        ((torch.randint(0, vocab, (1, 8)),), {})
    ]

    # WHEN: exporting with tied embeddings.
    options = GgufLlamaCppOptions(
        arch_adapter=LLAMA_ADAPTER, quant_format=GGUF_Q4_0, model_config=config
    )
    artifacts = export_with_pipeline(
        ExportRequest(
            model=model,
            sample_inputs=sample_inputs,
            output_dir=tmp_path,
            model_name="tiny-llama-tied",
            target="gguf",
            format="llama_cpp",
            options=options.to_context(),
        )
    )

    # THEN: the output GGUF does not contain "output.weight" (the lm_head mapping),
    # because the DROP_TIED_LM_HEAD rule drops it when tie_word_embeddings=True.
    output_path = artifacts.stage_outputs["write_gguf"]
    reader = gguf.GGUFReader(str(output_path))
    tensor_names = {tensor.name for tensor in reader.tensors}
    assert "output.weight" not in tensor_names
    assert "token_embd.weight" in tensor_names


def _layer_scalar_name_map(hf_name: str) -> str | None:
    match = re.fullmatch(r"model\.layers\.(\d+)\.layer_scalar", hf_name)
    return f"blk.{match.group(1)}.layer_output_scale.weight" if match else None


@pytest.mark.slow
def test_gguf_pipeline_exports_claimed_buffers_from_bf16_model(
    tmp_path: pathlib.Path, _seed_prngs: int
) -> None:
    # GIVEN: a bf16 tiny Llama whose layers carry a persistent per-layer scalar
    # buffer, and an adapter that extends LLAMA_ADAPTER with a rename for it.
    vocab, hidden, inter, n_layers = 64, 32, 64, 2
    model = _TinyLlama(vocab, hidden, inter, n_layers)
    for layer_idx, layer in enumerate(model.model.layers):
        layer.register_buffer("layer_scalar", torch.full((1,), 0.5 + layer_idx))
    model.to(torch.bfloat16)
    _quantize_linears(model)
    model.eval()

    config = SimpleNamespace(
        max_position_embeddings=128,
        hidden_size=hidden,
        num_hidden_layers=n_layers,
        intermediate_size=inter,
        num_attention_heads=4,
        num_key_value_heads=4,
        rope_theta=10000.0,
        rms_norm_eps=1e-5,
        vocab_size=vocab,
        tie_word_embeddings=False,
        rope_scaling=None,
    )
    adapter = replace(
        LLAMA_ADAPTER,
        tensor_rules=(*LLAMA_ADAPTER.tensor_rules, Rename(_layer_scalar_name_map)),
    )

    # WHEN: exporting with the default F32 float type.
    options = GgufLlamaCppOptions(arch_adapter=adapter, quant_format=GGUF_Q4_0, model_config=config)
    artifacts = export_with_pipeline(
        ExportRequest(
            model=model,
            sample_inputs=[],
            output_dir=tmp_path,
            model_name="tiny-llama-buffers",
            target="gguf",
            format="llama_cpp",
            options=options.to_context(),
        )
    )

    # THEN: each layer's buffer is written as an F32 tensor under its GGUF name.
    reader = gguf.GGUFReader(str(artifacts.stage_outputs["write_gguf"]))
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    for layer_idx in range(n_layers):
        scale = tensors[f"blk.{layer_idx}.layer_output_scale.weight"]
        assert scale.tensor_type == gguf.GGMLQuantizationType.F32
        assert scale.data.tolist() == [0.5 + layer_idx]

    # THEN: bf16 pass-through parameters are widened to F32 at write time.
    embd = tensors["token_embd.weight"]
    assert embd.tensor_type == gguf.GGMLQuantizationType.F32
    torch.testing.assert_close(
        torch.from_numpy(embd.data.copy()), model.model.embed_tokens.weight.float()
    )


@pytest.mark.slow
def test_gguf_pipeline_writes_float_only_file_for_unquantized_model(
    tmp_path: pathlib.Path, _seed_prngs: int
) -> None:
    # GIVEN: a tiny Llama-shaped model with no FF quantizers, and an adapter
    # without a tokenizer_model (as a vision projector's would be).
    vocab, hidden, inter, n_layers = 64, 32, 64, 2
    model = _TinyLlama(vocab, hidden, inter, n_layers)
    model.eval()
    config = SimpleNamespace(
        max_position_embeddings=128,
        hidden_size=hidden,
        num_hidden_layers=n_layers,
        intermediate_size=inter,
        num_attention_heads=4,
        num_key_value_heads=4,
        rope_theta=10000.0,
        rms_norm_eps=1e-5,
        vocab_size=vocab,
        tie_word_embeddings=False,
        rope_scaling=None,
    )
    adapter = replace(LLAMA_ADAPTER, tokenizer_model=None, tokenizer_pre=None)

    # WHEN: exporting with F16 floats and no tokenizer.
    options = GgufLlamaCppOptions(arch_adapter=adapter, model_config=config, float_type="F16")
    artifacts = export_with_pipeline(
        ExportRequest(
            model=model,
            sample_inputs=[],
            output_dir=tmp_path,
            model_name="tiny-llama-float",
            target="gguf",
            format="llama_cpp",
            options=options.to_context(),
        )
    )

    # THEN: the file reads back with an F16 file type, every tensor F16, and no
    # tokenizer keys.
    reader = gguf.GGUFReader(str(artifacts.stage_outputs["write_gguf"]))
    file_type = reader.get_field("general.file_type")
    assert file_type is not None
    assert file_type.contents() == gguf.LlamaFileType.MOSTLY_F16
    assert {tensor.tensor_type for tensor in reader.tensors} == {gguf.GGMLQuantizationType.F16}
    assert "blk.0.attn_q.weight" in {tensor.name for tensor in reader.tensors}
    assert not any(key.startswith("tokenizer.") for key in reader.fields)


@pytest.mark.slow
@pytest.mark.parametrize("tie_word_embeddings", [True, False], ids=["tied", "untied"])
def test_gguf_pipeline_exports_lfm2_hybrid_model(
    tmp_path: pathlib.Path, _seed_prngs: int, tie_word_embeddings: bool
) -> None:
    # GIVEN: a tiny transformers LFM2 model with one short-conv and one attention
    # layer, whose linears are FF-quantized (the conv kernels stay float).
    transformers = pytest.importorskip("transformers")
    hidden, n_kv, l_cache = 64, 2, 3
    config = transformers.Lfm2Config(
        vocab_size=64,
        hidden_size=hidden,
        intermediate_size=192,
        block_multiple_of=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=n_kv,
        max_position_embeddings=128,
        layer_types=["conv", "full_attention"],
        conv_L_cache=l_cache,
        tie_word_embeddings=tie_word_embeddings,
    )
    model = transformers.Lfm2ForCausalLM(config)
    _quantize_linears(model)
    model.eval()
    n_ff = model.model.layers[0].feed_forward.w1.out_features

    # WHEN: exporting with F16 floats.
    options = GgufLlamaCppOptions(
        arch_adapter=LFM2_ADAPTER, quant_format=GGUF_Q4_0, model_config=config, float_type="F16"
    )
    artifacts = export_with_pipeline(
        ExportRequest(
            model=model,
            sample_inputs=[],
            output_dir=tmp_path,
            model_name="tiny-lfm2",
            target="gguf",
            format="llama_cpp",
            options=options.to_context(),
        )
    )

    # THEN: every tensor llama.cpp's lfm2 loader reads is present, and nothing else.
    reader = gguf.GGUFReader(str(artifacts.stage_outputs["write_gguf"]))
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    ffn = {"attn_norm", "ffn_norm", "ffn_gate", "ffn_up", "ffn_down"}
    conv = {"shortconv.conv", "shortconv.in_proj", "shortconv.out_proj"}
    attn = {"attn_q", "attn_k", "attn_v", "attn_output", "attn_q_norm", "attn_k_norm"}
    expected = {f"blk.0.{name}.weight" for name in ffn | conv}
    expected |= {f"blk.1.{name}.weight" for name in ffn | attn}
    expected |= {"token_embd.weight", "token_embd_norm.weight"}
    if not tie_word_embeddings:
        expected.add("output.weight")
    assert set(tensors) == expected

    # THEN: layer linears are Q4_0, norms and the conv kernel F32, the rest F16.
    assert tensors["blk.0.shortconv.in_proj.weight"].tensor_type == gguf.GGMLQuantizationType.Q4_0
    assert tensors["blk.1.attn_output.weight"].tensor_type == gguf.GGMLQuantizationType.Q4_0
    assert tensors["blk.1.attn_q_norm.weight"].tensor_type == gguf.GGMLQuantizationType.F32
    assert tensors["token_embd_norm.weight"].tensor_type == gguf.GGMLQuantizationType.F32
    assert tensors["token_embd.weight"].tensor_type == gguf.GGMLQuantizationType.F16
    conv_kernel = tensors["blk.0.shortconv.conv.weight"]
    assert conv_kernel.tensor_type == gguf.GGMLQuantizationType.F32
    assert list(conv_kernel.shape) == [l_cache, hidden]
    torch.testing.assert_close(
        torch.from_numpy(conv_kernel.data.copy()),
        model.model.layers[0].conv.conv.weight.detach().squeeze(1),
    )

    # THEN: the header marks the conv layer with zero KV heads and carries the
    # FFN width of the actual weights.
    def field(key: str) -> Any:
        value = reader.get_field(key)
        assert value is not None
        return value.contents()

    assert field("lfm2.attention.head_count_kv") == [0, n_kv]
    assert field("lfm2.shortconv.l_cache") == l_cache
    assert field("lfm2.feed_forward_length") == n_ff


@pytest.mark.slow
def test_gguf_pipeline_exports_quantized_qwen35_hybrid_model(
    tmp_path: pathlib.Path, _seed_prngs: int, caplog: pytest.LogCaptureFixture
) -> None:
    # Local end-to-end check against real HF tensor names. transformers is not
    # part of the CI `test` dependency group, so this skips in CI; the adapter
    # logic is unit-tested in tests/export/stages/gguf/test_arch.py.
    transformers = pytest.importorskip("transformers")

    # GIVEN: a tiny Qwen3.5 VLM with two linear-attention layers (with more
    # value than key heads, so the value heads get reordered) and one
    # full-attention layer, whose decoder linears are FF-quantized to 4 bits.
    config = transformers.Qwen3_5Config(
        text_config={
            "vocab_size": 64,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "linear_conv_kernel_dim": 4,
            "full_attention_interval": 3,
            "max_position_embeddings": 128,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 1e7,
                "partial_rotary_factor": 0.25,
                "mrope_section": [2, 1, 1],
                "mrope_interleaved": True,
            },
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "num_heads": 2,
            "intermediate_size": 64,
            "out_hidden_size": 64,
        },
        tie_word_embeddings=False,
    )
    model = transformers.Qwen3_5ForConditionalGeneration(config)
    _quantize_linears(model)
    model.eval()

    # WHEN: exporting with F16 floats.
    options = GgufLlamaCppOptions(
        arch_adapter=QWEN35_ADAPTER, quant_format=GGUF_Q4_0, model_config=config, float_type="F16"
    )
    with caplog.at_level(logging.WARNING, logger="fastforward.export.stages.gguf"):
        artifacts = export_with_pipeline(
            ExportRequest(
                model=model,
                sample_inputs=[],
                output_dir=tmp_path,
                model_name="tiny-qwen35",
                target="gguf",
                format="llama_cpp",
                options=options.to_context(),
            )
        )
    reader = gguf.GGUFReader(str(artifacts.stage_outputs["write_gguf"]))

    # THEN: exactly the tensors llama.cpp's qwen35 loader reads are written (no
    # vision tower).
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    common = {"attn_norm", "post_attention_norm", "ffn_gate", "ffn_up", "ffn_down"}
    linear_attn = {"attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha", "ssm_conv1d", "ssm_norm"}
    linear_attn |= {"ssm_out"}
    full_attn = {"attn_q", "attn_k", "attn_v", "attn_output", "attn_q_norm", "attn_k_norm"}
    assert set(tensors) == {
        *(f"blk.{i}.{name}.weight" for i in (0, 1) for name in common | linear_attn),
        *(f"blk.{i}.{name}" for i in (0, 1) for name in ("ssm_a", "ssm_dt.bias")),
        *(f"blk.2.{name}.weight" for name in common | full_attn),
        "token_embd.weight",
        "output_norm.weight",
        "output.weight",
    }

    # THEN: every decoder linear is Q4_0, while 1-D tensors and the conv kernel
    # are F32 and the embeddings F16.
    for name, tensor in tensors.items():
        if name in {"token_embd.weight", "output.weight"}:
            expected_type = gguf.GGMLQuantizationType.F16
        elif len(tensor.shape) == 1 or name.endswith(".ssm_conv1d.weight"):
            expected_type = gguf.GGMLQuantizationType.F32
        else:
            expected_type = gguf.GGMLQuantizationType.Q4_0
        assert tensor.tensor_type == expected_type, name

    # THEN: the value heads are reordered from transformers' grouped order
    # (key head, value head per key) into llama.cpp's tiled order, both in the
    # float ssm_a and in the input columns of the quantized ssm_out.
    def tiled(data: torch.Tensor, dim: int, head_dim: int) -> torch.Tensor:
        grouped: torch.Tensor = data.unflatten(dim, (2, 2, head_dim))
        return grouped.transpose(dim, dim + 1).flatten(dim, dim + 2)

    deltanet = model.model.language_model.layers[0].linear_attn
    with torch.no_grad():
        ssm_a = -torch.exp(deltanet.A_log.float())
        out_proj = deltanet.out_proj.weight_quantizer(deltanet.out_proj.weight.float())
    torch.testing.assert_close(
        torch.from_numpy(tensors["blk.0.ssm_a"].data.copy()), tiled(ssm_a, 0, 1)
    )
    ssm_out = tensors["blk.0.ssm_out.weight"]
    torch.testing.assert_close(
        torch.from_numpy(gguf.quants.dequantize(ssm_out.data, ssm_out.tensor_type)),
        tiled(out_proj.dequantize(), 1, 32),
        rtol=1e-3,  # GGUF stores the Q4_0 scales as F16.
        atol=1e-6,
    )

    # THEN: the header is a qwen35 file with the config's layer pattern.
    fields = reader.fields
    assert fields["general.architecture"].contents() == "qwen35"
    assert fields["qwen35.full_attention_interval"].contents() == 3

    # THEN: neither the dropped vision tower nor any decoder tensor is
    # reported as unclaimed.
    assert not [
        record
        for record in caplog.records
        if record.name.startswith("fastforward.export.stages.gguf")
        and record.levelno >= logging.WARNING
    ]


_TINY_VL_TEXT_CONFIG = {
    "vocab_size": 128,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "max_position_embeddings": 256,
    "bos_token_id": 0,
    "eos_token_id": 1,
}
_TINY_VL_VISION_CONFIG = {
    "depth": 2,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_heads": 2,
    "out_hidden_size": 64,
}


def _tiny_qwen25vl(transformers: Any) -> torch.nn.Module:
    config = transformers.Qwen2_5_VLConfig(
        text_config={
            **_TINY_VL_TEXT_CONFIG,
            "rope_scaling": {"type": "mrope", "mrope_section": [4, 6, 6]},
        },
        vision_config={**_TINY_VL_VISION_CONFIG, "fullatt_block_indexes": [1]},
        tie_word_embeddings=True,
    )
    return cast(torch.nn.Module, transformers.Qwen2_5_VLForConditionalGeneration(config))


def _tiny_qwen3vl(transformers: Any) -> torch.nn.Module:
    config = transformers.Qwen3VLConfig(
        text_config={
            **_TINY_VL_TEXT_CONFIG,
            "head_dim": 32,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 5e6,
                "mrope_section": [6, 5, 5],
                "mrope_interleaved": True,
            },
        },
        # Three vision blocks, with the deepstack mergers reading blocks 2 and 1
        # so that merger j and block indexes[j] differ.
        vision_config={**_TINY_VL_VISION_CONFIG, "depth": 3, "deepstack_visual_indexes": [2, 1]},
        tie_word_embeddings=False,
    )
    return cast(torch.nn.Module, transformers.Qwen3VLForConditionalGeneration(config))


_TINY_PREPROCESSOR = {"image_mean": [0.5, 0.5, 0.5], "image_std": [0.25, 0.25, 0.25]}

_VISION_BLOCK_TENSORS = (
    "ln1.weight",
    "ln2.weight",
    *(
        f"{slot}.{kind}"
        for slot in ("attn_q", "attn_k", "attn_v", "attn_out", "ffn_gate", "ffn_up", "ffn_down")
        for kind in ("weight", "bias")
    ),
)


def _export_mmproj(
    model: Any, output_dir: pathlib.Path, adapter: ArchAdapter = QWEN25VL_MMPROJ_ADAPTER
) -> pathlib.Path:
    options = GgufLlamaCppOptions(
        arch_adapter=adapter,
        model_config=MmprojSourceConfig.from_hf(model.config, _TINY_PREPROCESSOR),
        float_type="F16",
    )
    artifacts = export_with_pipeline(
        ExportRequest(
            model=model,
            sample_inputs=[],
            output_dir=output_dir,
            model_name="tiny-mmproj",
            target="gguf",
            format="llama_cpp",
            options=options.to_context(),
        )
    )
    return cast(pathlib.Path, artifacts.stage_outputs["write_gguf"])


@pytest.mark.slow
def test_gguf_pipeline_exports_quantized_qwen25vl_mmproj(
    tmp_path: pathlib.Path, _seed_prngs: int
) -> None:
    # Local end-to-end check against real HF tensor names. transformers is not
    # part of the CI `test` dependency group, so this skips in CI; the adapter
    # logic is unit-tested in tests/export/stages/gguf/test_mmproj.py.
    transformers = pytest.importorskip("transformers")

    # GIVEN: a tiny Qwen2.5-VL whose vision-tower and merger linears are
    # FF-quantized to 4 bits.
    model = _tiny_qwen25vl(transformers)
    _quantize_linears(model, "**/visual/**/[cls:ff.nn.QuantizedLinear]")
    model.eval()

    # WHEN: exporting the mmproj file.
    reader = gguf.GGUFReader(str(_export_mmproj(model, tmp_path)))

    # THEN: exactly the vision tower and merger are written, under clip.cpp's
    # names.
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    assert set(tensors) == {
        "v.patch_embd.weight",
        "v.patch_embd.weight.1",
        "v.post_ln.weight",
        *(f"mm.{i}.{kind}" for i in (0, 2) for kind in ("weight", "bias")),
        *(f"v.blk.{i}.{name}" for i in range(2) for name in _VISION_BLOCK_TENSORS),
    }

    # THEN: every linear weight is Q4_0, while the patch embedding, norms, and
    # biases keep the float types clip.cpp requires.
    for name, tensor in tensors.items():
        if name.startswith("v.patch_embd."):
            expected_type = gguf.GGMLQuantizationType.F16
        elif len(tensor.shape) == 1:
            expected_type = gguf.GGMLQuantizationType.F32
        else:
            expected_type = gguf.GGMLQuantizationType.Q4_0
        assert tensor.tensor_type == expected_type, name

    # THEN: the header is a Qwen2.5-VL clip mmproj file without vocabulary.
    fields = reader.fields
    assert fields["general.architecture"].contents() == "clip"
    assert fields["clip.projector_type"].contents() == "qwen2.5vl_merger"
    assert not any(key.startswith("tokenizer.") for key in fields)


_QWEN3VL_VISION_BLOCK_TENSORS = tuple(
    f"{slot}.{kind}"
    for slot in ("ln1", "ln2", "attn_qkv", "attn_out", "ffn_up", "ffn_down")
    for kind in ("weight", "bias")
)


@pytest.mark.slow
def test_gguf_pipeline_exports_quantized_qwen3vl_mmproj(
    tmp_path: pathlib.Path, _seed_prngs: int, caplog: pytest.LogCaptureFixture
) -> None:
    # Local end-to-end check against real HF tensor names. transformers is not
    # part of the CI `test` dependency group, so this skips in CI; the adapter
    # logic is unit-tested in tests/export/stages/gguf/test_mmproj.py.
    transformers = pytest.importorskip("transformers")

    # GIVEN: a tiny Qwen3-VL whose vision-tower, merger, and deepstack-merger
    # linears are FF-quantized to 4 bits, with deepstack mergers reading vision
    # blocks 2 and 1.
    model = _tiny_qwen3vl(transformers)
    _quantize_linears(model, "**/visual/**/[cls:ff.nn.QuantizedLinear]")
    model.eval()

    # WHEN: exporting the mmproj file.
    with caplog.at_level(logging.WARNING, logger="fastforward.export.stages.gguf"):
        output = _export_mmproj(model, tmp_path, QWEN3VL_MMPROJ_ADAPTER)
    reader = gguf.GGUFReader(str(output))

    # THEN: exactly the vision tower, merger, and deepstack mergers are
    # written, under clip.cpp's names.
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    assert set(tensors) == {
        "v.patch_embd.weight",
        "v.patch_embd.weight.1",
        "v.patch_embd.bias",
        "v.position_embd.weight",
        "v.post_ln.weight",
        "v.post_ln.bias",
        *(f"mm.{i}.{kind}" for i in (0, 2) for kind in ("weight", "bias")),
        *(f"v.blk.{i}.{name}" for i in range(3) for name in _QWEN3VL_VISION_BLOCK_TENSORS),
        *(
            f"v.deepstack.{block}.{slot}.{kind}"
            for block in (1, 2)
            for slot in ("norm", "fc1", "fc2")
            for kind in ("weight", "bias")
        ),
    }

    # THEN: every linear weight is Q4_0, while the patch embedding, position
    # embedding, norms, and biases keep the float types clip.cpp requires.
    for name, tensor in tensors.items():
        if name.startswith("v.patch_embd.") and len(tensor.shape) > 1:
            expected_type = gguf.GGMLQuantizationType.F16
        elif len(tensor.shape) == 1 or name == "v.position_embd.weight":
            expected_type = gguf.GGMLQuantizationType.F32
        else:
            expected_type = gguf.GGMLQuantizationType.Q4_0
        assert tensor.tensor_type == expected_type, name

    # THEN: the header is a Qwen3-VL clip mmproj file without vocabulary.
    fields = reader.fields
    assert fields["general.architecture"].contents() == "clip"
    assert fields["clip.projector_type"].contents() == "qwen3vl_merger"
    assert not any(key.startswith("tokenizer.") for key in fields)

    # THEN: neither the dropped text decoder nor the deepstack mergers are
    # reported as unclaimed.
    assert not [
        record
        for record in caplog.records
        if record.name.startswith("fastforward.export.stages.gguf")
        and record.levelno >= logging.WARNING
    ]


_TINY_QWEN35_TEXT_CONFIG = {
    **_TINY_VL_TEXT_CONFIG,
    "head_dim": 32,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 2,
    "linear_key_head_dim": 32,
    "linear_value_head_dim": 32,
    "full_attention_interval": 2,
    "rope_parameters": {
        "rope_type": "default",
        "rope_theta": 1e7,
        "partial_rotary_factor": 0.25,
        "mrope_section": [2, 1, 1],
        "mrope_interleaved": True,
    },
}


@pytest.mark.slow
def test_gguf_pipeline_exports_quantized_qwen35_mmproj(
    tmp_path: pathlib.Path, _seed_prngs: int, caplog: pytest.LogCaptureFixture
) -> None:
    # Local end-to-end check against real HF tensor names. transformers is not
    # part of the CI `test` dependency group, so this skips in CI; the adapter
    # logic is unit-tested in tests/export/stages/gguf/test_mmproj.py.
    transformers = pytest.importorskip("transformers")

    # GIVEN: a tiny Qwen3.5 VLM, whose vision tower has no deepstack mergers,
    # with its vision-tower and merger linears FF-quantized to 4 bits.
    config = transformers.Qwen3_5Config(
        text_config=_TINY_QWEN35_TEXT_CONFIG,
        vision_config=_TINY_VL_VISION_CONFIG,
        tie_word_embeddings=False,
    )
    model = transformers.Qwen3_5ForConditionalGeneration(config)
    _quantize_linears(model, "**/visual/**/[cls:ff.nn.QuantizedLinear]")
    model.eval()

    # WHEN: exporting the mmproj file in F16 with the Qwen3-VL mmproj adapter.
    with caplog.at_level(logging.WARNING, logger="fastforward.export.stages.gguf"):
        output = _export_mmproj(model, tmp_path, QWEN3VL_MMPROJ_ADAPTER)
    reader = gguf.GGUFReader(str(output))

    # THEN: exactly the vision tower and merger are written, under clip.cpp's
    # names, with the linears in Q4_0 and the float types clip.cpp requires.
    depth = _TINY_VL_VISION_CONFIG["depth"]
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    assert set(tensors) == {
        "v.patch_embd.weight",
        "v.patch_embd.weight.1",
        "v.patch_embd.bias",
        "v.position_embd.weight",
        "v.post_ln.weight",
        "v.post_ln.bias",
        *(f"mm.{i}.{kind}" for i in (0, 2) for kind in ("weight", "bias")),
        *(f"v.blk.{i}.{name}" for i in range(depth) for name in _QWEN3VL_VISION_BLOCK_TENSORS),
    }
    q4_0, f16, f32 = (
        gguf.GGMLQuantizationType.Q4_0,
        gguf.GGMLQuantizationType.F16,
        gguf.GGMLQuantizationType.F32,
    )
    for name, tensor in tensors.items():
        if name.startswith("v.patch_embd.") and len(tensor.shape) > 1:
            expected_type = f16
        elif len(tensor.shape) == 1 or name == "v.position_embd.weight":
            expected_type = f32
        else:
            expected_type = q4_0
        assert tensor.tensor_type == expected_type, name

    # THEN: the header is a Qwen3-VL clip mmproj file with no deepstack layers
    # and no vocabulary.
    fields = reader.fields
    assert fields["general.architecture"].contents() == "clip"
    assert fields["clip.projector_type"].contents() == "qwen3vl_merger"
    assert fields["clip.vision.is_deepstack_layers"].contents() == [False] * depth
    assert not any(key.startswith("tokenizer.") for key in fields)

    # THEN: the dropped text decoder is not reported as unclaimed (transformers
    # warns about the missing Gated DeltaNet kernels on its own logger).
    assert not [
        r
        for r in caplog.records
        if r.levelno >= logging.WARNING and r.name.startswith("fastforward.")
    ]
