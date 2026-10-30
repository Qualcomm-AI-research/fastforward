# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear

"""Extract tensors from a quantized FastForward model for GGUF export.

Walks the model's parameters and persistent buffers and classifies each into:

- **Quantized** — the parameter has an initialized weight quantizer discovered
  via ``ff.find_quantizers``. Integer codes and per-block scales are read
  directly from the quantizer, preserving the user's learned quantization.
- **Float** — everything else (norms, biases, unquantized weights, buffers such
  as per-layer scalars). Passed through in the source dtype; the write stage
  casts them once to the requested GGML float type.

No calibration or fallback quantization is performed. If the user did not
quantize a parameter, it arrives as float.
"""

import logging

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

import torch

import fastforward as ff

from fastforward.exceptions import ExportError
from fastforward.export.stages.gguf._config import GgufSourceConfig
from fastforward.export.stages.gguf._packing import default_format_registry
from fastforward.export.stages.gguf.adapter import ArchAdapter, GgufFormatRegistry, GgufQuantFormat
from fastforward.nn import LinearQuantizer
from fastforward.quantization import granularity as granularities

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ExtractedTensor:
    """A single exportable tensor extracted from the model.

    Quantized tensors carry ``int_codes`` (integer) and ``scales`` (float32).
    Float tensors carry ``float_data`` in the source dtype (at least 1-D).
    This is the unit tensor rules operate on: ``hf_name`` identifies the
    source tensor and ``gguf_name`` is assigned by a ``Rename`` rule (empty
    until then).
    """

    hf_name: str
    kind: str
    rows: int
    cols: int | None = None  # Always set for quantized (2D weights); None for 1D float tensors.
    int_codes: torch.Tensor | None = None
    scales: torch.Tensor | None = None
    offsets: torch.Tensor | None = None
    float_data: torch.Tensor | None = None
    gguf_name: str = ""
    quant_format: GgufQuantFormat | None = None  # Resolved per-tensor for quantized tensors.


def _build_quantizer_map(
    model: torch.nn.Module,
) -> tuple[dict[str, LinearQuantizer], set[str]]:
    """Map parameter paths to their initialized weight quantizers.

    Uses ``ff.find_quantizers`` with the ``[quantizer:parameter/weight]`` tag to
    discover all weight quantizers in the model. Returns a dict keyed by the
    weight parameter's full name (e.g. ``"model.layers.0.self_attn.q_proj.weight"``)
    mapped to the corresponding initialized ``LinearQuantizer``, and the set of
    weight names whose ``LinearQuantizer`` was set up but never calibrated.
    """
    quantizer_map: dict[str, LinearQuantizer] = {}
    uncalibrated: set[str] = set()
    for result in ff.find_quantizers(model, "**/[quantizer:parameter/weight]"):
        quantizer = result.module
        if not isinstance(quantizer, LinearQuantizer):
            continue
        # The quantizer lives at e.g. "layers.0.q_proj.weight_quantizer".
        # The corresponding parameter is at "layers.0.q_proj.weight".
        parent_path = result.full_name.rsplit(".", 1)[0]
        param_name = f"{parent_path}.weight"
        if quantizer.has_uninitialized_params:
            uncalibrated.add(param_name)
            continue
        quantizer_map[param_name] = quantizer
    return quantizer_map, uncalibrated


def _require_2d_weight(hf_name: str, weight: torch.Tensor) -> None:
    """Reject a quantized weight that is not a 2-D matrix.

    GGUF blocks run along the rows of a 2-D weight, and llama.cpp only
    quantizes matrices: convolution kernels (patch embeddings, audio
    front-ends) stay float.
    """
    if weight.ndim != 2:
        msg = (
            f"Parameter '{hf_name}': GGUF export can only quantize 2-D weights, got shape "
            + f"{tuple(weight.shape)}; remove its weight quantizer to export it as float"
        )
        raise ExportError(msg)


def _validate_quantizer(
    quantizer: LinearQuantizer,
    quant_format: GgufQuantFormat,
    hf_name: str,
) -> None:
    """Validate that a quantizer's configuration is compatible with the target GGUF format.

    Raises ExportError if the quantizer's symmetry does not match the format, if
    a symmetric quantizer went one-sided (non-zero offset), if it has mismatched
    bit width, or (for PerBlock granularity) has a block size that doesn't match
    the format.
    """
    if quant_format.symmetric and not quantizer.symmetric:
        msg = (
            f"Parameter '{hf_name}': quantizer is asymmetric but GGUF format "
            f"'{quant_format.name}' requires symmetric quantization"
        )
        raise ExportError(msg)

    # A symmetric quantizer with `allow_one_sided=True` stores a non-zero offset
    # for non-negative ranges, which symmetric formats cannot represent.
    effective_offset = quantizer.effective_offset
    if quant_format.symmetric and effective_offset is not None:
        if bool(torch.any(effective_offset != 0)):
            msg = (
                f"Parameter '{hf_name}': quantizer is one-sided (non-zero offset) but "
                + f"GGUF format '{quant_format.name}' stores no offset; initialize "
                + "the quantizer with allow_one_sided=False"
            )
            raise ExportError(msg)

    if not quant_format.symmetric and quantizer.symmetric:
        msg = (
            f"Parameter '{hf_name}': quantizer is symmetric but GGUF format "
            f"'{quant_format.name}' requires asymmetric quantization"
        )
        raise ExportError(msg)

    if quantizer.num_bits != quant_format.num_bits:
        msg = (
            f"Parameter '{hf_name}': quantizer num_bits={quantizer.num_bits} does not match "
            f"GGUF format '{quant_format.name}' which expects num_bits={quant_format.num_bits}"
        )
        raise ExportError(msg)

    if not isinstance(quantizer.granularity, granularities.PerBlock):
        msg = (
            f"Parameter '{hf_name}': quantizer granularity is "
            f"{type(quantizer.granularity).__name__} but GGUF format "
            f"'{quant_format.name}' requires PerBlock granularity"
        )
        raise ExportError(msg)

    gran = quantizer.granularity
    if gran.block_dims != (1,) or gran.per_channel_dims != (0,):
        msg = (
            f"Parameter '{hf_name}': quantizer has block_dims={gran.block_dims}, "
            f"per_channel_dims={gran.per_channel_dims} but GGUF format "
            f"'{quant_format.name}' requires block_dims=(1,), per_channel_dims=(0,)"
        )
        raise ExportError(msg)

    if quant_format.block_size not in gran.block_sizes:
        msg = (
            f"Parameter '{hf_name}': quantizer block_sizes={gran.block_sizes} does not contain "
            f"GGUF format '{quant_format.name}' block_size={quant_format.block_size}"
        )
        raise ExportError(msg)


def _resolve_quant_format(
    quantizer: LinearQuantizer,
    registry: GgufFormatRegistry,
    hf_name: str,
) -> GgufQuantFormat:
    """Resolve the GGUF format for a quantizer from the registry.

    Looks up the format by ``(num_bits, symmetric, block_size)`` derived from
    the quantizer's properties. Raises :class:`ExportError` if no registered
    format matches.
    """
    if not isinstance(quantizer.granularity, granularities.PerBlock):
        msg = (
            f"Parameter '{hf_name}': quantizer granularity is "
            f"{type(quantizer.granularity).__name__} but GGUF export requires "
            f"PerBlock granularity"
        )
        raise ExportError(msg)

    block_size = quantizer.granularity.block_sizes[0]
    fmt = registry.resolve(quantizer.num_bits, quantizer.symmetric, block_size)
    if fmt is None:
        msg = (
            f"Parameter '{hf_name}': no registered GGUF format matches quantizer "
            f"(num_bits={quantizer.num_bits}, symmetric={quantizer.symmetric}, "
            f"block_size={block_size}). Register a GgufQuantFormat for this configuration."
        )
        raise ExportError(msg)
    return fmt


def _rule_decision(
    hf_name: str, adapter: ArchAdapter, config: GgufSourceConfig | None
) -> Literal["claimed", "removed"] | None:
    """Return the decision of the first tensor rule, in adapter order, that decides on ``hf_name``.

    Args:
        hf_name: Name of the model parameter or buffer.
        adapter: Architecture adapter whose ``tensor_rules`` are consulted.
        config: Source model config. Removal is only checked when it is given,
            since conditional rules (``Drop.when``) read it.

    Returns:
        ``"claimed"`` if a rule needs the tensor extracted (``TensorRule.claims``,
        e.g. ``Rename``); ``"removed"`` if a rule drops it unchanged
        (``TensorRule.removes``, i.e. ``Drop``), so it is skipped without
        validating its quantizer or warning; ``None`` if no rule decides, so it
        is skipped with a warning.
    """
    for rule in adapter.tensor_rules:
        if rule.claims(hf_name):
            return "claimed"
        if config is not None and rule.removes(hf_name, config):
            return "removed"
    return None


def _is_claimed(hf_name: str, adapter: ArchAdapter, config: GgufSourceConfig | None = None) -> bool:
    """Check if a tensor rule needs ``hf_name`` before any rule removes it."""
    return _rule_decision(hf_name, adapter, config) == "claimed"


def _named_persistent_buffers(model: torch.nn.Module) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield the buffers that are part of ``model``'s ``state_dict``, under every name.

    Non-persistent buffers (e.g. RoPE ``inv_freq`` caches) are derived at
    runtime and never exported. Shared buffers and buffers of shared submodules
    are yielded once per name, as in ``state_dict``, so the tensor rules decide
    which alias is exported.
    """
    for module_name, module in model.named_modules(remove_duplicate=False):
        for buffer_name, buffer in module.named_buffers(recurse=False):
            if buffer_name in module._non_persistent_buffers_set:
                continue
            yield f"{module_name}.{buffer_name}" if module_name else buffer_name, buffer


def _extract_float(hf_name: str, data: torch.Tensor) -> ExtractedTensor:
    """Wrap a parameter or buffer as a float tensor, keeping its dtype."""
    if not data.is_floating_point():
        msg = f"Tensor '{hf_name}' is claimed for GGUF export but has non-float dtype {data.dtype}"
        raise ExportError(msg)
    data = data.detach().cpu()
    if data.ndim == 0:
        # GGUF tensors have at least one dimension; write scalars as 1-element vectors.
        data = data.reshape(1)
    return ExtractedTensor(hf_name=hf_name, kind="float", rows=data.shape[0], float_data=data)


def extract_module_tensors(
    model: torch.nn.Module,
    *,
    adapter: ArchAdapter,
    config: GgufSourceConfig | None = None,
    format_registry: GgufFormatRegistry | None = None,
    quant_format: GgufQuantFormat | None = None,
) -> list[ExtractedTensor]:
    """Extract every GGUF-exportable tensor from ``model``.

    Only parameters and persistent buffers claimed by one of the adapter's
    tensor rules are extracted. Parameters with an initialized weight quantizer
    (discovered via ``ff.find_quantizers``) are extracted as quantized (integer
    codes + scales). Everything else passes through as float, in its source
    dtype. No fallback quantization is applied.

    Each quantizer is resolved against the ``format_registry`` to determine its
    target GGUF format (by matching ``num_bits``, ``symmetric``, and
    ``block_size``), then validated for compatibility before extraction.

    Args:
        model: The quantized FastForward module to export.
        adapter: Architecture adapter. Its ``tensor_rules`` decide which
            parameters and buffers are exportable (see ``TensorRule.claims``).
        config: Source model config. When given, parameters a rule removes
            before any rule claims them (see ``TensorRule.removes``, e.g.
            ``DROP_TIED_LM_HEAD``) are skipped without validating their quantizer,
            and without the warning logged for unclaimed parameters.
        format_registry: Registry of allowed GGUF quantization formats. Each
            quantizer is matched against the registry by its properties. If no
            format matches, an :class:`ExportError` is raised.
        quant_format: Single GGUF format (backward-compatible shorthand). If
            provided without ``format_registry``, creates a single-format
            registry containing only this format.

    Returns:
        The extracted tensors: parameters in ``named_parameters`` order,
        followed by persistent buffers.

    Raises:
        ExportError: If a quantizer does not match any registered format or is
            otherwise incompatible, if a claimed weight has a quantizer that was
            set up but never calibrated, or if a claimed float tensor has a
            non-floating-point dtype.
    """
    if format_registry is None:
        if quant_format is None:
            format_registry = default_format_registry()
        else:
            format_registry = GgufFormatRegistry()
            format_registry.register(quant_format)
    quantizer_map, uncalibrated = _build_quantizer_map(model)
    extracted: list[ExtractedTensor] = []
    skipped: list[str] = []
    uncalibrated_claimed: list[str] = []

    for hf_name, param in model.named_parameters():
        decision = _rule_decision(hf_name, adapter, config)
        if decision != "claimed":
            # Parameters a rule removes (e.g. the other half of a multimodal
            # checkpoint) are dropped on purpose; only unclaimed ones warn.
            if decision is None:
                skipped.append(hf_name)
            continue
        if isinstance(param, torch.nn.UninitializedParameter):
            continue

        if hf_name in uncalibrated:
            uncalibrated_claimed.append(hf_name)
            continue

        quantizer = quantizer_map.get(hf_name)
        if quantizer is not None:
            _require_2d_weight(hf_name, param)
            resolved_format = _resolve_quant_format(quantizer, format_registry, hf_name)
            _validate_quantizer(quantizer, resolved_format, hf_name)
            weight = param.data.float()
            quantized = quantizer(weight)
            int_codes = quantized.int_repr().detach().cpu()
            scales = quantizer.scale.detach().cpu().float()
            # The codes are produced with the effective offset (rounded if `round_offset`).
            offsets = (
                None
                if quantizer.symmetric or quantizer.effective_offset is None
                else quantizer.effective_offset.detach().cpu().float()
            )
            rows, cols = weight.shape
            # `_validate_quantizer` pins granularity so scales form a (rows, blocks) grid.
            assert scales.numel() % rows == 0
            extracted.append(
                ExtractedTensor(
                    hf_name=hf_name,
                    kind="quantized",
                    rows=rows,
                    cols=cols,
                    int_codes=int_codes,
                    scales=scales.reshape(rows, -1),
                    offsets=offsets.reshape(rows, -1) if offsets is not None else None,
                    quant_format=resolved_format,
                )
            )
        else:
            extracted.append(_extract_float(hf_name, param.data))

    if uncalibrated_claimed:
        msg = (
            f"{len(uncalibrated_claimed)} weight quantizer(s) are set up but uninitialized "
            + "(was the model calibrated?), so exporting would silently write the weights as "
            + f"float: {', '.join(uncalibrated_claimed)}. Run range estimation, or remove the "
            + "quantizers to export these weights as float on purpose"
        )
        raise ExportError(msg)

    # Unclaimed buffers are skipped silently: most are quantizer state or caches.
    extracted.extend(
        _extract_float(hf_name, buffer)
        for hf_name, buffer in _named_persistent_buffers(model)
        if _is_claimed(hf_name, adapter, config)
    )

    if skipped:
        user_skipped = [s for s in skipped if "_quantizer." not in s]
        internal_skipped = [s for s in skipped if "_quantizer." in s]
        if internal_skipped:
            logger.debug(
                "GGUF export: %d quantizer-internal parameter(s) skipped (expected): %s",
                len(internal_skipped),
                ", ".join(internal_skipped),
            )
        if user_skipped:
            logger.warning(
                "GGUF export: %d parameter(s) not claimed by any tensor rule were skipped: %s",
                len(user_skipped),
                ", ".join(user_skipped),
            )

    return extracted
