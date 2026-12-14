# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear

from . import dataclasses as dataclasses
from . import dispatcher as dispatcher
from . import exceptions as exceptions
from . import logging_utils as logging_utils
from . import mpath as mpath
from . import nn as nn
from . import ops as ops
from . import quantization as quantization
from . import range_setting as range_setting
from . import testing as testing
from . import type_common as type_common
from ._orchestration.algorithm import Algorithm as Algorithm
from ._version import version
from .autoquant import autoquantize as autoquantize
from .flags import export_mode as export_mode
from .flags import get_export_mode as get_export_mode
from .flags import get_qdq_mode as get_qdq_mode
from .flags import get_sdpa_torch_fallback_allowed as get_sdpa_torch_fallback_allowed
from .flags import get_strict_quantization as get_strict_quantization
from .flags import qdq_mode as qdq_mode
from .flags import sdpa_torch_fallback_allowed as sdpa_torch_fallback_allowed
from .flags import set_export_mode as set_export_mode
from .flags import set_qdq_mode as set_qdq_mode
from .flags import set_sdpa_torch_fallback_allowed as set_sdpa_torch_fallback_allowed
from .flags import set_strict_quantization as set_strict_quantization
from .flags import strict_quantization as strict_quantization
from .nn.functional.custom import sdpa_mem_efficient as sdpa_mem_efficient
from .nn.functional.custom import sdpa_upcast as sdpa_upcast
from .nn.quantized_module import quantize_model as quantize_model
from .nn.quantized_module import quantized_module_map as quantized_module_map
from .nn.quantized_module import surrogate_quantized_modules as surrogate_quantized_modules
from .orchestration import OrchestrationConfig as OrchestrationConfig
from .orchestration import layerwise_optimize as layerwise_optimize
from .overrides import disable_quantization as disable_quantization
from .overrides import enable_quantization as enable_quantization
from .quantization import affine as affine
from .quantization import granularity as granularity
from .quantization import random as random
from .quantization.quant_init import QuantizationConfig as QuantizationConfig
from .quantization.quant_init import find_quantizers as find_quantizers
from .quantization.quantizer_annotations import (
    annotate_operator_metadata as annotate_operator_metadata,
)
from .quantization.strict_quantization import (
    strict_quantization_for_module as strict_quantization_for_module,
)
from .quantized_tensor import QuantizedTensor as QuantizedTensor
from .range_setting import estimate_ranges as estimate_ranges

# `algorithms` imports `nn`, `quantization` and `range_setting` at module level, thus it must come
# after them and the sorter must not move it up.
# isort: off
from . import algorithms as algorithms

# isort: on

__version__ = version

PerTensor = granularity.PerTensor
PerChannel = granularity.PerChannel
PerBlock = granularity.PerBlock
PerTile = granularity.PerTile
