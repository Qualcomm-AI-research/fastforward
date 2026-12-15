# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear

import abc

from typing import Callable, Generic, override

import torch

import fastforward.quantization.affine as affine_quant

from fastforward.common import ensure_tensor
from fastforward.nn.quantizer import Quantizer
from fastforward.quantization import granularity as granularities
from fastforward.quantization.function import (
    QuantizationContext,
    QuantizationFunction,
    QuantParams_co,
)
from fastforward.quantization.ste import round_ste
from fastforward.quantized_tensor import QuantizedTensor


class AbstractAffineQuantizer(Quantizer, abc.ABC, Generic[QuantParams_co]):
    """Abstract affine quantizer.

    Abstract base class for affine quantizers.

    Args:
        num_bits: Bitwidth of quantization output granularity
        granularity: Granularity object that specifies the quantization
            granularity
        quantized_dtype: datatype in which the quantized data is stored
    """

    def __init__(
        self,
        num_bits: int,
        *,
        granularity: granularities.Granularity | None = None,
        quantized_dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.num_bits: int = num_bits
        self.granularity: granularities.Granularity = granularity or granularities.PerTensor()
        self.quantized_dtype: torch.dtype | None = quantized_dtype

    @property
    def per_channel(self) -> bool:
        """Boolean indicating whether quantizer uses PerChannel quantization."""
        return granularities.is_per_channel(self.granularity)

    @property
    def per_tensor(self) -> bool:
        """Boolean indicating whether quantizer uses PerTensor quantization."""
        return granularities.is_per_tensor(self.granularity)

    @property
    def integer_minimum(self) -> float:
        """The minimum integer value that quantized data takes, based on bitwidth."""
        return affine_quant.integer_minimum(self.num_bits)

    @property
    def integer_maximum(self) -> float:
        """The maximum integer value that quantized data takes, based on bitwidth."""
        return affine_quant.integer_maximum(self.num_bits)

    @property
    def has_uninitialized_params(self) -> bool:
        """Check if there any quantization parameters that are uninitialized."""
        Uninitialized = torch.nn.parameter.UninitializedParameter
        return any(isinstance(p, Uninitialized) for p in self.parameters())

    @override
    def extra_repr(self) -> str:
        """Provide extra repr information."""
        extra_repr = f"num_bits={self.num_bits}, granularity={self.granularity}"
        super_extra = super().extra_repr()
        if super_extra != "":
            return super_extra + ", " + extra_repr
        else:
            return extra_repr

    @property
    @abc.abstractmethod
    def quantization_function(self) -> type[QuantizationFunction[QuantParams_co]]:
        """Quantization function associated with this quantizer.

        Returns:
        `QuantizationFunction` that implements the quantization operator
        specific to this quantizer.
        """

    @abc.abstractmethod
    def quantization_parameters(self) -> QuantParams_co:
        """Quantization parameters of this quantizer.

        Returns:
            `QuantizationParameterss` specific to this quantizer
        """

    def quantization_context(self) -> QuantizationContext[QuantParams_co]:
        """Quantization context for the current parameters for this quantizer."""
        return QuantizationContext(self.quantization_function, self.quantization_parameters())

    @override
    def quantize(self, data: torch.Tensor) -> torch.Tensor:
        """Quantize data using affine quantizer.

        Args:
            data: Tensor to quantize

        Returns:
            torch.Tensor:
                Quantized data
        """
        return self.quantization_function.quantize(data, self.quantization_parameters())


class LinearQuantizer(AbstractAffineQuantizer["affine_quant.StaticAffineQuantParams"]):
    """Linear quantizer.

    Support multiple quantization granularities. A granularity
    defines which part of the input tensor are quantized using the same
    quantization parameter. E.g., per-tensor, per-channel, or per-block
    quantization. The granularity details are implemented in Granularity
    subclasses and are passed into LinearQuantizer.

    Args:
        num_bits: Bitwidh of quantization output granularity
        symmetric: Use symmetric quantization if True, asymmetric otherwise.
            (Default: True)
        allow_one_sided: If symmetric and allow_one_sided, the quantizer may fall
            back to a one-sided (or unsigned) quantizer if all lower quantizations thresholds
            are above zero. (Default: True)
        granularity: Granularity object that specifies the quantization
            granularity
        quantized_dtype: datatype in which the quantized data is stored
        param_dtype: datatype in which the quantization parameters are stored
            (which can affect the datatype in which quantization is simulated)
        device: The device used for parameters
        round_offset: Whether to round the offset to the nearest integer when
            quantizing. If False, the offset is used as-is, which allows
            quantization grids that are not aligned with integer values.
            Note that exporting non-integer offsets to formats that require integer
            zero points (e.g., ONNX Q/DQ and QNN encodings) is not supported.
            (Default: True)
    """

    scale: torch.nn.Parameter | torch.nn.UninitializedParameter
    offset: torch.Tensor | torch.nn.Parameter | None | torch.nn.UninitializedBuffer

    def __init__(
        self,
        num_bits: int,
        *,
        symmetric: bool = True,
        allow_one_sided: bool = True,
        granularity: granularities.Granularity | None = None,
        quantized_dtype: torch.dtype | None = None,
        param_dtype: torch.dtype | None = None,
        device: torch.device | str = "cpu",
        round_offset: bool = True,
    ) -> None:
        super().__init__(
            num_bits=num_bits, granularity=granularity, quantized_dtype=quantized_dtype
        )

        # pyrefly: ignore[unexpected-keyword]
        self.scale = torch.nn.UninitializedParameter(device=device, dtype=param_dtype)
        self.allow_one_sided = allow_one_sided
        self.round_offset = round_offset

        if symmetric and not allow_one_sided:
            self.register_parameter("offset", None)
        elif symmetric and allow_one_sided:
            self.register_buffer(
                "offset",
                # pyrefly: ignore[unexpected-keyword]
                torch.nn.UninitializedBuffer(device=device, dtype=param_dtype),
            )
        else:
            # pyrefly: ignore[unexpected-keyword]
            self.offset = torch.nn.UninitializedParameter(device=device, dtype=param_dtype)

    @property
    def symmetric(self) -> bool:
        """True if symmetric quantization, False otherwise.

        Part of fastforward.range_setting.SupportsRangeBasedOperator Protocol
        """
        # The quantizer is 'symmetric' (this includes the unsigned case,
        # following [1]) If no offset is set, or  if the offset is set to a
        # buffer that equals 2 ** (num_bits -1)
        #
        # Here we only use a buffer in the 'unsigned' case, hence we do not
        # check for the buffer's values.
        #
        # [1] Nagel, Markus, et al. "A white paper on neural network quantization."
        #     arXiv preprint arXiv:2106.08295 (2021).
        return "offset" in self._buffers or self.offset is None

    @override
    def reset_parameters(self) -> None:
        with torch.no_grad():
            self.scale = torch.nn.UninitializedParameter(
                device=self.scale.device,  # pyrefly: ignore[unexpected-keyword]
                dtype=self.scale.dtype,  # pyrefly: ignore [unexpected-keyword]
            )
            if self.offset is not None:
                if isinstance(self.offset, torch.nn.Parameter):
                    self.offset = torch.nn.UninitializedParameter(
                        device=self.offset.device,  # pyrefly: ignore[unexpected-keyword]
                        dtype=self.offset.dtype,  # pyrefly: ignore [unexpected-keyword]
                    )
                else:
                    self.offset = torch.nn.UninitializedBuffer(
                        device=self.offset.device,  # pyrefly: ignore[unexpected-keyword]
                        dtype=self.offset.dtype,  # pyrefly: ignore [unexpected-keyword]
                    )

    def _initialize_parameters(self, parameter_dimensionality: int) -> None:  # pylint: disable=arguments-differ
        """Internal method to materialize the uninitialized parameters of the quantizer."""
        if self.has_uninitialized_params:
            scale_shape = torch.Size([parameter_dimensionality])
            offset_shape = scale_shape if self.offset is not None else None

            with torch.no_grad():
                assert isinstance(self.scale, torch.nn.UninitializedParameter)
                self.scale.materialize(scale_shape)
                self.scale.fill_(1.0)
                if offset_shape and self.offset is not None:
                    assert isinstance(
                        self.offset, (torch.nn.UninitializedParameter, torch.nn.UninitializedBuffer)
                    )
                    self.offset.materialize(offset_shape)
                    self.offset.fill_(0.0)

    @override
    def extra_repr(self) -> str:
        """Provide extra repr information on num_bits, symmetric flag and granularities."""
        extra_repr = f"symmetric={self.symmetric}"
        if not self.round_offset:
            extra_repr += ", round_offset=False"
        super_extra = super().extra_repr()
        if super_extra != "":
            return super_extra + ", " + extra_repr
        else:
            return extra_repr

    @override
    def quantization_parameters(self) -> "affine_quant.StaticAffineQuantParams":
        return affine_quant.StaticAffineQuantParams(
            scale=self.scale,
            offset=self.effective_offset,
            granularity=self.granularity,
            num_bits=self.num_bits,
            quantized_dtype=self.quantized_dtype,
        )

    @property
    @override
    def quantization_function(
        self,
    ) -> type[QuantizationFunction["affine_quant.StaticAffineQuantParams"]]:
        return affine_quant.AffineQuantizationFunction

    @override
    def quantize(self, data: torch.Tensor) -> torch.Tensor:
        """Quantize data using affine quantizer.

        Args:
            data: Tensor to quantize

        Returns:
            torch.Tensor:
                Quantized data
        """
        try:
            return super().quantize(data)
        except ValueError as e:
            # If the quantizer has no uninitialized params anymore, reraise the caught
            # ValueError
            # If the quantizer still has uninitialized params, the ValueError was likely
            # raised by UninitializedParameter. Raise a more descriptive ValueError instead.
            if not self.has_uninitialized_params:
                raise e
            else:
                raise ValueError(
                    "Tried to quantize a tensor using an uninitialized quantizer (of type "
                    + f"{type(self).__name__}). This quantizer is initialized after its "
                    + "quantization_range is specified. This can be done explicitly by using "
                    + f"the {type(self).__name__}.quantization_range setter or using a range "
                    + "setting method."
                ) from e

    def operator_for_range(
        self, min_range: torch.Tensor, max_range: torch.Tensor, data_shape: torch.Size
    ) -> Callable[[torch.Tensor], QuantizedTensor]:
        """Part of fastforward.range_setting.SupportsRangeBasedOperator Protocol."""
        del data_shape
        scale, offset = self._parameters_for_range(min_range, max_range)
        if self.round_offset and offset is not None:
            offset = round_ste(offset)
        quant_context = affine_quant.quantization_context(
            scale=scale,
            offset=offset,
            num_bits=self.num_bits,
            granularity=self.granularity,
            output_dtype=self.quantized_dtype,
        )

        def _quant_operator(data: torch.Tensor) -> QuantizedTensor:
            return quant_context.quantization_fn.quantize(data, quant_context.quantization_params)

        return _quant_operator

    def _parameters_for_range(
        self, min_range: torch.Tensor, max_range: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return affine_quant.parameters_for_range(
            min_range=min_range,
            max_range=max_range,
            num_bits=self.num_bits,
            symmetric=self.symmetric,
            allow_one_sided=self.allow_one_sided,
        )

    @property
    def quantization_range(
        self,
    ) -> tuple[torch.Tensor | float | None, torch.Tensor | float | None]:
        """Getter for quantization range.

        The range is computed from the offset as-is, regardless of `round_offset`,
        such that it is the inverse of the setter. If `round_offset` is True, the
        range that is effectively used for quantization is computed with the
        rounded offset.

        Returns:
            tuple[torch.Tensor, torch.Tensor]:
                `Tuple` of tensor representing the minimum and maximum thresholds
                of the quantization range, respectively.

        Part of fastforward.range_setting.RangeSettable Protocol
        """
        if self.has_uninitialized_params:
            return None, None
        return affine_quant.quantization_range(self.scale, self.offset, self.num_bits)

    @quantization_range.setter
    def quantization_range(
        self, quant_range: tuple[torch.Tensor | float, torch.Tensor | float]
    ) -> None:
        """Setter for quantization range.

        Part of the fastforward.range_setting.RangeSettable Protocol
        """
        try:
            min, max = (ensure_tensor(t, device=self.scale.device) for t in quant_range)
        except ValueError as e:
            raise ValueError(
                f"Tried to set quantization range with {len(quant_range)}-tuple. "
                + "A 2-tuple is expected"
            ) from e
        except TypeError as e:
            raise ValueError(
                "Tried to set quantization range with a single value. A 2-tuple is expected"
            ) from e
        if self.has_uninitialized_params:
            self._initialize_parameters(min.numel())

        with torch.no_grad():
            scale, offset = self._parameters_for_range(min, max)
            _ = self.scale.copy_(scale)
            if self.offset is not None:
                if offset is not None:
                    _ = self.offset.copy_(offset)
                else:
                    _ = self.offset.fill_(0.0)

    @property
    def effective_offset(self) -> torch.Tensor | None:
        """Getter for effective offset used in the quantization function (eventually-rounded)."""
        if self.round_offset and self.offset is not None:
            return round_ste(self.offset)
        return self.offset

    @property
    def effective_quantization_range(
        self,
    ) -> tuple[torch.Tensor | float | None, torch.Tensor | float | None]:
        """Getter for effective quantization range.

        The range is computed from the effective offset, taking into consideration
        the `round_offset` flag.

        Returns: `Tuple` of tensor or floats representing the minimum and maximum
            thresholds of the quantization range, respectively.

        """
        if self.has_uninitialized_params:
            return None, None
        return affine_quant.quantization_range(self.scale, self.effective_offset, self.num_bits)
