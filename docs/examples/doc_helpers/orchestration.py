# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear

"""Helpers for the orchestration tutorial: a short printout of the program of a run."""

import html

import torch

from fastforward._orchestration import registry
from fastforward._orchestration.data_flow import ORIGINAL, QUANTIZED
from fastforward._orchestration.graph_module import (
    AttributeRef,
    FlowOpRef,
    GraphModule,
    NamedRef,
    reduce_resolution,
)
from fastforward._orchestration.instruction_engine import (
    Call,
    DeleteRegisterEntries,
    EndOfChunk,
    InstructionPasses,
    RunDelegate,
    lifetime_management_pass,
)
from fastforward._orchestration.scheduler import schedule
from typing_extensions import override


def ref_name(ref: object) -> str:
    """A short name for a value in the program."""
    if isinstance(ref, NamedRef):
        return ref.name.removesuffix("_call_function")
    if isinstance(ref, FlowOpRef):
        reads = ", ".join(ref_name(read) for plan in ref.inputs for read in plan.refs())
        return f"{ref.op.fn.__name__}({reads})"
    if isinstance(ref, AttributeRef):
        return f"{ref_name(ref.reference)}[{ref.attribute!r}]"
    return repr(ref)


def stream(context: object) -> str:
    """The name of the flow that a context runs: "original" or "quantized"."""
    if context is ORIGINAL.context:
        return "original"
    if context is QUANTIZED.context:
        return "quantized"
    return context.__name__  # type: ignore[attr-defined]


def describe(instruction: object, names: dict[torch.nn.Module, str]) -> tuple[str, ...]:
    """The columns of an instruction: its type, target, reads and model.

    `names` maps each module to its name in the model.
    """
    kind = type(instruction).__name__
    match instruction:
        case Call():
            reads = ", ".join(ref_name(ref) for ref in instruction.args)
            return kind, ref_name(instruction.target), reads, stream(instruction.context)
        case RunDelegate():
            reads = ", ".join(
                ref_name(ref) for bundle in instruction.bundles for ref in bundle.args
            )
            if instruction.module is None:
                target = ", ".join(sorted({ref_name(ref) for ref, _ in instruction.targets}))
            else:
                name = getattr(instruction.fn, "__name__", "algorithm")
                target = f"{name}({names[instruction.module]})"
            models = ", ".join(sorted({stream(bundle.context) for bundle in instruction.bundles}))
            return kind, target, reads, models
        case DeleteRegisterEntries():
            freed = ", ".join(sorted({ref_name(ref) for ref, _ in instruction.targets}))
            return kind, freed, "", ""
    return (kind,)


class ProgramTable:
    """A program as a table, one row for each instruction.

    A notebook shows it as an HTML table, and `repr` gives it as aligned text. The
    `EndOfChunk` row stands out, because it splits the steps that run for each chunk from the
    steps that run one time.
    """

    header = ("step", "instruction", "target", "reads", "model")
    end_of_chunk_note = "the steps above run for each chunk, the steps below run one time"

    def __init__(self, rows: list[tuple[str, ...]]) -> None:
        self.rows = [row + ("",) * (len(self.header) - len(row)) for row in rows]

    @staticmethod
    def is_end_of_chunk(row: tuple[str, ...]) -> bool:
        return row[1] == EndOfChunk.__name__

    @override
    def __repr__(self) -> str:
        table = [self.header, *self.rows]
        widths = [max(len(row[column]) for row in table) for column in range(len(self.header))]
        rule = "  ".join("-" * width for width in widths)
        double_rule = "  ".join("=" * width for width in widths)

        def line(row: tuple[str, ...]) -> str:
            cells = [row[0].rjust(widths[0])]
            cells += [cell.ljust(width) for cell, width in zip(row[1:], widths[1:])]
            return "  ".join(cells).rstrip()

        lines = [line(self.header), rule]
        for row in self.rows:
            if self.is_end_of_chunk(row):
                end = f"{row[0].rjust(widths[0])}  {row[1]}: {self.end_of_chunk_note}"
                lines += [double_rule, end, double_rule]
            else:
                lines.append(line(row))
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        def cells(row: tuple[str, ...]) -> str:
            return "".join(
                f"<td><code>{html.escape(cell)}</code></td>" if cell else "<td></td>"
                for cell in row
            )

        def end_of_chunk(row: tuple[str, ...]) -> str:
            note = f"<strong><code>{row[1]}</code></strong>: {self.end_of_chunk_note}"
            return (
                '<tr style="border-top: 2px solid; border-bottom: 2px solid">'
                f"<td><code>{row[0]}</code></td>"
                f'<td colspan="{len(self.header) - 1}">{note}</td></tr>'
            )

        head = f"<tr>{''.join(f'<th>{name}</th>' for name in self.header)}</tr>"
        body = "".join(
            end_of_chunk(row) if self.is_end_of_chunk(row) else f"<tr>{cells(row)}</tr>"
            for row in self.rows
        )
        return f"<table><thead>{head}</thead><tbody>{body}</tbody></table>"


def show_program(
    model: torch.nn.Module,
    graph: GraphModule,
    spec: registry.AlgorithmSpec,
    *,
    chunked: bool = False,
) -> ProgramTable:
    """The program that `layerwise_optimize` runs for `spec`, as a table.

    Set `chunked` for the program of a run with `OrchestrationConfig(chunk_size=...)`.
    """
    graph, specs = reduce_resolution(graph, registry.resolve(model, specs=[spec]))
    names = {module: name for name, module in model.named_modules()}
    program = InstructionPasses.apply(
        schedule(graph, specs, chunked=chunked), [lifetime_management_pass]
    )
    return ProgramTable([
        (str(step), *describe(instruction, names))
        for step, instruction in enumerate(program.instructions, start=1)
    ])
