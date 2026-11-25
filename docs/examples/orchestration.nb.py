# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.16.4
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Getting Started with Orchestration
#
# Many quantization algorithms, such as GPTQ, improve a model one layer at a time. To do that,
# each layer needs data: for example, the inputs that the layer gets when the model runs on
# calibration data. Orchestration makes that data for you. You say which layers the algorithm
# changes and which data it needs, and give this to `ff.layerwise_optimize`. Orchestration then
# runs the model, collects the data, and calls the algorithm on each layer as soon as its data is
# ready.
#
# In this tutorial we go through the steps of writing an algorithm that quantizes a module after
# training (post-training quantization, PTQ), and we see how orchestration helps us run it:
#
# 1. A first algorithm that only reads the inputs of each layer.
# 2. What orchestration does behind the scenes.
# 3. Letting each layer see the changes made to the layers before it.
# 4. Separating "how to prepare the data" from "what to do with it".
# 5. Scaling to more calibration data by running in chunks.
# 6. The recipes of the algorithms that FastForward already has, such as GPTQ.

# %%
import warnings

import fastforward as ff
import torch

from fastforward._orchestration.registry import normalize
from fastforward._orchestration.trace import trace
from fastforward.orchestration import (
    AlgorithmSpec,
    FlowOp,
    Gradient,
    InputActivations,
    ModelOutputs,
)

from doc_helpers.orchestration import show_program

# torch.export warns about an API of its own; the warning is not about this tutorial.
warnings.filterwarnings("ignore", message=".*LeafSpec.*", category=FutureWarning)

D = 8


# A small MLP, for demonstration purposes: three linear layers with ReLUs between them.
class MLP(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = ff.nn.QuantizedLinear(D, D)
        self.fc2 = ff.nn.QuantizedLinear(D, D)
        self.fc3 = ff.nn.QuantizedLinear(D, D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc3(torch.relu(self.fc2(torch.relu(self.fc1(x)))))


ff.set_strict_quantization(False)
# No algorithm in this tutorial needs gradients.
torch.set_grad_enabled(False)

# The calibration data: 4 batches of 2 sequences with 3 tokens each.
torch.manual_seed(0)
data = [torch.randn(2, 3, D) for _ in range(4)]

# %% [markdown]
# `make_model` gives a new quantized model, so that each part of this tutorial starts from the
# same weights. It also adds a forward hook to each layer, so that we can see which layers run
# and if quantization is on in that call. Orchestration first records the structure of the model
# (a *trace*), and that runs the model too. So `make_model` makes the trace before it adds the
# hook, and the log shows only the run itself.

# %%
names: dict[torch.nn.Module, str] = {}


def log_run(layer, _args, _output):
    quantized = isinstance(
        layer.weight_quantizer(layer.weight), ff.quantized_tensor.QuantizedTensor
    )
    print(f"    run {names[layer]} (quantization {'on' if quantized else 'off'})")


def make_model():
    torch.manual_seed(0)
    model = MLP()

    config = ff.QuantizationConfig()
    config.add_rule(
        "**/[quantizer:parameter/weight]",
        ff.nn.LinearQuantizer,
        num_bits=4,
        symmetric=True,
        granularity=ff.PerTensor(),
    )
    config.initialize(model)
    with ff.range_setting.estimate_ranges(model, ff.range_setting.smoothed_minmax):
        model(data[0])

    graph = trace(model, data[0])
    for name, layer in model.named_children():
        names[layer] = name
        layer.register_forward_hook(log_run)
    return model, graph


# %% [markdown]
# ## A first algorithm
#
# An algorithm is a function that changes a layer of the model, and that can need data to do
# so. Our first algorithm, `look(module, inputs)`, changes nothing. It only prints what it gets.
#
# We must tell orchestration two things about `look`:
#
# - `module` is each `QuantizedLinear` layer of the model.
# - `inputs` is what that layer gets as input when the *original* model runs on the calibration
#   data. The original model is the full-precision model from before the run: quantization is
#   off, and each layer has the weights that it had before any algorithm changed them.
#
# An `AlgorithmSpec` holds this. `fn=look` is the function. `selector` finds the layers:
# `normalize(ff.nn.QuantizedLinear)` finds all layers of that type. `flows` is the list of data
# that the function gets, one item for each argument after `module`:
# `InputActivations("original")` is the input of the layer in the original model.
#
# `inputs` holds one item for each batch. Orchestration does not know ahead of time how a module
# is called. A module can be one layer, or a part of the model such as a decoder block, with many
# inputs that are only known when the model runs. So each item is the `(args, kwargs)` of one
# call of the module. `_unpack` takes the one input tensor of a linear layer out of it.


# %%
def _unpack(inputs):
    # Orchestration does not know the details of your data loader:
    # it always yields args, kwargs.
    args, kwargs = inputs
    return args[0]


def look(module, inputs):
    batch = _unpack(next(iter(inputs)))
    print(f"look({names[module]}): {len(inputs)} batches of shape {tuple(batch.shape)}")


spec = AlgorithmSpec(
    fn=look,
    selector=normalize(ff.nn.QuantizedLinear),
    flows=[InputActivations("original")],
)

model, graph = make_model()
ff.layerwise_optimize(model, data, spec, graph=graph)

# %% [markdown]
# Quantization is off in each call, because the algorithm asked for data of the original
# model. `look` gets all 4 batches of the input of each layer. But `look` can change the layer
# that it gets, for example its weights. So before orchestration calls `look(fc1)`, it first runs
# the calibration data through `fc1`, to collect the original output of `fc1`: that is the input
# of `fc2`. Then it calls `look(fc1)`, and does the same for `fc2`. No algorithm needs the output
# of `fc3`, so orchestration does not run `fc3` at all.
#
# ## Behind the scenes
#
# Before the run, orchestration makes a plan: a list of steps, in order. Each step runs a part
# of the model, calls the algorithm, or deletes data that no later step needs. Then it does the
# steps. In the code, this plan is the *program*, and each step is an *instruction*. Here are the
# instructions of the run above:

# %%
show_program(model, graph, spec)

# %% [markdown]
# This is the same order as in the log above. Each row is one step. The *instruction* column
# says what the step does. `CallModule` runs a layer on all batches, and the hook printed one
# line for each batch. `CallFunction` runs a function of the model, such as a ReLU. `RunDelegate`
# calls a function that orchestration got from you, here `look`. `DeleteRegisterEntries`
# deletes data after its last use, so orchestration keeps only the data that a later step still
# needs.
#
# The *target* column is what the step makes, changes or deletes, and the *reads* column is the
# data that it reads: `x` is the input of the model, and `relu` is the output of the first ReLU.
# The *model* column says which model the data comes from. So step 1 runs `fc1` on `x` in the
# original model, step 2 gives `x` to `look(fc1)`, and step 3 deletes `x`, because no later step
# reads it.
#
# ## Changing the layers
#
# Now the algorithm changes the layer: it adds 1 to the bias. It also prints the mean of its
# input, so that we can see if the change of an earlier layer arrives at the next layer.


# %%
def shift(module, inputs):
    mean = torch.cat([_unpack(batch) for batch in inputs]).mean()
    print(f"shift({names[module]}): input mean {mean:.3f}")
    module.bias += 1.0


original_spec = AlgorithmSpec(
    fn=shift,
    selector=normalize(ff.nn.QuantizedLinear),
    flows=[InputActivations("original")],
)

model, graph = make_model()
ff.layerwise_optimize(model, data, original_spec, graph=graph)

# %% [markdown]
# The original model is the model from before the run, so the new bias of `fc1` does not arrive
# at `fc2`. That is what an algorithm such as GPTQ needs: the full-precision data as the target
# to keep.
#
# ## Letting each layer see the changes before it
#
# An algorithm can also get data from the *quantized* model: the model as it is now.
# Quantization is on, and each layer that the algorithm already changed has its new weights. So
# the input of `fc2` now includes the change to `fc1`. To get this data, we change one word:
# `"original"` becomes `"quantized"`.

# %%
quantized_spec = AlgorithmSpec(
    fn=shift,
    selector=normalize(ff.nn.QuantizedLinear),
    flows=[InputActivations("quantized")],
)

model, graph = make_model()
ff.layerwise_optimize(model, data, quantized_spec, graph=graph)

# %% [markdown]
# The input mean of `fc1` is the same: it is the input of the model. But `fc2` and `fc3` now get
# a larger input mean, because the earlier layers have a new bias.
#
# The order of the log is now reversed. With the original model, orchestration first ran `fc1`
# and then called the algorithm on it. Now it first calls `shift(fc1)`, which changes `fc1`. Only
# then does it run `fc1` with quantization on, to make the quantized input of `fc2`. We did not
# write this order. Orchestration made it, from the one word that we changed. The program shows
# it:

# %%
show_program(model, graph, quantized_spec)

# %% [markdown]
# Compare it with the first program: the `RunDelegate` of `shift` on a layer now comes before
# the `CallModule` of that layer. For the original model, a layer runs *before* the algorithm can change it, so
# the data shows the model from before the run. For the quantized model, a layer runs *after* the
# algorithm has changed it, so the input of `fc2` includes the new bias of `fc1`.
#
# ## Separating the data preparation from the algorithm
#
# Until now, each algorithm got all batches of its data, and had to unpack and process them
# itself. But the important part of an algorithm is what it does with the layer. It often needs
# only one tensor that is made from the data, such as a mean. So we let the algorithm focus on
# that part, and give the data preparation to orchestration. You write the algorithm with the
# expectation that it gets a tensor, for example "a statistic of the input of the layer", and a
# second function makes that tensor from the batches.
#
# A `FlowOp` holds this second function and the data that it reads. It takes the place of the
# data in `flows`. The function gets the batches through its argument `activations`, and the
# algorithm gets what the function gives back. Our new `shift` adds this tensor to the bias.


# %%
def mean(activations):
    return torch.cat([_unpack(batch) for batch in activations]).mean()


def shift(module, statistic):
    print(f"shift({names[module]}): statistic {statistic:.3f}")
    module.bias += statistic


mean_spec = AlgorithmSpec(
    fn=shift,
    selector=normalize(ff.nn.QuantizedLinear),
    flows=[FlowOp(mean, activations=InputActivations("quantized"))],
)

model, graph = make_model()
ff.layerwise_optimize(model, data, mean_spec, graph=graph)

# %% [markdown]
# Now we want another statistic: the largest absolute value of the input, in place of the mean.
# We write a new function for it, and give it to the `FlowOp`. `shift` does not change.


# %%
def absmax(activations):
    return torch.cat([_unpack(batch) for batch in activations]).abs().max()


absmax_spec = AlgorithmSpec(
    fn=shift,
    selector=normalize(ff.nn.QuantizedLinear),
    flows=[FlowOp(absmax, activations=InputActivations("quantized"))],
)

model, graph = make_model()
ff.layerwise_optimize(model, data, absmax_spec, graph=graph)

# %% [markdown]
# The same is true for the data that the function reads. `InputActivations("original")` in the
# `FlowOp` gives the statistic of the original model, and `shift` again does not change. So the
# algorithm only says what it does with a tensor. The `FlowOp` says what that tensor is, and you
# can change it without a change to the algorithm. GPTQ is made in the same way: the algorithm
# works on a Hessian, and a `FlowOp` makes the Hessian from the inputs of the layer.
#
# The program shows the new step:

# %%
show_program(model, graph, absmax_spec)

# %% [markdown]
# Step 1 is new. It is also a `RunDelegate`: it makes the statistic `absmax(x)` from all batches
# of `x`, and in step 2 the algorithm reads only `absmax(x)`. This does not save memory yet: the
# batches are still in memory when the statistic is made, and here `x` stays even longer,
# because `fc1` needs it in step 4, after `shift` has changed the bias. But now that orchestration prepares the data, it can do more.
#
# ## Scaling to more calibration data
#
# Until now, orchestration had all batches in memory at the same time. With chunks, it runs the
# model on a few batches (a *chunk*), makes the statistics of that chunk, joins them with the
# statistics so far, and deletes the batches. Then it does the same for the next chunk. Only when
# all chunks are done does it call the algorithms. So between two chunks, orchestration keeps
# only the statistics, and no algorithm runs before the last chunk.
#
# That works only if orchestration can be sure of these points, for each algorithm:
#
# 1. **The algorithm gets only prepared data.** Orchestration keeps nothing else from one chunk
#    to the next, so an algorithm cannot get all batches. Each item in `flows` must be a `FlowOp`.
# 2. **Two statistics can be joined.** Orchestration must know how to join the statistic of a
#    chunk with the statistic of the chunks before it. The `FlowOp` must have a `combine`.
# 3. **The data comes from the original model.** Only `"original"` flows are possible. The
#    original model does not change during the run, so the data of all layers can be made in the
#    same pass over the chunks. The quantized input of `fc2` is different: it shows `fc1` after
#    `shift(fc1)`. But `shift(fc1)` needs the statistic of all chunks, so it can only run after the
#    last chunk. Only then can orchestration start to make the quantized input of `fc2`, and it
#    must send all chunks through the model again. So each layer would need its own pass over the
#    data, and a chunked run makes only one pass.
# 4. **A statistic is made from data, not from another statistic.** A statistic is not complete
#    until the last chunk, so a `FlowOp` cannot read another `FlowOp`.
#
# If a point is not true, the run stops with a `ValueError` before it starts.
#
# `absmax` agrees with all four points if we add a `combine`. The largest value of all data is
# the larger of the largest values of two parts, so `combine` is `torch.maximum`.
# `OrchestrationConfig(chunk_size=2)` then runs the model on 2 batches at a time. The algorithm
# does not change.

# %%
from fastforward.orchestration import OrchestrationConfig

chunked_spec = AlgorithmSpec(
    fn=shift,
    selector=normalize(ff.nn.QuantizedLinear),
    flows=[FlowOp(absmax, combine=torch.maximum, activations=InputActivations("original"))],
)
chunks = OrchestrationConfig(chunk_size=2)

model, graph = make_model()
ff.layerwise_optimize(model, data, chunked_spec, graph=graph, config=chunks)

# %% [markdown]
# The log now shows two rounds. In each round the model runs on 2 batches, and only after both
# rounds does `shift` run on each layer. The program shows the rounds: orchestration does all
# steps before `EndOfChunk` one time for each chunk, and the steps after it one time.

# %%
show_program(model, graph, chunked_spec, chunked=True)

# %% [markdown]
# The flow reads the original model here, because of point 3. With the quantized model, the run
# stops with an error:

# %%
quantized_chunks_spec = AlgorithmSpec(
    fn=shift,
    selector=normalize(ff.nn.QuantizedLinear),
    flows=[FlowOp(absmax, combine=torch.maximum, activations=InputActivations("quantized"))],
)

model, graph = make_model()
try:
    ff.layerwise_optimize(model, data, quantized_chunks_spec, graph=graph, config=chunks)
except ValueError as error:
    print(error)

# %% [markdown]
# Point 2 needs more work for some statistics. The mean of all data is not the mean of two
# means, if the parts have different sizes. So the function gives the sum and the count of the
# values in a chunk. `combine` adds the sums and the counts, and `finalize` divides the sum by the count,
# one time, after the last chunk. `shift` still gets one tensor: the mean.


# %%
def sum_and_count(activations):
    values = torch.cat([_unpack(batch) for batch in activations])
    return values.sum(), values.numel()


def add(totals, other):
    return totals[0] + other[0], totals[1] + other[1]


def divide(totals):
    return totals[0] / totals[1]


chunked_mean_spec = AlgorithmSpec(
    fn=shift,
    selector=normalize(ff.nn.QuantizedLinear),
    flows=[
        FlowOp(
            sum_and_count,
            combine=add,
            finalize=divide,
            activations=InputActivations("original"),
        )
    ],
)

model, graph = make_model()
ff.layerwise_optimize(model, data, chunked_mean_spec, graph=graph, config=chunks)

# %% [markdown]
# The means are the same as in the first run of `shift` on the original model, which had all
# batches in memory at the same time. Now the memory use depends on the size of a chunk, and not
# on the size of the calibration data. GPTQ gets its Hessian in the same way: each chunk adds
# to a sum, and `finalize` makes the Hessian.
#
# ## Algorithm recipes
#
# FastForward already has a number of algorithms in `ff.algorithms`. Each one is registered with
# `ff.orchestration.register`, which stores its selector and its flows. So you do not have to
# write an `AlgorithmSpec` for them: you give `ff.layerwise_optimize` the algorithm itself.
#
# ```python
# for algorithm in [
#     ff.algorithms.gptq,
#     ff.algorithms.adaround,
#     ff.algorithms.yaqa,
#     ff.algorithms.adascale,
#     ff.algorithms.adascale_hessian,
# ]:
#     ff.layerwise_optimize(model, data, algorithm)
# ```
#
# Each algorithm is made in the same way as `shift`: a function that changes a layer, a selector
# that finds the layers, and the data that the function needs. Below is how each one is defined.
# The data choice is the interesting part, because it sets the loss that the algorithm
# minimizes. We write `x` for the input of a layer in the original model, and `x'` for its input
# in the quantized model.
#
# ### GPTQ
#
# GPTQ works on a Hessian of the inputs of each layer. A `FlowOp` makes it in chunks: each chunk
# adds to a sum and a count, and `finalize` divides. The Hessian can come from `x` or from `x'`.
# With `x`, each layer keeps its own output on the original data, and all Hessians can be made in
# one pass. With `x'`, each layer sees the errors of the layers before it. The registered recipe
# uses `x`.


# %%
from fastforward.algorithms.hessian_calculation import (
    combine_hessians,
    finalize_hessian,
    hessian_settings,
    hessian_sum_and_count,
)


def hessian(activations):
    return FlowOp(
        hessian_sum_and_count,
        from_module=hessian_settings,
        combine=combine_hessians,
        finalize=finalize_hessian,
        activations=activations,
    )


gptq_spec = AlgorithmSpec(  # Hessian of x
    fn=ff.algorithms.gptq,
    selector=normalize((ff.nn.QuantizedLinear, ff.nn.QuantizedConv2d)),
    flows=[hessian(InputActivations("original"))],
)
gptq_quantized_spec = AlgorithmSpec(  # Hessian of x'
    fn=ff.algorithms.gptq,
    selector=normalize((ff.nn.QuantizedLinear, ff.nn.QuantizedConv2d)),
    flows=[hessian(InputActivations("quantized"))],
)

# %% [markdown]
# ### AdaRound
#
# AdaRound learns if each weight rounds up or down. It reads two flows: the inputs that make the
# target output of the original layer, and the inputs that the quantized layer runs on. Three
# choices make sense. `(x, x)` makes the quantized layer match the original layer on the original
# data. `(x', x')` does the same on the quantized data. `(x, x')` compares the quantized layer on
# `x'` with the original layer on `x`, so the layer also corrects the errors of the layers before
# it. The registered recipe uses `(x, x')`.

# %%
adaround_spec = AlgorithmSpec(  # (x, x')
    fn=ff.algorithms.adaround,
    selector=normalize((ff.nn.QuantizedLinear, ff.nn.QuantizedConv2d)),
    flows=[InputActivations("original"), InputActivations("quantized")],
)
adaround_original_spec = AlgorithmSpec(  # (x, x)
    fn=ff.algorithms.adaround,
    selector=normalize((ff.nn.QuantizedLinear, ff.nn.QuantizedConv2d)),
    flows=[InputActivations("original"), InputActivations("original")],
)
adaround_quantized_spec = AlgorithmSpec(  # (x', x')
    fn=ff.algorithms.adaround,
    selector=normalize((ff.nn.QuantizedLinear, ff.nn.QuantizedConv2d)),
    flows=[InputActivations("quantized"), InputActivations("quantized")],
)

# %% [markdown]
# ### AdaScale
#
# AdaScale learns a scale and a clip range for each weight. It reads the same two flows as
# AdaRound, so it has the same three choices. It changes a whole decoder layer of a Hugging Face
# causal language model, so its selector is an `mpath` query in place of a layer type. The
# registered recipe uses `(x, x')`.
#
# `adascale_hessian` learns the same parameters, but on one layer at a time, and on a Hessian in
# place of the batches. So it has the same two choices as GPTQ, and it can run on chunks. The
# registered recipe uses the Hessian of `x`.

# %%
adascale_spec = AlgorithmSpec(  # (x, x')
    fn=ff.algorithms.adascale,
    selector=normalize(ff.mpath.query("model/layers/*")),
    flows=[InputActivations("original"), InputActivations("quantized")],
)
adascale_original_spec = AlgorithmSpec(  # (x, x)
    fn=ff.algorithms.adascale,
    selector=normalize(ff.mpath.query("model/layers/*")),
    flows=[InputActivations("original"), InputActivations("original")],
)
adascale_quantized_spec = AlgorithmSpec(  # (x', x')
    fn=ff.algorithms.adascale,
    selector=normalize(ff.mpath.query("model/layers/*")),
    flows=[InputActivations("quantized"), InputActivations("quantized")],
)
adascale_hessian_spec = AlgorithmSpec(  # Hessian of x
    fn=ff.algorithms.adascale_hessian,
    selector=normalize(ff.nn.QuantizedLinear),
    flows=[hessian(InputActivations("original"))],
)
adascale_hessian_quantized_spec = AlgorithmSpec(  # Hessian of x'
    fn=ff.algorithms.adascale_hessian,
    selector=normalize(ff.nn.QuantizedLinear),
    flows=[hessian(InputActivations("quantized"))],
)

# %% [markdown]
# ### YAQA
#
# YAQA works on two Kronecker factors of the Hessian of the model loss, not of the layer output.
# Its `FlowOp` reads two flows: the original inputs `x` of the layer, and a `Gradient` of a loss
# on the outputs of the original model at the layer. A `combine` and a `finalize` let it run on
# chunks.

# %%
from fastforward.algorithms.yaqa import (
    calculate_kronecker_factors,
    combine_kronecker_factors,
    finalize_kronecker_factors,
    sampled_nll,
)

yaqa_factors = FlowOp(
    calculate_kronecker_factors,
    combine=combine_kronecker_factors,
    finalize=finalize_kronecker_factors,
    inputs=InputActivations("original"),
    gradients=Gradient(sampled_nll, logits=ModelOutputs("original")),
)
yaqa_spec = AlgorithmSpec(
    fn=ff.algorithms.yaqa,
    selector=normalize(ff.nn.QuantizedLinear),
    flows=[yaqa_factors],
)

# %% [markdown]
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
