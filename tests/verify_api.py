import torch
import torch.nn
import torch.nn.functional
import torch.amp
import torch.autograd
import torch.library
import torch.accelerator
import torch.cpu
import torch.cuda
import torch.cuda.memory
import torch.mps
import torch.xpu
import torch.mtia
import torch.mtia.memory
import torch.mtia.mtia_graph
import torch.backends
import torch.export
import torch.distributed
import torch.distributed.tensor
import torch.distributed.algorithms.join
import torch.distributed.elastic
import torch.distributed.fsdp
import torch.distributed.fsdp.fully_shard
import torch.distributed.tensor.parallel
import torch.distributed.optim
import torch.distributed.pipelining
import torch.distributed._symmetric_memory
import torch.distributed.checkpoint
import torch.distributions
import torch.compiler
import torch.fft
import torch.func
import torch.futures
import torch.fx
import torch.fx.experimental
import torch.hub
import torch.jit
import torch.linalg
import torch.monitor
import torch.signal
import torch.special
import torch.overrides
import torch.nativert
import torch.package
import torch.profiler
import torch.nn.init
import torch.nn.attention
import torch.onnx
import torch.optim
import torch.random
import torch.masked
import torch.nested
import torch.sparse
import torch.testing
import torch.utils
import torch.utils.collect_env
import torch.utils.flop_counter
import torch.utils.hipify.hipify_python
import torch.utils.benchmark
import torch.utils.checkpoint
import torch.utils.cpp_extension
import torch.utils.data
import torch.utils.deterministic
import torch.utils.jit
import torch.utils.dlpack
import torch.utils.mobile_optimizer
import torch.utils.model_zoo
import torch.utils.tensorboard
import torch.utils.module_tracker

features = [
    "torch", "torch.nn", "torch.nn.functional", "torch.Tensor", "torch.dtype", "torch.device", "torch.layout",
    "torch.amp", "torch.autograd", "torch.library", "torch.accelerator", "torch.cpu", "torch.cuda",
    "torch.cuda.memory", "torch.mps", "torch.xpu", "torch.mtia", "torch.mtia.memory", "torch.mtia.mtia_graph",
    "torch.meta", "torch.backends", "torch.export", "torch.distributed", "torch.distributed.tensor",
    "torch.distributed.algorithms.join", "torch.distributed.elastic", "torch.distributed.fsdp",
    "torch.distributed.fsdp.fully_shard", "torch.distributed.tensor.parallel", "torch.distributed.optim",
    "torch.distributed.pipelining", "torch.distributed._symmetric_memory", "torch.distributed.checkpoint",
    "torch.distributions", "torch.compiler", "torch.fft", "torch.func", "torch.futures", "torch.fx",
    "torch.fx.experimental", "torch.hub", "torch.jit", "torch.linalg", "torch.monitor", "torch.signal",
    "torch.special", "torch.overrides", "torch.nativert", "torch.package", "torch.profiler", "torch.nn.init",
    "torch.nn.attention", "torch.onnx", "torch.optim", "torch.complex", "torch.distributed.DDPCommunicationHooks",
    "torch.quantization", "torch.distributed.rpc", "torch.random", "torch.masked", "torch.nested", "torch.Size",
    "torch.sparse", "torch.Storage", "torch.testing", "torch.utils", "torch.utils.collect_env",
    "torch.utils.flop_counter", "torch.utils.hipify.hipify_python", "torch.utils.benchmark",
    "torch.utils.checkpoint", "torch.utils.cpp_extension", "torch.utils.data", "torch.utils.deterministic",
    "torch.utils.jit", "torch.utils.dlpack", "torch.utils.mobile_optimizer", "torch.utils.model_zoo",
    "torch.utils.tensorboard", "torch.utils.module_tracker", "torch.finfo", "torch.iinfo", "torch.named_tensors",
    "torch.__config__", "torch.__future__", "torch._logging", "torch.env_vars"
]

missing = []
for f in features:
    try:
        parts = f.split('.')
        obj = torch
        if parts[0] == 'torch':
            for part in parts[1:]:
                obj = getattr(obj, part)
        print(f"OK: {f}")
    except AttributeError:
        missing.append(f)
        print(f"MISSING: {f}")

if missing:
    print(f"\n{len(missing)} features missing out of {len(features)}")
    for m in missing:
        print(f"  - {m}")
else:
    print("\nAll features found!")
