from ._C import *
import torch.nn as nn
import torch.optim as optim
class dtype: pass
float32 = dtype()
float64 = dtype()
int32 = dtype()
int64 = dtype()
class device: pass
class layout: pass
strided = layout()
class Size(tuple): pass
class Storage: pass
class finfo: pass
class iinfo: pass
class _MetaDevice: pass
meta = _MetaDevice()
class _ComplexNumbers: pass
complex = _ComplexNumbers()
class _Quantization: pass
quantization = _Quantization()
class _NamedTensors: pass
named_tensors = _NamedTensors()
class _TorchEnvVars: pass
env_vars = _TorchEnvVars()
from . import __config__, __future__, _logging
