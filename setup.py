from setuptools import setup, Extension, find_packages

_C = Extension(
    'torch._C',
    sources=['src/python_bindings.c', 'src/tensor.c', 'src/ops.c', 'src/autograd.c'],
    include_dirs=['src'],
)

setup(
    name='torch',
    version='0.1',
    packages=find_packages(),
    ext_modules=[_C],
)
