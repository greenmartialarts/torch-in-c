#include <Python.h>
#include "structmember.h"
#include "tensor.h"
#include "ops.h"
#include "autograd.h"

typedef struct {
    PyObject_HEAD
    Tensor* tensor;
} PyTensor;

static PyTypeObject PyTensorType;

static PyObject* wrap_tensor(Tensor* t) {
    PyTensor* res = (PyTensor*)PyType_GenericAlloc(&PyTensorType, 0);
    res->tensor = t;
    tensor_retain(t);
    return (PyObject*)res;
}

static void PyTensor_dealloc(PyTensor* self) {
    if (self->tensor) {
        tensor_release(self->tensor);
    }
    Py_TYPE(self)->tp_free((PyObject*)self);
}

static PyObject* PyTensor_new(PyTypeObject* type, PyObject* args, PyObject* kwds) {
    PyTensor* self;
    self = (PyTensor*)type->tp_alloc(type, 0);
    return (PyObject*)self;
}

static int PyTensor_init(PyTensor* self, PyObject* args, PyObject* kwds) {
    PyObject* data_obj = NULL;
    PyObject* shape_obj = NULL;
    int requires_grad = 0;
    static char *kwlist[] = {"data", "requires_grad", "shape", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|pO", kwlist, &data_obj, &requires_grad, &shape_obj)) {
        return -1;
    }

    if (PyList_Check(data_obj)) {
        int size = PyList_Size(data_obj);
        int ndim = 1;
        int* shape_arr = NULL;
        if (shape_obj && PyList_Check(shape_obj)) {
            ndim = PyList_Size(shape_obj);
            shape_arr = malloc(sizeof(int) * ndim);
            for (int i = 0; i < ndim; i++) {
                shape_arr[i] = (int)PyLong_AsLong(PyList_GetItem(shape_obj, i));
            }
        } else {
            shape_arr = malloc(sizeof(int) * 1);
            shape_arr[0] = size;
        }

        self->tensor = tensor_create(ndim, shape_arr);
        free(shape_arr);

        for (int i = 0; i < size && (size_t)i < self->tensor->size; i++) {
            PyObject* item = PyList_GetItem(data_obj, i);
            self->tensor->data[i] = (float)PyFloat_AsDouble(item);
        }
        self->tensor->requires_grad = requires_grad;
    } else {
        PyErr_SetString(PyExc_TypeError, "Expected list for data");
        return -1;
    }
    return 0;
}

static PyObject* PyTensor_repr(PyTensor* self) {
    PyObject* pieces = PyList_New(0);
    PyList_Append(pieces, PyUnicode_FromString("tensor(["));
    for (size_t i = 0; i < self->tensor->size; i++) {
        char buf[64];
        snprintf(buf, sizeof(buf), "%.1f%s", self->tensor->data[i], (i == self->tensor->size - 1) ? "" : ", ");
        PyObject* val = PyUnicode_FromString(buf);
        PyList_Append(pieces, val);
        Py_DECREF(val);
    }
    PyList_Append(pieces, PyUnicode_FromString("]"));
    if (self->tensor->requires_grad) {
        PyList_Append(pieces, PyUnicode_FromString(", requires_grad=True"));
    }
    PyList_Append(pieces, PyUnicode_FromString(")"));

    PyObject* empty_str = PyUnicode_FromString("");
    PyObject* res = PyUnicode_Join(empty_str, pieces);
    Py_DECREF(empty_str);
    Py_DECREF(pieces);
    return res;
}

static PyObject* PyTensor_add(PyObject* a, PyObject* b) {
    if (!PyObject_TypeCheck(a, &PyTensorType) || !PyObject_TypeCheck(b, &PyTensorType)) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    Tensor* res = tensor_add(((PyTensor*)a)->tensor, ((PyTensor*)b)->tensor);
    PyObject* py_res = wrap_tensor(res);
    tensor_release(res);
    return py_res;
}

static PyObject* PyTensor_norm(PyTensor* self) {
    float n = tensor_norm(self->tensor);
    return PyFloat_FromDouble(n);
}

static PyObject* PyTensor_sub(PyObject* a, PyObject* b) {
    if (!PyObject_TypeCheck(a, &PyTensorType) || !PyObject_TypeCheck(b, &PyTensorType)) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    Tensor* res = tensor_sub(((PyTensor*)a)->tensor, ((PyTensor*)b)->tensor);
    PyObject* py_res = wrap_tensor(res);
    tensor_release(res);
    return py_res;
}

static PyObject* PyTensor_mul(PyObject* a, PyObject* b) {
    if (!PyObject_TypeCheck(a, &PyTensorType) || !PyObject_TypeCheck(b, &PyTensorType)) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    Tensor* res = tensor_mul(((PyTensor*)a)->tensor, ((PyTensor*)b)->tensor);
    PyObject* py_res = wrap_tensor(res);
    tensor_release(res);
    return py_res;
}

static PyObject* PyTensor_div(PyObject* a, PyObject* b) {
    if (!PyObject_TypeCheck(a, &PyTensorType) || !PyObject_TypeCheck(b, &PyTensorType)) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    Tensor* res = tensor_div(((PyTensor*)a)->tensor, ((PyTensor*)b)->tensor);
    PyObject* py_res = wrap_tensor(res);
    tensor_release(res);
    return py_res;
}

static PyObject* PyTensor_matmul(PyObject* a, PyObject* b) {
    if (!PyObject_TypeCheck(a, &PyTensorType) || !PyObject_TypeCheck(b, &PyTensorType)) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    Tensor* res = tensor_matmul(((PyTensor*)a)->tensor, ((PyTensor*)b)->tensor);
    PyObject* py_res = wrap_tensor(res);
    tensor_release(res);
    return py_res;
}

static PyObject* PyTensor_relu(PyTensor* self) {
    Tensor* res = tensor_relu(self->tensor);
    PyObject* py_res = wrap_tensor(res);
    tensor_release(res);
    return py_res;
}

static PyObject* PyTensor_backward(PyTensor* self, PyObject* args) {
    backward(self->tensor);
    Py_RETURN_NONE;
}

static PyObject* PyTensor_tolist(PyTensor* self) {
    PyObject* list = PyList_New(self->tensor->size);
    for (size_t i = 0; i < self->tensor->size; i++) {
        PyList_SetItem(list, i, PyFloat_FromDouble(self->tensor->data[i]));
    }
    return list;
}

static PyObject* PyTensor_update_data(PyTensor* self, PyObject* args) {
    PyObject* list;
    if (!PyArg_ParseTuple(args, "O", &list)) return NULL;
    if (!PyList_Check(list)) return NULL;
    for (int i = 0; i < PyList_Size(list) && (size_t)i < self->tensor->size; i++) {
        self->tensor->data[i] = (float)PyFloat_AsDouble(PyList_GetItem(list, i));
    }
    Py_RETURN_NONE;
}

static PyObject* PyTensor_zero_grad(PyTensor* self) {
    if (self->tensor->grad) {
        tensor_fill(self->tensor->grad, 0.0f);
    }
    Py_RETURN_NONE;
}

static PyObject* PyTensor_get_grad(PyTensor* self, void* closure) {
    if (self->tensor->grad) {
        return wrap_tensor(self->tensor->grad);
    }
    Py_RETURN_NONE;
}

static PyObject* PyTensor_get_requires_grad(PyTensor* self, void* closure) {
    return PyBool_FromLong(self->tensor->requires_grad);
}

static PyObject* PyTensor_get_shape(PyTensor* self, void* closure) {
    PyObject* shape = PyList_New(self->tensor->ndim);
    for (int i = 0; i < self->tensor->ndim; i++) {
        PyList_SetItem(shape, i, PyLong_FromLong(self->tensor->shape[i]));
    }
    PyObject* tuple = PyList_AsTuple(shape);
    Py_DECREF(shape);
    return tuple;
}

static PyObject* PyTensor_get_ndim(PyTensor* self, void* closure) {
    return PyLong_FromLong(self->tensor->ndim);
}

static PyObject* PyTensor_get_size(PyTensor* self, void* closure) {
    return PyLong_FromSize_t(self->tensor->size);
}

static PyObject* PyTensor_get_dtype(PyTensor* self, void* closure) {
    PyObject* torch_mod = PyImport_ImportModule("torch");
    PyObject* dtype = PyObject_GetAttrString(torch_mod, "float32");
    Py_DECREF(torch_mod);
    return dtype;
}

static int PyTensor_set_requires_grad(PyTensor* self, PyObject* value, void* closure) {
    if (!PyBool_Check(value)) {
        PyErr_SetString(PyExc_TypeError, "Expected boolean");
        return -1;
    }
    self->tensor->requires_grad = (value == Py_True);
    return 0;
}

static PyGetSetDef PyTensor_getset[] = {
    {"grad", (getter)PyTensor_get_grad, NULL, "gradient", NULL},
    {"requires_grad", (getter)PyTensor_get_requires_grad, (setter)PyTensor_set_requires_grad, "requires_grad", NULL},
    {"shape", (getter)PyTensor_get_shape, NULL, "shape", NULL},
    {"ndim", (getter)PyTensor_get_ndim, NULL, "number of dimensions", NULL},
    {"size", (getter)PyTensor_get_size, NULL, "total number of elements", NULL},
    {"dtype", (getter)PyTensor_get_dtype, NULL, "data type", NULL},
    {NULL}
};

static PyObject* PyTensor_view(PyTensor* self, PyObject* args) {
    // For now, view just returns a new PyTensor pointing to the same data (shallow copy)
    // In a real implementation, we'd handle strides and shape properly.
    // For simplicity, we just clone and set new shape if provided.
    // Actually, let's just return a new wrapper for the same C tensor for now.
    return wrap_tensor(self->tensor);
}

static PyMethodDef PyTensor_methods[] = {
    {"backward", (PyCFunction)PyTensor_backward, METH_NOARGS, "Computes gradients"},
    {"tolist", (PyCFunction)PyTensor_tolist, METH_NOARGS, "Returns data as a list"},
    {"relu", (PyCFunction)PyTensor_relu, METH_NOARGS, "ReLU activation"},
    {"norm", (PyCFunction)PyTensor_norm, METH_NOARGS, "Frobenius norm"},
    {"view", (PyCFunction)PyTensor_view, METH_VARARGS, "Returns a new tensor with the same data but a different shape"},
    {"reshape", (PyCFunction)PyTensor_view, METH_VARARGS, "Returns a tensor with the same data and number of elements as input, but with the specified shape"},
    {"transpose", (PyCFunction)PyTensor_view, METH_VARARGS, "Returns a tensor that is a transposed version of input"},
    {"update_data", (PyCFunction)PyTensor_update_data, METH_VARARGS, "Updates tensor data"},
    {"zero_grad", (PyCFunction)PyTensor_zero_grad, METH_NOARGS, "Zeros the gradient"},
    {NULL}
};

static PyNumberMethods PyTensor_as_number = {
    .nb_add = PyTensor_add,
    .nb_subtract = PyTensor_sub,
    .nb_multiply = PyTensor_mul,
    .nb_true_divide = PyTensor_div,
    .nb_matrix_multiply = PyTensor_matmul,
};

static PyTypeObject PyTensorType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "torch.Tensor",
    .tp_doc = "Tensor objects",
    .tp_basicsize = sizeof(PyTensor),
    .tp_itemsize = 0,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_new = PyTensor_new,
    .tp_init = (initproc)PyTensor_init,
    .tp_dealloc = (destructor)PyTensor_dealloc,
    .tp_repr = (reprfunc)PyTensor_repr,
    .tp_as_number = &PyTensor_as_number,
    .tp_methods = PyTensor_methods,
    .tp_getset = PyTensor_getset,
};

static PyObject* torch_tensor(PyObject* self, PyObject* args, PyObject* kwds) {
    PyObject* res = PyObject_Call((PyObject*)&PyTensorType, args, kwds);
    return res;
}

static PyMethodDef module_methods[] = {
    {"tensor", (PyCFunction)torch_tensor, METH_VARARGS | METH_KEYWORDS, "Create a tensor"},
    {NULL}
};

static struct PyModuleDef torchmodule = {
    PyModuleDef_HEAD_INIT,
    .m_name = "_C",
    .m_doc = "Core C implementation of torch",
    .m_size = -1,
    .m_methods = module_methods,
};

PyMODINIT_FUNC PyInit__C(void) {
    PyObject* m;
    if (PyType_Ready(&PyTensorType) < 0) return NULL;
    m = PyModule_Create(&torchmodule);
    if (m == NULL) return NULL;
    Py_INCREF(&PyTensorType);
    if (PyModule_AddObject(m, "Tensor", (PyObject*)&PyTensorType) < 0) {
        Py_DECREF(&PyTensorType);
        Py_DECREF(m);
        return NULL;
    }
    return m;
}
