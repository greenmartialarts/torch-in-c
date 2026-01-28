#include "ops.h"
#include "autograd.h"
#include <stdlib.h>
#include <stdio.h>
#include <assert.h>

static void attach_grad(Tensor* res, void (*backward)(Node*), Tensor* a, Tensor* b) {
    if (a->requires_grad || (b && b->requires_grad)) {
        res->requires_grad = true;
        Node* n = (Node*)malloc(sizeof(Node));
        n->backward = backward;
        n->inputs[0] = a;
        tensor_retain(a);
        if (b) {
            n->inputs[1] = b;
            tensor_retain(b);
            n->num_inputs = 2;
        } else {
            n->inputs[1] = NULL;
            n->num_inputs = 1;
        }
        n->output = res;
        // res doesn't need to retain itself for grad_fn output,
        // as grad_fn is owned by res.
        res->grad_fn = n;
    }
}

Tensor* tensor_add(Tensor* a, Tensor* b) {
    assert(a->size == b->size);
    Tensor* res = tensor_create(a->ndim, a->shape);
    for (size_t i = 0; i < a->size; i++) {
        res->data[i] = a->data[i] + b->data[i];
    }
    attach_grad(res, add_backward, a, b);
    return res;
}

Tensor* tensor_sub(Tensor* a, Tensor* b) {
    assert(a->size == b->size);
    Tensor* res = tensor_create(a->ndim, a->shape);
    for (size_t i = 0; i < a->size; i++) {
        res->data[i] = a->data[i] - b->data[i];
    }
    attach_grad(res, sub_backward, a, b);
    return res;
}

Tensor* tensor_mul(Tensor* a, Tensor* b) {
    assert(a->size == b->size);
    Tensor* res = tensor_create(a->ndim, a->shape);
    for (size_t i = 0; i < a->size; i++) {
        res->data[i] = a->data[i] * b->data[i];
    }
    attach_grad(res, mul_backward, a, b);
    return res;
}

Tensor* tensor_div(Tensor* a, Tensor* b) {
    assert(a->size == b->size);
    Tensor* res = tensor_create(a->ndim, a->shape);
    for (size_t i = 0; i < a->size; i++) {
        res->data[i] = a->data[i] / b->data[i];
    }
    attach_grad(res, div_backward, a, b);
    return res;
}

Tensor* tensor_matmul(Tensor* a, Tensor* b) {
    assert(a->ndim == 2 && b->ndim == 2);
    assert(a->shape[1] == b->shape[0]);

    int shape[2] = {a->shape[0], b->shape[1]};
    Tensor* res = tensor_create(2, shape);

    for (int i = 0; i < a->shape[0]; i++) {
        for (int j = 0; j < b->shape[1]; j++) {
            float sum = 0;
            for (int k = 0; k < a->shape[1]; k++) {
                sum += a->data[i * a->strides[0] + k] * b->data[k * b->strides[0] + j];
            }
            res->data[i * res->strides[0] + j] = sum;
        }
    }
    attach_grad(res, matmul_backward, a, b);
    return res;
}

Tensor* tensor_relu(Tensor* a) {
    Tensor* res = tensor_create(a->ndim, a->shape);
    for (size_t i = 0; i < a->size; i++) {
        res->data[i] = a->data[i] > 0 ? a->data[i] : 0;
    }
    attach_grad(res, relu_backward, a, NULL);
    return res;
}

#include <math.h>

float tensor_norm(Tensor* a) {
    float sum = 0;
    for (size_t i = 0; i < a->size; i++) {
        sum += a->data[i] * a->data[i];
    }
    return sqrtf(sum);
}
