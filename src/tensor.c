#include "tensor.h"
#include "autograd.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

Tensor* tensor_create(int ndim, int* shape) {
    Tensor* t = (Tensor*)malloc(sizeof(Tensor));
    t->ndim = ndim;
    t->shape = (int*)malloc(sizeof(int) * ndim);
    t->strides = (int*)malloc(sizeof(int) * ndim);
    t->size = 1;
    for (int i = 0; i < ndim; i++) {
        t->shape[i] = shape[i];
        t->size *= shape[i];
    }

    int stride = 1;
    for (int i = ndim - 1; i >= 0; i--) {
        t->strides[i] = stride;
        stride *= t->shape[i];
    }

    t->data = (float*)calloc(t->size, sizeof(float));
    t->grad = NULL;
    t->requires_grad = false;
    t->grad_fn = NULL;
    t->ref_count = 1;
    t->visited = false;
    return t;
}

void tensor_retain(Tensor* t) {
    if (t) t->ref_count++;
}

void tensor_release(Tensor* t) {
    if (!t) return;
    t->ref_count--;
    if (t->ref_count == 0) {
        if (t->data) free(t->data);
        if (t->shape) free(t->shape);
        if (t->strides) free(t->strides);
        if (t->grad) tensor_release(t->grad);
        // Note: grad_fn management might be more complex if it has circular refs
        // For now, let's keep it simple.
        if (t->grad_fn) {
            for (int i = 0; i < t->grad_fn->num_inputs; i++) {
                tensor_release(t->grad_fn->inputs[i]);
            }
            free(t->grad_fn);
        }
        free(t);
    }
}

void tensor_fill(Tensor* t, float value) {
    for (size_t i = 0; i < t->size; i++) {
        t->data[i] = value;
    }
}

void tensor_print(Tensor* t) {
    printf("Tensor(shape=[");
    for (int i = 0; i < t->ndim; i++) {
        printf("%d%s", t->shape[i], (i == t->ndim - 1) ? "" : ", ");
    }
    printf("], data=[");
    for (size_t i = 0; i < t->size && i < 10; i++) {
        printf("%.4f%s", t->data[i], (i == t->size - 1 || i == 9) ? "" : ", ");
    }
    if (t->size > 10) printf("...");
    printf("])\n");
}
