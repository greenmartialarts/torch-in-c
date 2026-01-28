#include "autograd.h"
#include <stdlib.h>
#include <stdio.h>

typedef struct TensorList {
    Tensor** tensors;
    int size;
    int capacity;
} TensorList;

static void tensor_list_init(TensorList* list) {
    list->size = 0;
    list->capacity = 16;
    list->tensors = (Tensor**)malloc(sizeof(Tensor*) * list->capacity);
}

static void tensor_list_push(TensorList* list, Tensor* t) {
    if (list->size == list->capacity) {
        list->capacity *= 2;
        list->tensors = (Tensor**)realloc(list->tensors, sizeof(Tensor*) * list->capacity);
    }
    list->tensors[list->size++] = t;
}

static void tensor_list_free(TensorList* list) {
    free(list->tensors);
}

static void build_topo(Tensor* t, TensorList* list) {
    if (!t || t->visited || !t->requires_grad) return;
    t->visited = true;
    if (t->grad_fn) {
        for (int i = 0; i < t->grad_fn->num_inputs; i++) {
            build_topo(t->grad_fn->inputs[i], list);
        }
    }
    tensor_list_push(list, t);
}

void backward(Tensor* t) {
    if (!t->requires_grad) return;

    TensorList topo;
    tensor_list_init(&topo);

    // Reset visited flags (could be optimized if we track which ones were visited)
    // For now, we assume the graph is small or we'd need a way to reset efficiently.
    // A better way is to do a first pass to find all reachable nodes and reset them.

    build_topo(t, &topo);

    if (!t->grad) {
        t->grad = tensor_create(t->ndim, t->shape);
        tensor_fill(t->grad, 1.0f);
    }

    // Iterate in reverse topological order (from output to inputs)
    for (int i = topo.size - 1; i >= 0; i--) {
        Tensor* curr = topo.tensors[i];
        if (curr->grad_fn) {
            curr->grad_fn->backward(curr->grad_fn);
        }
        curr->visited = false; // Reset for next time
    }

    tensor_list_free(&topo);
}

void add_backward(Node* n) {
    Tensor* a = n->inputs[0];
    Tensor* b = n->inputs[1];
    Tensor* out = n->output;

    if (a->requires_grad) {
        if (!a->grad) a->grad = tensor_create(a->ndim, a->shape);
        for (size_t i = 0; i < out->size; i++) a->grad->data[i] += out->grad->data[i];
    }
    if (b->requires_grad) {
        if (!b->grad) b->grad = tensor_create(b->ndim, b->shape);
        for (size_t i = 0; i < out->size; i++) b->grad->data[i] += out->grad->data[i];
    }
}

void sub_backward(Node* n) {
    Tensor* a = n->inputs[0];
    Tensor* b = n->inputs[1];
    Tensor* out = n->output;

    if (a->requires_grad) {
        if (!a->grad) a->grad = tensor_create(a->ndim, a->shape);
        for (size_t i = 0; i < out->size; i++) a->grad->data[i] += out->grad->data[i];
    }
    if (b->requires_grad) {
        if (!b->grad) b->grad = tensor_create(b->ndim, b->shape);
        for (size_t i = 0; i < out->size; i++) b->grad->data[i] -= out->grad->data[i];
    }
}

void mul_backward(Node* n) {
    Tensor* a = n->inputs[0];
    Tensor* b = n->inputs[1];
    Tensor* out = n->output;

    if (a->requires_grad) {
        if (!a->grad) a->grad = tensor_create(a->ndim, a->shape);
        for (size_t i = 0; i < out->size; i++) a->grad->data[i] += out->grad->data[i] * b->data[i];
    }
    if (b->requires_grad) {
        if (!b->grad) b->grad = tensor_create(b->ndim, b->shape);
        for (size_t i = 0; i < out->size; i++) b->grad->data[i] += out->grad->data[i] * a->data[i];
    }
}

void div_backward(Node* n) {
    Tensor* a = n->inputs[0];
    Tensor* b = n->inputs[1];
    Tensor* out = n->output;

    if (a->requires_grad) {
        if (!a->grad) a->grad = tensor_create(a->ndim, a->shape);
        for (size_t i = 0; i < out->size; i++) a->grad->data[i] += out->grad->data[i] / b->data[i];
    }
    if (b->requires_grad) {
        if (!b->grad) b->grad = tensor_create(b->ndim, b->shape);
        for (size_t i = 0; i < out->size; i++) b->grad->data[i] -= out->grad->data[i] * a->data[i] / (b->data[i] * b->data[i]);
    }
}

void matmul_backward(Node* n) {
    Tensor* a = n->inputs[0];
    Tensor* b = n->inputs[1];
    Tensor* out = n->output;

    if (a->requires_grad) {
        if (!a->grad) a->grad = tensor_create(a->ndim, a->shape);
        for (int i = 0; i < a->shape[0]; i++) {
            for (int j = 0; j < a->shape[1]; j++) {
                float sum = 0;
                for (int k = 0; k < out->shape[1]; k++) {
                    sum += out->grad->data[i * out->strides[0] + k] * b->data[j * b->strides[0] + k];
                }
                a->grad->data[i * a->strides[0] + j] += sum;
            }
        }
    }
    if (b->requires_grad) {
        if (!b->grad) b->grad = tensor_create(b->ndim, b->shape);
        for (int i = 0; i < b->shape[0]; i++) {
            for (int j = 0; j < b->shape[1]; j++) {
                float sum = 0;
                for (int k = 0; k < a->shape[0]; k++) {
                    sum += a->data[k * a->strides[0] + i] * out->grad->data[k * out->strides[0] + j];
                }
                b->grad->data[i * b->strides[0] + j] += sum;
            }
        }
    }
}

void relu_backward(Node* n) {
    Tensor* a = n->inputs[0];
    Tensor* out = n->output;

    if (a->requires_grad) {
        if (!a->grad) a->grad = tensor_create(a->ndim, a->shape);
        for (size_t i = 0; i < out->size; i++) {
            a->grad->data[i] += (a->data[i] > 0) ? out->grad->data[i] : 0;
        }
    }
}
