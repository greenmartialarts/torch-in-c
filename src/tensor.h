#ifndef TENSOR_H
#define TENSOR_H

#include <stddef.h>
#include <stdbool.h>

struct Node;

typedef struct Tensor {
    float* data;
    int* shape;
    int* strides;
    int ndim;
    size_t size;
    struct Tensor* grad;
    bool requires_grad;
    struct Node* grad_fn;
    int ref_count;
    bool visited;
} Tensor;

Tensor* tensor_create(int ndim, int* shape);
void tensor_retain(Tensor* t);
void tensor_release(Tensor* t);
void tensor_fill(Tensor* t, float value);
void tensor_print(Tensor* t);

#endif
