#ifndef AUTOGRAD_H
#define AUTOGRAD_H

#include "tensor.h"

typedef struct Node {
    void (*backward)(struct Node*);
    Tensor* inputs[2];
    Tensor* output;
    int num_inputs;
} Node;

void backward(Tensor* t);

// Internal backward functions
void add_backward(Node* n);
void sub_backward(Node* n);
void mul_backward(Node* n);
void div_backward(Node* n);
void matmul_backward(Node* n);
void relu_backward(Node* n);

#endif
