#include "../src/tensor.h"
#include "../src/ops.h"
#include "../src/autograd.h"
#include <stdio.h>
#include <assert.h>
#include <math.h>

int main() {
    int shape[] = {1};
    Tensor* x = tensor_create(1, shape);
    x->data[0] = 2.0f;
    x->requires_grad = true;

    Tensor* y = tensor_create(1, shape);
    y->data[0] = 3.0f;
    y->requires_grad = true;

    // z = x * y + x
    Tensor* xy = tensor_mul(x, y);
    Tensor* z = tensor_add(xy, x);

    backward(z);

    // dz/dx = y + 1 = 3 + 1 = 4
    // dz/dy = x = 2

    printf("dz/dx = %.4f (expected 4.0000)\n", x->grad->data[0]);
    printf("dz/dy = %.4f (expected 2.0000)\n", y->grad->data[0]);

    assert(fabs(x->grad->data[0] - 4.0f) < 1e-5);
    assert(fabs(y->grad->data[0] - 2.0f) < 1e-5);

    // Matmul test
    int s1[] = {2, 2};
    Tensor* A = tensor_create(2, s1);
    A->requires_grad = true;
    A->data[0] = 1.0f; A->data[1] = 2.0f;
    A->data[2] = 3.0f; A->data[3] = 4.0f;

    Tensor* B = tensor_create(2, s1);
    B->requires_grad = true;
    B->data[0] = 5.0f; B->data[1] = 6.0f;
    B->data[2] = 7.0f; B->data[3] = 8.0f;

    Tensor* C = tensor_matmul(A, B);
    backward(C);

    printf("dA[0] = %.4f (expected 11.0000)\n", A->grad->data[0]);
    assert(fabs(A->grad->data[0] - 11.0f) < 1e-5);

    tensor_release(x);
    tensor_release(y);
    tensor_release(xy);
    tensor_release(z);
    tensor_release(A);
    tensor_release(B);
    tensor_release(C);

    printf("Autograd tests passed!\n");
    return 0;
}
