#include "../src/tensor.h"
#include "../src/ops.h"
#include <stdio.h>
#include <assert.h>

int main() {
    int shape[] = {2, 3};
    Tensor* a = tensor_create(2, shape);
    tensor_fill(a, 1.0f);

    Tensor* b = tensor_create(2, shape);
    tensor_fill(b, 2.0f);

    Tensor* c = tensor_add(a, b);
    tensor_print(c);
    assert(c->data[0] == 3.0f);

    int shape_m1[] = {2, 3};
    int shape_m2[] = {3, 2};
    Tensor* m1 = tensor_create(2, shape_m1);
    Tensor* m2 = tensor_create(2, shape_m2);
    tensor_fill(m1, 1.0f);
    tensor_fill(m2, 2.0f);

    Tensor* m3 = tensor_matmul(m1, m2);
    tensor_print(m3);
    // [2,3] x [3,2] -> [2,2]
    // each element is 1*2 + 1*2 + 1*2 = 6
    assert(m3->data[0] == 6.0f);

    tensor_release(a);
    tensor_release(b);
    tensor_release(c);
    tensor_release(m1);
    tensor_release(m2);
    tensor_release(m3);

    printf("C Tensor tests passed!\n");
    return 0;
}
