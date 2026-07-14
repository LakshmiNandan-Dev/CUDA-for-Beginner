// Module 0 — Just-Enough C++ in 60 lines.
// Compile & run:  g++ 00_cpp_crash_course.cpp -o crash && ./crash
#include <cstdio>    // printf
#include <cstdlib>   // malloc, free

// A function: types are declared for parameters and return value.
float square(float x) {
    return x * x;
}

// Arrays are passed as (pointer, length) — there is no built-in len()!
float sum(const float* a, int n) {          // const = "I promise not to modify a"
    float total = 0.0f;
    for (int i = 0; i < n; i++) {
        total += a[i];
    }
    return total;
}

int main() {
    // ---- 1. Typed variables ----
    int   n = 8;
    float x = 3.0f;
    printf("square(%.1f) = %.1f\n", x, square(x));

    // ---- 2. Pointers: a variable that holds an address ----
    float a = 5.0f;
    float* p = &a;         // & = "address of"
    printf("a = %.1f, address = %p, *p = %.1f\n", a, (void*)p, *p);
    *p = 7.0f;             // writing through the pointer changes a itself
    printf("after *p = 7.0f, a = %.1f\n", a);

    // ---- 3. Heap arrays: malloc / free (CUDA's cudaMalloc mirrors this) ----
    float* arr = (float*)malloc(n * sizeof(float));
    for (int i = 0; i < n; i++) {
        arr[i] = (float)i;                 // pointers index like arrays
    }
    printf("sum of 0..%d = %.1f\n", n - 1, sum(arr, n));
    free(arr);                             // no garbage collector — you free it

    // ---- 4. 2D data stored flat (row-major) — the AI-critical pattern ----
    int rows = 3, cols = 4;
    float* m = (float*)malloc(rows * cols * sizeof(float));
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            m[r * cols + c] = r * 10 + c;  // THE formula: row * num_cols + col
        }
    }
    printf("matrix:\n");
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            printf("%5.0f", m[r * cols + c]);
        }
        printf("\n");
    }
    free(m);

    return 0;
}
