# Module 0 — Setup & Just-Enough C++

> **Goal:** by the end of this module you will have compiled and run a real GPU program,
> and you'll know the ~10% of C++ that CUDA actually requires.

---

## 0.1 Why should an AI person care about CUDA?

Every time you write this in PyTorch:

```python
y = torch.relu(x @ w + b)   # runs on GPU
```

three **CUDA kernels** (or one, if fused) execute on the GPU. PyTorch is, at its core,
a beautiful Python wrapper around thousands of CUDA kernels.

Reasons to learn what's underneath:

1. **Performance.** FlashAttention — a single cleverly-written CUDA kernel — made
   transformer training 2–4× faster and enabled long-context LLMs. It was written by a
   grad student, not NVIDIA.
2. **Debugging & intuition.** "Why is my model slow?" is answerable only if you know
   what memory-bound means and what a profiler shows.
3. **Career.** GPU/kernels engineers are among the scarcest, highest-paid roles in AI.
4. **New ideas need new kernels.** New attention variants, quantization schemes, sparse
   ops — if it's not in PyTorch yet, someone writes the kernel. Could be you.

### CPU vs GPU in one analogy

- A **CPU** is 8–16 brilliant professors: each solves any problem fast, one at a time.
- A **GPU** is a stadium of 10,000 students: each is slow individually, but hand every one
  of them one addition problem and the stadium finishes 10,000 additions before a professor
  finishes 50.

AI workloads (multiply-add over huge arrays) are exactly "10,000 identical small problems."
That's why deep learning runs on GPUs.

---

## 0.2 Get a GPU (free, 5 minutes)

You do **not** need to own a GPU. Use Google Colab:

1. Open <https://colab.research.google.com> → **New Notebook**
2. Menu: **Runtime → Change runtime type → Hardware accelerator: T4 GPU** → Save
3. In a cell, run:
   ```
   !nvidia-smi
   ```
   You should see a table with `Tesla T4`, `15360MiB` memory. That's your GPU.
4. Check the CUDA compiler is there:
   ```
   !nvcc --version
   ```

### The Colab workflow you'll use for the whole course

Cell 1 — write the CUDA source file:
```python
%%writefile hello.cu
#include <cstdio>
__global__ void hello() { printf("Hello from GPU thread %d\n", threadIdx.x); }
int main() {
    hello<<<1, 8>>>();
    cudaDeviceSynchronize();
    return 0;
}
```

Cell 2 — compile and run:
```python
!nvcc -arch=sm_75 hello.cu -o hello && ./hello
```

Expected output: 8 lines of `Hello from GPU thread 0..7`. **Congratulations — you've
run code on a GPU.** (We'll explain every word of that program in Module 2.)

> Alternatives: Kaggle Notebooks (free T4/P100), Lightning Studios, or a local NVIDIA
> GPU with the [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) installed.

---

## 0.3 Just-Enough C++ for CUDA

CUDA is C++ with GPU extensions. You need surprisingly little C++: no classes, no
templates (at first), no inheritance. You need **functions, arrays, pointers, and
`malloc`-style memory**. If you know Python, here's the mapping:

### Variables & types (C++ is *typed*)

```cpp
int   n     = 1000;       // integer
float x     = 3.14f;      // 32-bit float  (the 'f' matters; DL uses fp32/fp16)
double y    = 3.14;       // 64-bit float  (GPUs are slow at these — avoid)
bool  ok    = true;
```

### Functions declare their types

```cpp
float square(float x) {          // takes a float, returns a float
    return x * x;
}
```

### Arrays and the big one: POINTERS

A pointer is just **a variable holding a memory address**. That's it.

```cpp
float a = 5.0f;
float* p = &a;      // p holds the ADDRESS of a   (& = "address of")
float b = *p;       // *p = "the value AT that address" → 5.0   (* = dereference)
```

Why you must care: **you can't hand the GPU a Python list.** You hand it a pointer —
"the data starts at this address, and there are N elements."

### Heap arrays: `malloc` / `free` (CPU) — the pattern CUDA mirrors

```cpp
int n = 1000;
float* a = (float*)malloc(n * sizeof(float));  // reserve space for 1000 floats
a[0] = 1.0f;                                   // pointers can be indexed like arrays!
a[999] = 42.0f;
free(a);                                       // give the memory back (no garbage collector!)
```

Memorize this shape. CUDA's `cudaMalloc` / `cudaFree` are the same idea, but the memory
lives on the GPU.

### 2D data is stored as 1D (row-major) — crucial for AI

A 3×4 matrix is stored as one flat array of 12 floats. Element `(row, col)`:

```cpp
float value = m[row * num_cols + col];   // THE most important formula in this course
```

Every matrix kernel you write in Modules 4–8 uses this.

### The rest you'll pick up on sight

`#include <cstdio>` (imports printf), `printf("x = %f\n", x)` (formatted print:
`%d` int, `%f` float, `%zu` size), `for (int i = 0; i < n; i++) {...}`, `if/else` — all
close enough to Python that you'll read them without trouble.

**Run [`code/00_cpp_crash_course.cpp`](code/00_cpp_crash_course.cpp)** — it demonstrates
all of the above in 60 lines. On Colab:
```
!g++ 00_cpp_crash_course.cpp -o crash && ./crash
```

---

## 0.4 Your first real GPU program: the device inspector

[`code/01_check_gpu.cu`](code/01_check_gpu.cu) asks the GPU to describe itself: name,
memory, SM count, threads per block. Run it now; in Module 1 you'll understand every
number it prints.

```
!nvcc -arch=sm_75 01_check_gpu.cu -o check_gpu && ./check_gpu
```

---

## Exercises

1. Run `hello.cu` with `hello<<<1, 8>>>()` changed to `hello<<<2, 4>>>()`. How many lines
   print? What do you think the two numbers mean? (Answer in Module 2 — form a hypothesis now.)
2. In the C++ crash course file, add a function `void fill(float* a, int n, float value)`
   that fills an array with a value, and call it from `main`.
3. Write (on paper) the flat index of element (row=2, col=3) in a 5×7 matrix. *(Answer: 2·7+3 = 17)*

## You're ready to move on when…

- [ ] You can open Colab, get a T4, and compile a `.cu` file without looking anything up
- [ ] You can explain what `float* p` is and what `p[i]` does
- [ ] You can write the row-major index formula from memory

**Next → [Module 1: How GPUs Think](../module-01-gpu-architecture/README.md)**
