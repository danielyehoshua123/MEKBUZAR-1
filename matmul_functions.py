import numpy as np
from numba import njit, cuda, prange
import timeit


def matmul_transpose_trivial(X):
    n = X.shape[0]  #number of rows of X = size of the result
    m = X.shape[1]  #length of each row
    C = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            for k in range(m):
                #C[i, j] is the dot product of row i and row j of X
                C[i, j] += X[i, k] * X[j, k]
    return C


@njit(parallel=True)
def matmul_transpose_numba(X):
    n = X.shape[0]
    m = X.shape[1]
    C = np.zeros((n, n))
    for i in prange(n):  #rows of the result are divided between the cores
        for j in range(n):
            s = 0.0  #local sum - written to C once at the end
            for k in range(m):
                s += X[i, k] * X[j, k]
            C[i, j] = s
    return C


def matmul_transpose_gpu(X):
    n = X.shape[0]
    A_d = cuda.to_device(X)  #copy X to the GPU
    C_d = cuda.device_array((n, n))  #empty n x n result matrix on the GPU
    matmul_kernel[1, 1024](A_d, C_d)  #always 1 block of 1024 threads
    return C_d.copy_to_host()  #copy the result back to the CPU


@cuda.jit
def matmul_kernel(A, C):
    n = A.shape[0]
    m = A.shape[1]
    tid = cuda.threadIdx.x  #this thread's index in the block
    stride = cuda.blockDim.x  #number of threads in the block
    #The result has n*n cells but there are only 1024 threads, so every
    #thread handles cells tid, tid + 1024, tid + 2048, ...
    for idx in range(tid, n * n, stride):
        i = idx // n  #row of the cell
        j = idx % n  #column of the cell
        s = 0.0
        for k in range(m):
            s += A[i, k] * A[j, k]  #dot product of rows i and j
        C[i, j] = s


def verify_solution():
    X = np.random.randn(784, 128)
    Xt = X.copy().transpose()

    if not np.allclose(matmul_transpose_trivial(X), np.matmul(X, Xt)):
        print('[-] matmul_transpose_trivial failed')
        exit(0)
    else:
        print('[+] matmul_transpose_trivial passed')

    if not np.allclose(matmul_transpose_numba(X), np.matmul(X, Xt)):
        print('[-] matmul_transpose_numba failed')
        exit(0)
    else:
        print('[+] matmul_transpose_numba passed')

    if not np.allclose(matmul_transpose_gpu(X), np.matmul(X, Xt)):
        print('[-] matmul_transpose_gpu failed')
        exit(0)
    else:
        print('[+] matmul_transpose_gpu passed')

    print('[+] All tests passed\n')


# this is the comparison function - keep it as it is, don't change X or Y.
def matmul_comparison():
    X = np.random.randn(784, 128)
    Xt = X.copy().transpose()

    def timer(f, functionParameters):
        return min(timeit.Timer(lambda: f(X) if functionParameters == 1 else f(X, Xt)).repeat(3, 100))

    # print('Python:', timer(matmul_transpose_trivial, 1)) we will not consider this since it takes infinite time :)
    print('Numpy:', timer(np.matmul, 2))
    print('Numba:', timer(matmul_transpose_numba, 1))
    print('CUDA:', timer(matmul_transpose_gpu, 1))


if __name__ == '__main__':
    verify_solution()
    matmul_comparison()
