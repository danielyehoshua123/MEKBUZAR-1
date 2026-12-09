import numpy as np
from numba import cuda, njit, prange, float32
import timeit


def max_cpu(A, B):
    """
     Returns
     -------
     np.array
         element-wise maximum between A and B
     """
    C = np.empty_like(A)  #empty result matrix - same shape and type as A
    for i in range(A.shape[0]):  #go though rows
        for j in range(A.shape[1]):  #go though columns
            if A[i, j] > B[i, j]:
                C[i, j] = A[i, j]
            else:
                C[i, j] = B[i, j]
    return C


@njit(parallel=True)
def max_numba(A, B):
    """
     Returns
     -------
     np.array
         element-wise maximum between A and B
     """
    C = np.empty_like(A)  #empty result matrix - same shape and type as A
    for i in prange(A.shape[0]):  #rows are divided between the cores
        for j in range(A.shape[1]):  #columns as usual
            if A[i, j] > B[i, j]:
                C[i, j] = A[i, j]
            else:
                C[i, j] = B[i, j]
    return C


def max_gpu(A, B):
    """
     Returns
     -------
     np.array
         element-wise maximum between A and B
     """
    A_d = cuda.to_device(A)  #copy A to the GPU
    B_d = cuda.to_device(B)  #copy B to the GPU
    C_d = cuda.device_array_like(A)  #empty result matrix on the GPU - same shape and type as A
    max_kernel[1000, 1000](A_d, B_d, C_d)  # 1000 blocks x 1000 threads - one thread per cell
    return C_d.copy_to_host()  #copy the result back to the CPU


@cuda.jit
def max_kernel(A, B, C):
    i = cuda.blockIdx.x  #each block handles one row
    j = cuda.threadIdx.x  #each thread in the block handles one column
    if A[i, j] > B[i, j]:
        C[i, j] = A[i, j]
    else:
        C[i, j] = B[i, j]


def verify_solution():
    A = np.random.randint(0, 256, (1000, 1000))
    B = np.random.randint(0, 256, (1000, 1000))

    if not np.all(max_cpu(A, B) == np.maximum(A, B)):
        print('[-] max_cpu failed')
        exit(0)
    else:
        print('[+] max_cpu passed')

    if not np.all(max_numba(A, B) == np.maximum(A, B)):
        print('[-] max_numba failed')
        exit(0)
    else:
        print('[+] max_numba passed')

    if not np.all(max_gpu(A, B) == np.maximum(A, B)):
        print('[-] max_gpu failed')
        exit(0)
    else:
        print('[+] max_gpu passed')

    print('[+] All tests passed\n')


# this is the comparison function - keep it as it is.
def max_comparison():
    A = np.random.randint(0, 256, (1000, 1000))
    B = np.random.randint(0, 256, (1000, 1000))

    def timer(f):
        return min(timeit.Timer(lambda: f(A, B)).repeat(3, 20))

    print('[*] CPU:', timer(max_cpu))
    print('[*] Numba:', timer(max_numba))
    print('[*] CUDA:', timer(max_gpu))


if __name__ == '__main__':
    verify_solution()
    max_comparison()
