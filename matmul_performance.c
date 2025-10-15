#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>
#include <string.h>
#include <math.h>
#include <time.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#define MIN(a, b) ((a) < (b) ? (a) : (b))

// Function to get current time in seconds
double get_time()
{
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}

void init_matrix(double *A, int rows, int cols)
{
    for (int i = 0; i < rows * cols; i++)
    {
        A[i] = (double)rand() / RAND_MAX;
    }
}

void zero_matrix(double *C, int rows, int cols)
{
    for (int i = 0; i < rows * cols; i++)
    {
        C[i] = 0.0;
    }
}

// Basic ijk implementation
void matmul_ijk(double *A, double *B, double *C, int N, int M, int K)
{
    for (int i = 0; i < N; i++)
    {
        for (int j = 0; j < M; j++)
        {
            for (int k = 0; k < K; k++)
            {
                C[i * M + j] += A[i * K + k] * B[k * M + j];
            }
        }
    }
}

// ikj implementation (better cache locality)
void matmul_ikj(double *A, double *B, double *C, int N, int M, int K)
{
    for (int i = 0; i < N; i++)
    {
        for (int k = 0; k < K; k++)
        {
            double a_ik = A[i * K + k];
            for (int j = 0; j < M; j++)
            {
                C[i * M + j] += a_ik * B[k * M + j];
            }
        }
    }
}

// jik implementation
void matmul_jik(double *A, double *B, double *C, int N, int M, int K)
{
    for (int j = 0; j < M; j++)
    {
        for (int i = 0; i < N; i++)
        {
            for (int k = 0; k < K; k++)
            {
                C[i * M + j] += A[i * K + k] * B[k * M + j];
            }
        }
    }
}

// Blocked implementation
void matmul_blocked(double *A, double *B, double *C, int N, int M, int K, int block_size)
{
    for (int ii = 0; ii < N; ii += block_size)
    {
        for (int kk = 0; kk < K; kk += block_size)
        {
            for (int jj = 0; jj < M; jj += block_size)
            {
                // Block multiplication
                for (int i = ii; i < MIN(ii + block_size, N); i++)
                {
                    for (int k = kk; k < MIN(kk + block_size, K); k++)
                    {
                        double a_ik = A[i * K + k];
                        for (int j = jj; j < MIN(jj + block_size, M); j++)
                        {
                            C[i * M + j] += a_ik * B[k * M + j];
                        }
                    }
                }
            }
        }
    }
}

#ifdef _OPENMP
// OpenMP parallelized version (ikj order)
void matmul_parallel(double *A, double *B, double *C, int N, int M, int K)
{
#pragma omp parallel for
    for (int i = 0; i < N; i++)
    {
        for (int k = 0; k < K; k++)
        {
            double a_ik = A[i * K + k];
            for (int j = 0; j < M; j++)
            {
                C[i * M + j] += a_ik * B[k * M + j];
            }
        }
    }
}

// OpenMP parallelized blocked version
void matmul_parallel_blocked(double *A, double *B, double *C, int N, int M, int K, int block_size)
{
#pragma omp parallel for collapse(2)
    for (int ii = 0; ii < N; ii += block_size)
    {
        for (int kk = 0; kk < K; kk += block_size)
        {
            for (int jj = 0; jj < M; jj += block_size)
            {
                for (int i = ii; i < MIN(ii + block_size, N); i++)
                {
                    for (int k = kk; k < MIN(kk + block_size, K); k++)
                    {
                        double a_ik = A[i * K + k];
                        for (int j = jj; j < MIN(jj + block_size, M); j++)
                        {
                            C[i * M + j] += a_ik * B[k * M + j];
                        }
                    }
                }
            }
        }
    }
}
#endif

int main()
{
    srand(42);

    // Test configurations: {N, M, K}
    int test_sizes[][3] = {
        {10, 10, 10},
        {50, 50, 50},
        {100, 100, 100},
        {200, 200, 200},
        {500, 500, 500},
        {1000, 1000, 1000},
        {2000, 2000, 2000},
        {100, 500, 200},
        {500, 100, 200},
        {200, 200, 500}};
    int num_tests = sizeof(test_sizes) / sizeof(test_sizes[0]);

#ifdef _OPENMP
    int num_threads = omp_get_max_threads();
#endif

    FILE *data_file = fopen("performance_data.csv", "w");
    fprintf(data_file, "N,M,K,FLOPS,Time,GFLOPS,AI,MemBW,Strategy\n");

    for (int test = 0; test < num_tests; test++)
    {
        int N = test_sizes[test][0];
        int M = test_sizes[test][1];
        int K = test_sizes[test][2];

        printf("\n--- Test: N=%d, M=%d, K=%d ---\n", N, M, K);

        // Allocate matrices
        double *A, *B, *C;
        posix_memalign((void **)&A, 64, N * K * sizeof(double));
        posix_memalign((void **)&B, 64, K * M * sizeof(double));
        posix_memalign((void **)&C, 64, N * M * sizeof(double));

        if (!A || !B || !C)
        {
            printf("Memory allocation failed\n");
            continue;
        }

        // Initialize matrices
        init_matrix(A, N, K);
        init_matrix(B, K, M);

        // Calculate theoretical values
        long long flops = 2LL * N * M * K;
        long long memory_accesses = (long long)N * K + K * M + 2LL * N * M;
        long long bytes_transferred = memory_accesses * sizeof(double);
        double arithmetic_intensity = (double)flops / bytes_transferred;

        int num_runs = (N * M * K < 1000000) ? 10 : ((N * M * K < 100000000) ? 3 : 1);

        printf("  FLOPs: %lld, AI: %.3f ops/byte\n", flops, arithmetic_intensity);

        // Test 1: Basic ijk
        zero_matrix(C, N, M);
        matmul_ijk(A, B, C, N, M, K);
        zero_matrix(C, N, M);
        double start = get_time();
        for (int run = 0; run < num_runs; run++)
        {
            matmul_ijk(A, B, C, N, M, K);
            if (run < num_runs - 1)
                zero_matrix(C, N, M);
        }
        double time_ijk = (get_time() - start) / num_runs;
        double gflops_ijk = (double)flops / (time_ijk * 1e9);
        double membw_ijk = (double)bytes_transferred / (time_ijk * 1e9);
        fprintf(data_file, "%d,%d,%d,%lld,%.6f,%.6f,%.3f,%.2f,ijk\n",
                N, M, K, flops, time_ijk, gflops_ijk, arithmetic_intensity, membw_ijk);
        printf("  ijk:      %.3f GFLOP/s (%.2f GB/s)\n", gflops_ijk, membw_ijk);

        // Test 2: ikj (better cache locality)
        zero_matrix(C, N, M);
        matmul_ikj(A, B, C, N, M, K);
        zero_matrix(C, N, M);
        start = get_time();
        for (int run = 0; run < num_runs; run++)
        {
            matmul_ikj(A, B, C, N, M, K);
            if (run < num_runs - 1)
                zero_matrix(C, N, M);
        }
        double time_ikj = (get_time() - start) / num_runs;
        double gflops_ikj = (double)flops / (time_ikj * 1e9);
        double membw_ikj = (double)bytes_transferred / (time_ikj * 1e9);
        fprintf(data_file, "%d,%d,%d,%lld,%.6f,%.6f,%.3f,%.2f,ikj\n",
                N, M, K, flops, time_ikj, gflops_ikj, arithmetic_intensity, membw_ikj);
        printf("  ikj:      %.3f GFLOP/s (%.2f GB/s) [%.1fx vs ijk]\n",
               gflops_ikj, membw_ikj, gflops_ikj / gflops_ijk);

        // Test 3: jik
        zero_matrix(C, N, M);
        matmul_jik(A, B, C, N, M, K);
        zero_matrix(C, N, M);
        start = get_time();
        for (int run = 0; run < num_runs; run++)
        {
            matmul_jik(A, B, C, N, M, K);
            if (run < num_runs - 1)
                zero_matrix(C, N, M);
        }
        double time_jik = (get_time() - start) / num_runs;
        double gflops_jik = (double)flops / (time_jik * 1e9);
        double membw_jik = (double)bytes_transferred / (time_jik * 1e9);
        fprintf(data_file, "%d,%d,%d,%lld,%.6f,%.6f,%.3f,%.2f,jik\n",
                N, M, K, flops, time_jik, gflops_jik, arithmetic_intensity, membw_jik);
        printf("  jik:      %.3f GFLOP/s (%.2f GB/s) [%.1fx vs ijk]\n",
               gflops_jik, membw_jik, gflops_jik / gflops_ijk);

        // Test 4: Blocked (use appropriate block size)
        int block_size = (N >= 1000) ? 64 : 32;
        zero_matrix(C, N, M);
        matmul_blocked(A, B, C, N, M, K, block_size);
        zero_matrix(C, N, M);
        start = get_time();
        for (int run = 0; run < num_runs; run++)
        {
            matmul_blocked(A, B, C, N, M, K, block_size);
            if (run < num_runs - 1)
                zero_matrix(C, N, M);
        }
        double time_blocked = (get_time() - start) / num_runs;
        double gflops_blocked = (double)flops / (time_blocked * 1e9);
        double membw_blocked = (double)bytes_transferred / (time_blocked * 1e9);
        fprintf(data_file, "%d,%d,%d,%lld,%.6f,%.6f,%.3f,%.2f,Blocked-%d\n",
                N, M, K, flops, time_blocked, gflops_blocked, arithmetic_intensity, membw_blocked, block_size);
        printf("  Blocked:  %.3f GFLOP/s (%.2f GB/s) [%.1fx vs ijk]\n",
               gflops_blocked, membw_blocked, gflops_blocked / gflops_ijk);

#ifdef _OPENMP
        // Test 5: OpenMP parallel
        zero_matrix(C, N, M);
        matmul_parallel(A, B, C, N, M, K);
        zero_matrix(C, N, M);
        start = get_time();
        for (int run = 0; run < num_runs; run++)
        {
            matmul_parallel(A, B, C, N, M, K);
            if (run < num_runs - 1)
                zero_matrix(C, N, M);
        }
        double time_parallel = (get_time() - start) / num_runs;
        double gflops_parallel = (double)flops / (time_parallel * 1e9);
        double membw_parallel = (double)bytes_transferred / (time_parallel * 1e9);
        fprintf(data_file, "%d,%d,%d,%lld,%.6f,%.6f,%.3f,%.2f,OpenMP\n",
                N, M, K, flops, time_parallel, gflops_parallel, arithmetic_intensity, membw_parallel);
        printf("  OpenMP:   %.3f GFLOP/s (%.2f GB/s) [%.1fx vs ijk]\n",
               gflops_parallel, membw_parallel, gflops_parallel / gflops_ijk);

        // Test 6: OpenMP + Blocked
        zero_matrix(C, N, M);
        matmul_parallel_blocked(A, B, C, N, M, K, block_size); // Warm-up
        zero_matrix(C, N, M);
        start = get_time();
        for (int run = 0; run < num_runs; run++)
        {
            matmul_parallel_blocked(A, B, C, N, M, K, block_size);
            if (run < num_runs - 1)
                zero_matrix(C, N, M);
        }
        double time_par_blocked = (get_time() - start) / num_runs;
        double gflops_par_blocked = (double)flops / (time_par_blocked * 1e9);
        double membw_par_blocked = (double)bytes_transferred / (time_par_blocked * 1e9);
        fprintf(data_file, "%d,%d,%d,%lld,%.6f,%.6f,%.3f,%.2f,OpenMP+Blocked\n",
                N, M, K, flops, time_par_blocked, gflops_par_blocked, arithmetic_intensity, membw_par_blocked);
        printf("  OMP+Blk:  %.3f GFLOP/s (%.2f GB/s) [%.1fx vs ijk]\n",
               gflops_par_blocked, membw_par_blocked, gflops_par_blocked / gflops_ijk);
#endif

        free(A);
        free(B);
        free(C);
    }

    fclose(data_file);
    return 0;
}