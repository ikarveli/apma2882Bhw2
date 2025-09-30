#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>
#include <string.h>
#include <math.h>
#include <time.h>

// Function to get current time in seconds
double get_time()
{
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}

void init_matrix_contiguous(double *A, int N, int M)
{
    int total_elements = N * M;
    for (int i = 0; i < total_elements; i++)
    {
        A[i] = (double)rand() / RAND_MAX;
    }
}

void init_matrix_rowwise(double **A, int N, int M)
{
    for (int i = 0; i < N; i++)
    {
        for (int j = 0; j < M; j++)
        {
            A[i][j] = (double)rand() / RAND_MAX;
        }
    }
}

void init_vector(double *x, int M)
{
    for (int i = 0; i < M; i++)
    {
        x[i] = (double)rand() / RAND_MAX;
    }
}

// Basic implementation (contiguous)
void matvec_basic(double *A, double *x, double *y, int N, int M)
{
    for (int i = 0; i < N; i++)
    {
        y[i] = 0.0;
        for (int j = 0; j < M; j++)
        {
            y[i] += A[i * M + j] * x[j];
        }
    }
}

// Row-wise allocation (separate memory for each row)
void matvec_rowwise(double **A, double *x, double *y, int N, int M)
{
    for (int i = 0; i < N; i++)
    {
        y[i] = 0.0;
        for (int j = 0; j < M; j++)
        {
            y[i] += A[i][j] * x[j];
        }
    }
}

// Loop unrolling
void matvec_unrolled(double *A, double *x, double *y, int N, int M)
{
    for (int i = 0; i < N; i++)
    {
        double sum = 0.0;
        int j;
        for (j = 0; j <= M - 4; j += 4)
        {
            sum += A[i * M + j] * x[j];
            sum += A[i * M + j + 1] * x[j + 1];
            sum += A[i * M + j + 2] * x[j + 2];
            sum += A[i * M + j + 3] * x[j + 3];
        }
        // Handle remaining elements
        for (; j < M; j++)
        {
            sum += A[i * M + j] * x[j];
        }
        y[i] = sum;
    }
}

int main()
{
    srand(42);

    // Test sizes
    int test_sizes[][2] = {
        {10, 10}, {20, 20}, {50, 50}, {100, 100}, {200, 200}, {500, 500}, {1000, 1000}, {2000, 2000}, {5000, 5000}, {10000, 10000}, {100, 1000}, {1000, 100}, {500, 2000}, {2000, 500}};
    int num_tests = sizeof(test_sizes) / sizeof(test_sizes[0]);

    printf("Matrix-Vector Multiplication Performance Analysis\n");
    printf("=================================================================\n");

    FILE *data_file = fopen("performance_data.csv", "w");
    fprintf(data_file, "N,M,FLOPS,Time,TFLOPS,AI,MemBW,Strategy\n");

    for (int test = 0; test < num_tests; test++)
    {
        int N = test_sizes[test][0];
        int M = test_sizes[test][1];

        printf("\n--- Test: N=%d, M=%d ---\n", N, M);

        // Allocate memory
        double *A_contig, *x, *y_basic, *y_unrolled, *y_rowwise;
        posix_memalign((void **)&A_contig, 64, N * M * sizeof(double));
        posix_memalign((void **)&x, 64, M * sizeof(double));
        posix_memalign((void **)&y_basic, 64, N * sizeof(double));
        posix_memalign((void **)&y_unrolled, 64, N * sizeof(double));
        posix_memalign((void **)&y_rowwise, 64, N * sizeof(double));

        // Allocate row-wise matrix
        double **A_rows = (double **)malloc(N * sizeof(double *));
        for (int i = 0; i < N; i++)
        {
            posix_memalign((void **)&A_rows[i], 64, M * sizeof(double));
        }

        if (!A_contig || !x || !y_basic || !y_unrolled || !y_rowwise || !A_rows)
        {
            printf("Memory allocation failed for N=%d, M=%d\n", N, M);
            continue;
        }

        // Initialize data
        init_matrix_contiguous(A_contig, N, M);
        init_matrix_rowwise(A_rows, N, M);
        init_vector(x, M);

        // Calculate theoretical values
        long long flops = 2LL * N * M;
        long long memory_accesses = (long long)N * M + M + N;
        long long bytes_transferred = memory_accesses * sizeof(double);
        double arithmetic_intensity = (double)flops / bytes_transferred;

        int num_runs = (N * M < 1000000) ? 100 : ((N * M < 10000000) ? 10 : 3);

        // Strategy 1: Basic contiguous
        matvec_basic(A_contig, x, y_basic, N, M); // Warm-up
        double start = get_time();
        for (int run = 0; run < num_runs; run++)
        {
            matvec_basic(A_contig, x, y_basic, N, M);
        }
        double time_basic = (get_time() - start) / num_runs;
        double tflops_basic = (double)flops / (time_basic * 1e12);
        double membw_basic = (double)bytes_transferred / (time_basic * 1e9);

        fprintf(data_file, "%d,%d,%lld,%.6f,%.6f,%.3f,%.2f,Basic\n",
                N, M, flops, time_basic, tflops_basic, arithmetic_intensity, membw_basic);

        // Strategy 2: Loop unrolling
        matvec_unrolled(A_contig, x, y_unrolled, N, M); // Warm-up
        start = get_time();
        for (int run = 0; run < num_runs; run++)
        {
            matvec_unrolled(A_contig, x, y_unrolled, N, M);
        }
        double time_unrolled = (get_time() - start) / num_runs;
        double tflops_unrolled = (double)flops / (time_unrolled * 1e12);
        double membw_unrolled = (double)bytes_transferred / (time_unrolled * 1e9);

        fprintf(data_file, "%d,%d,%lld,%.6f,%.6f,%.3f,%.2f,Unrolled\n",
                N, M, flops, time_unrolled, tflops_unrolled, arithmetic_intensity, membw_unrolled);

        // Strategy 3: Row-wise allocation
        matvec_rowwise(A_rows, x, y_rowwise, N, M); // Warm-up
        start = get_time();
        for (int run = 0; run < num_runs; run++)
        {
            matvec_rowwise(A_rows, x, y_rowwise, N, M);
        }
        double time_rowwise = (get_time() - start) / num_runs;
        double tflops_rowwise = (double)flops / (time_rowwise * 1e12);
        double membw_rowwise = (double)bytes_transferred / (time_rowwise * 1e9);

        fprintf(data_file, "%d,%d,%lld,%.6f,%.6f,%.3f,%.2f,Row-wise\n",
                N, M, flops, time_rowwise, tflops_rowwise, arithmetic_intensity, membw_rowwise);

        // Print results
        printf("  Basic:     %.6f TFLOP/s (%.2f GB/s)\n", tflops_basic, membw_basic);
        printf("  Unrolled:  %.6f TFLOP/s (%.2f GB/s) [%.1f%% vs Basic]\n",
               tflops_unrolled, membw_unrolled, (tflops_unrolled / tflops_basic - 1) * 100);
        printf("  Row-wise:  %.6f TFLOP/s (%.2f GB/s) [%.1f%% vs Basic]\n",
               tflops_rowwise, membw_rowwise, (tflops_rowwise / tflops_basic - 1) * 100);

        // Cleanup
        free(A_contig);
        free(x);
        free(y_basic);
        free(y_unrolled);
        free(y_rowwise);
        for (int i = 0; i < N; i++)
        {
            free(A_rows[i]);
        }
        free(A_rows);
    }

    fclose(data_file);
    return 0;
}