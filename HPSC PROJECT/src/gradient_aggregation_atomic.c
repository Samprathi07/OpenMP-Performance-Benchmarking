#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

int main() {
    // Size of fake "gradient" array
    const long long N = 50000000; // 50 million

    // Allocate memory
    double *grad = (double *)malloc(sizeof(double) * N);
    if (grad == NULL) {
        printf("Memory allocation failed.\n");
        return 1;
    }

    // Initialize gradients
    for (long long i = 0; i < N; i++) {
        grad[i] = 1.0;
    }

    // -------------------------
    // Serial aggregation (baseline)
    // -------------------------
    double start_s = omp_get_wtime();
    double sum_s = 0.0;

    for (long long i = 0; i < N; i++) {
        sum_s += grad[i];
    }

    double end_s = omp_get_wtime();

    // -------------------------
    // Parallel aggregation (OpenMP atomic)
    // -------------------------
    double start_p = omp_get_wtime();
    double sum_p = 0.0;

    #pragma omp parallel for
    for (long long i = 0; i < N; i++) {
        #pragma omp atomic
        sum_p += grad[i];
    }

    double end_p = omp_get_wtime();

    // -------------------------
    // Print results
    // -------------------------
    double serial_time = end_s - start_s;
    double parallel_time = end_p - start_p;

    printf("Serial sum:    %.2f\n", sum_s);
    printf("Serial time:   %.6f seconds\n", serial_time);

    printf("Atomic sum:    %.2f\n", sum_p);
    printf("Atomic time:   %.6f seconds\n", parallel_time);

    if (parallel_time > 0.0) {
        printf("Speedup:       %.2fx\n", serial_time / parallel_time);
    } else {
        printf("Speedup:       N/A\n");
    }

    free(grad);
    return 0;
}

