/*

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>

#define N 1000
#define EPSILON 1.0
#define SIGMA 1.0

int main() {

    int i, j;
    double x[N], y[N], z[N];
    double fx[N], fy[N], fz[N];
    double potential_energy = 0.0;

    
    for (i = 0; i < N; i++) {
        x[i] = drand48();
        y[i] = drand48();
        z[i] = drand48();
        fx[i] = fy[i] = fz[i] = 0.0;
    }

    double start_time = omp_get_wtime();

    #pragma omp parallel for private(j) reduction(+:potential_energy) schedule(dynamic)
    for (i = 0; i < N; i++) {

        for (j = i + 1; j < N; j++) {

            double dx = x[i] - x[j];
            double dy = y[i] - y[j];
            double dz = z[i] - z[j];

            double r2 = dx*dx + dy*dy + dz*dz;
            double r6 = r2 * r2 * r2;
            double r12 = r6 * r6;

            double force = 24.0 * EPSILON * (2.0/r12 - 1.0/r6) / r2;

            double fxij = force * dx;
            double fyij = force * dy;
            double fzij = force * dz;

            #pragma omp atomic
            fx[i] += fxij;
            #pragma omp atomic
            fy[i] += fyij;
            #pragma omp atomic
            fz[i] += fzij;

            #pragma omp atomic
            fx[j] -= fxij;
            #pragma omp atomic
            fy[j] -= fyij;
            #pragma omp atomic
            fz[j] -= fzij;

            double lj_potential = 4.0 * EPSILON * (1.0/r12 - 1.0/r6);
            potential_energy += lj_potential;
        }
    }

    double end_time = omp_get_wtime();

    printf("Total Potential Energy = %lf\n", potential_energy);
    printf("Execution Time = %lf seconds\n", end_time - start_time);

    return 0;
}
*/
/*
#include <stdio.h>
#include <string.h>
#include <omp.h>

#define MAX_LEN 1000
#define MATCH     2
#define MISMATCH -1
#define GAP      -1

int max(int a, int b) {
    return (a > b) ? a : b;
}

int main() {

    char seq1[] = "ACACACTA";
    char seq2[] = "AGCACACA";

    int n = strlen(seq1);
    int m = strlen(seq2);

    static int H[MAX_LEN][MAX_LEN];
    int max_score = 0;

    double start = omp_get_wtime();

    for (int i = 0; i <= n; i++)
        for (int j = 0; j <= m; j++)
            H[i][j] = 0;

    for (int d = 1; d <= n + m; d++) {

        #pragma omp parallel for schedule(static) reduction(max:max_score)
        for (int i = 1; i <= n; i++) {

            int j = d - i;
            if (j >= 1 && j <= m) {

                int score_diag = H[i-1][j-1] +
                    (seq1[i-1] == seq2[j-1] ? MATCH : MISMATCH);

                int score_up   = H[i-1][j] + GAP;
                int score_left = H[i][j-1] + GAP;

                H[i][j] = max(0, max(score_diag, max(score_up, score_left)));

                if (H[i][j] > max_score)
                    max_score = H[i][j];
            }
        }
    }

    double end = omp_get_wtime();

    printf("Maximum Alignment Score = %d\n", max_score);
    printf("Execution Time = %f seconds\n", end - start);

    return 0;
}
    */

    /*
 * Heat Diffusion Simulation (2D)
 * Finite Difference Method using OpenMP
 *
 * Features:
 * - Parallel spatial loops
 * - Reduction for total heat
 * - No race conditions
 * - Scheduling strategy experimentation
 * - Performance measurement
 *
 * Author: Aditya Singh
 */

#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

#define N 512            // Grid size
#define STEPS 500        // Time steps
#define ALPHA 0.1        // Diffusion constant

double grid[N][N];
double new_grid[N][N];

int main() {

    int i, j, t;
    double total_heat = 0.0;

    /* Initialize grid */
    for (i = 0; i < N; i++) {
        for (j = 0; j < N; j++) {
            grid[i][j] = 0.0;
        }
    }

    /* Heat source in the center */
    grid[N/2][N/2] = 100.0;

    double start = omp_get_wtime();

    for (t = 0; t < STEPS; t++) {

        total_heat = 0.0;

        #pragma omp parallel for private(j) reduction(+:total_heat) schedule(static)
        for (i = 1; i < N-1; i++) {
            for (j = 1; j < N-1; j++) {

                new_grid[i][j] =
                    grid[i][j] +
                    ALPHA * (
                        grid[i+1][j] +
                        grid[i-1][j] +
                        grid[i][j+1] +
                        grid[i][j-1] -
                        4.0 * grid[i][j]
                    );

                total_heat += new_grid[i][j];
            }
        }

        /* Swap grids */
        #pragma omp parallel for private(j)
        for (i = 1; i < N-1; i++) {
            for (j = 1; j < N-1; j++) {
                grid[i][j] = new_grid[i][j];
            }
        }
    }

    double end = omp_get_wtime();

    printf("Final Total Heat: %f\n", total_heat);
    printf("Execution Time: %f seconds\n", end - start);

    return 0;
}
