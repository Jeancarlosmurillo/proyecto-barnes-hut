#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "particula.h"
#include "integrador_omp.h"

#define N 64
#define PASOS 100
#define DT 0.0001
#define G 1.0
#define EPSILON 0.01
#define THETA 0.0

static unsigned long long estado = 20261209ULL;
static double aleatorio(void) {
    estado = estado * 6364136223846793005ULL + 1442695040888963407ULL;
    return (double)(estado >> 11) / 9007199254740992.0;
}

static double energia_total(const Particula *p, int n) {
    double ec = 0.0, ep = 0.0;
    for (int i = 0; i < n; i++) {
        double v2 = 0.0;
        for (int d = 0; d < 3; d++) v2 += p[i].velocidad[d] * p[i].velocidad[d];
        ec += 0.5 * p[i].masa * v2;
        for (int j = i + 1; j < n; j++) {
            double r2 = EPSILON * EPSILON;
            for (int d = 0; d < 3; d++) {
                double dx = p[j].posicion[d] - p[i].posicion[d];
                r2 += dx * dx;
            }
            ep -= G * p[i].masa * p[j].masa / sqrt(r2);
        }
    }
    return ec + ep;
}

int main(void) {
    Particula *p = calloc(N, sizeof(*p));
    if (!p) return 2;

    for (int i = 0; i < N; i++) {
        p[i].identificador = i;
        p[i].masa = 1.0 / N;
        for (int d = 0; d < 3; d++) {
            p[i].posicion[d] = aleatorio();
            p[i].velocidad[d] = 0.0;
        }
    }

    const double inicial = energia_total(p, N);
    double max_error = 0.0;
    for (int paso = 0; paso < PASOS; paso++) {
        if (!paso_leapfrog_omp(p, N, DT, THETA, G, EPSILON, 4)) {
            fprintf(stderr, "Fallo leapfrog OpenMP en paso %d\n", paso + 1);
            free(p);
            return 1;
        }
        const double energia = energia_total(p, N);
        const double error = fabs(energia - inicial) / fmax(fabs(inicial), 1e-15);
        if (error > max_error) max_error = error;
    }

    printf("Energia OpenMP | N=%d | pasos=%d | dt=%.1e | theta=%.1f | error_max=%.6e\n",
           N, PASOS, DT, THETA, max_error);
    free(p);
    if (!isfinite(max_error) || max_error > 5e-5) {
        puts("VALIDACION DE ENERGIA OPENMP FALLIDA");
        return 1;
    }
    puts("VALIDACION DE ENERGIA OPENMP SUPERADA");
    return 0;
}
