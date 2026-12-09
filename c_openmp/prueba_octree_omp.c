#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#include "particula.h"
#include "octree.h"
#include "octree_omp.h"
#include "gravedad.h"

#define N 2048

int main(void) {
    Particula *particulas = calloc(N, sizeof(Particula));
    if (particulas == NULL) return 1;

    for (int i = 0; i < N; i++) {
        particulas[i].identificador = i;
        particulas[i].masa = 1.0 / N;
        particulas[i].posicion[0] = (double)((i * 37) % 2053) / 2053.0;
        particulas[i].posicion[1] = (double)((i * 67) % 2053) / 2053.0;
        particulas[i].posicion[2] = (double)((i * 97) % 2053) / 2053.0;
    }

    NodoOctree *secuencial = construir_octree(particulas, N);
    if (secuencial == NULL) {
        free(particulas);
        return 1;
    }

    int hilos[] = {1, 2, 4, 8};
    int correcto = 1;

    for (int k = 0; k < 4; k++) {
        NodoOctree *paralelo = construir_octree_omp(
            particulas, N, hilos[k]
        );

        if (paralelo == NULL) {
            correcto = 0;
            continue;
        }

        int almacenadas = contar_particulas_hojas(paralelo);
        double error_masa = fabs(
            paralelo->masa_total - secuencial->masa_total
        );

        double error_cm = 0.0;
        for (int eje = 0; eje < 3; eje++) {
            double e = fabs(
                paralelo->centro_masa[eje]
                - secuencial->centro_masa[eje]
            );
            if (e > error_cm) error_cm = e;
        }

        double (*a_ref)[3] = calloc(N, sizeof(*a_ref));
        double (*a_omp)[3] = calloc(N, sizeof(*a_omp));
        if (a_ref == NULL || a_omp == NULL) {
            free(a_ref);
            free(a_omp);
            liberar_octree(paralelo);
            correcto = 0;
            continue;
        }

        calcular_todas_aceleraciones(
            particulas, N, secuencial, 0.0, 1.0, 0.01, a_ref
        );
        calcular_todas_aceleraciones(
            particulas, N, paralelo, 0.0, 1.0, 0.01, a_omp
        );

        double error_fuerza = 0.0;
        for (int i = 0; i < N; i++) {
            for (int eje = 0; eje < 3; eje++) {
                double e = fabs(a_ref[i][eje] - a_omp[i][eje]);
                if (e > error_fuerza) error_fuerza = e;
            }
        }

        printf(
            "%d hilos | nodos=%d | particulas_hojas=%d | "
            "error_masa=%.3e | error_CM=%.3e | error_fuerza=%.3e\n",
            hilos[k],
            contar_nodos(paralelo),
            almacenadas,
            error_masa,
            error_cm,
            error_fuerza
        );

        if (
            almacenadas != N
            || error_masa > 1e-12
            || error_cm > 1e-12
            || error_fuerza > 1e-9
        ) {
            correcto = 0;
        }

        free(a_ref);
        free(a_omp);
        liberar_octree(paralelo);
    }

    liberar_octree(secuencial);
    free(particulas);

    if (!correcto) {
        printf("VALIDACION OCTREE OPENMP FALLIDA\n");
        return 1;
    }

    printf("VALIDACION OCTREE OPENMP SUPERADA\n");
    return 0;
}
