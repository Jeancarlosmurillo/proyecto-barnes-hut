#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <omp.h>
#include "particula.h"
#include "octree.h"
#include "octree_omp.h"

static uint64_t estado = 20261208ULL;
static double aleatorio(void) {
    estado = estado * 6364136223846793005ULL + 1442695040888963407ULL;
    return (double)(estado >> 11) / 9007199254740992.0;
}

static int ejecutar(int n, int repeticiones) {
    Particula *p = calloc((size_t)n, sizeof(*p));
    if (!p) return 0;
    for (int i = 0; i < n; i++) {
        p[i].identificador = i;
        p[i].masa = 1.0 / n;
        for (int d = 0; d < 3; d++) p[i].posicion[d] = aleatorio();
    }

    const int hilos[] = {1, 2, 4, 8};
    double suma_seq = 0.0, suma_omp[4] = {0};
    int ok = 1;

    for (int r = 0; r < repeticiones; r++) {
        double t0 = omp_get_wtime();
        NodoOctree *seq = construir_octree(p, n);
        suma_seq += omp_get_wtime() - t0;
        if (!seq || contar_particulas_hojas(seq) != n) {
            liberar_octree(seq); ok = 0; break;
        }
        liberar_octree(seq);

        for (int k = 0; k < 4; k++) {
            t0 = omp_get_wtime();
            NodoOctree *tree = construir_octree_omp(p, n, hilos[k]);
            suma_omp[k] += omp_get_wtime() - t0;
            if (!tree || contar_particulas_hojas(tree) != n) ok = 0;
            liberar_octree(tree);
        }
        if (!ok) break;
    }

    if (ok) {
        double promedio_seq = suma_seq / repeticiones;
        printf("%d,%d,%.6f", n, repeticiones, promedio_seq);
        for (int k = 0; k < 4; k++) {
            double promedio = suma_omp[k] / repeticiones;
            printf(",%.6f,%.3f", promedio, promedio_seq / promedio);
        }
        putchar('\n');
    }

    free(p);
    return ok;
}

int main(int argc, char **argv) {
    int repeticiones = argc > 1 ? atoi(argv[1]) : 3;
    if (repeticiones <= 0) {
        fprintf(stderr, "Uso: %s [repeticiones>0]\n", argv[0]);
        return 2;
    }
    puts("N,repeticiones,secuencial_s,omp1_s,speedup1,omp2_s,speedup2,omp4_s,speedup4,omp8_s,speedup8");
    const int tamanos[] = {20000, 50000, 100000, 200000};
    for (int i = 0; i < 4; i++) {
        if (!ejecutar(tamanos[i], repeticiones)) {
            fprintf(stderr, "Fallo de construccion/validacion para N=%d\n", tamanos[i]);
            return 1;
        }
    }
    return 0;
}
