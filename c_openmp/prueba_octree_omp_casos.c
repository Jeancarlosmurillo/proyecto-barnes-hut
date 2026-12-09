#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "particula.h"
#include "octree.h"
#include "octree_omp.h"
#include "gravedad.h"

#define N 256

static int validar_caso(const char *nombre, int tipo) {
    Particula *p = calloc(N, sizeof(*p));
    if (!p) return 0;

    for (int i = 0; i < N; i++) {
        p[i].identificador = i;
        p[i].masa = 1.0 / N;
        if (tipo == 0) {
            /* Todas coinciden: obliga a tratar claves Morton identicas. */
            p[i].posicion[0] = p[i].posicion[1] = p[i].posicion[2] = 0.5;
        } else if (tipo == 1) {
            /* Puntos sobre y alrededor de los planos de division del octree. */
            p[i].posicion[0] = (i & 1) ? 0.5 : nextafter(0.5, 0.0);
            p[i].posicion[1] = (i & 2) ? 0.5 : nextafter(0.5, 1.0);
            p[i].posicion[2] = (i & 4) ? 0.5 : nextafter(0.5, 0.0);
        } else {
            /* Nube compacta y muy concentrada. */
            p[i].posicion[0] = 0.5 + ((i % 7) - 3) * 1e-10;
            p[i].posicion[1] = 0.5 + ((i % 11) - 5) * 1e-10;
            p[i].posicion[2] = 0.5 + ((i % 13) - 6) * 1e-10;
        }
    }

    NodoOctree *ref = construir_octree(p, N);
    if (!ref) { free(p); return 0; }

    int ok = 1;
    const int hilos[] = {1, 2, 4, 8};
    for (int k = 0; k < 4; k++) {
        NodoOctree *omp_tree = construir_octree_omp(p, N, hilos[k]);
        if (!omp_tree) { ok = 0; continue; }

        int almacenadas = contar_particulas_hojas(omp_tree);
        double em = fabs(ref->masa_total - omp_tree->masa_total);
        double ecm = 0.0;
        for (int d = 0; d < 3; d++) {
            double e = fabs(ref->centro_masa[d] - omp_tree->centro_masa[d]);
            if (e > ecm) ecm = e;
        }

        double (*ar)[3] = calloc(N, sizeof(*ar));
        double (*ao)[3] = calloc(N, sizeof(*ao));
        if (!ar || !ao) {
            free(ar); free(ao); liberar_octree(omp_tree); ok = 0; continue;
        }
        calcular_todas_aceleraciones(p, N, ref, 0.0, 1.0, 0.01, ar);
        calcular_todas_aceleraciones(p, N, omp_tree, 0.0, 1.0, 0.01, ao);
        double ef = 0.0;
        for (int i = 0; i < N; i++) for (int d = 0; d < 3; d++) {
            double e = fabs(ar[i][d] - ao[i][d]);
            if (e > ef) ef = e;
        }

        printf("%s | %d hilos | hojas=%d/%d | masa=%.2e | CM=%.2e | fuerza=%.2e\n",
               nombre, hilos[k], almacenadas, N, em, ecm, ef);
        if (almacenadas != N || em > 1e-12 || ecm > 1e-12 || ef > 1e-8) ok = 0;

        free(ar); free(ao); liberar_octree(omp_tree);
    }

    liberar_octree(ref);
    free(p);
    return ok;
}

int main(void) {
    int ok = 1;
    ok &= validar_caso("coincidentes", 0);
    ok &= validar_caso("fronteras_octantes", 1);
    ok &= validar_caso("cluster_concentrado", 2);
    if (!ok) {
        puts("PRUEBAS DE CASOS LIMITE OCTREE OPENMP FALLIDAS");
        return 1;
    }
    puts("PRUEBAS DE CASOS LIMITE OCTREE OPENMP SUPERADAS");
    return 0;
}
