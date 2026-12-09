#include "octree_omp.h"

#include <math.h>
#include <stdint.h>
#include <stdatomic.h>
#include <stdlib.h>

#include <omp.h>

typedef struct {
    uint64_t clave;
    int indice;
} EntradaMorton;

typedef struct {
    const Particula *particulas;
    const EntradaMorton *entradas;
    _Atomic int error;
} ContextoConstruccion;

#define BITS_MORTON 21
#define MAX_CLAVE ((1ULL << BITS_MORTON) - 1ULL)
#define PARTICULAS_POR_HOJA 8

static int comparar_entradas(const void *a, const void *b) {
    const EntradaMorton *ea = (const EntradaMorton *)a;
    const EntradaMorton *eb = (const EntradaMorton *)b;

    if (ea->clave < eb->clave) return -1;
    if (ea->clave > eb->clave) return 1;
    if (ea->indice < eb->indice) return -1;
    if (ea->indice > eb->indice) return 1;
    return 0;
}

static uint64_t calcular_clave_morton(
    const Particula *p,
    const double centro[3],
    double mitad
) {
    uint64_t coordenadas[3];

    for (int eje = 0; eje < 3; eje++) {
        double normalizada = (
            (p->posicion[eje] - (centro[eje] - mitad))
            / (2.0 * mitad)
        );

        if (normalizada < 0.0) normalizada = 0.0;
        if (normalizada > 1.0) normalizada = 1.0;

        uint64_t cuantizada = (uint64_t)(
            normalizada * (double)(1ULL << BITS_MORTON)
        );

        if (cuantizada > MAX_CLAVE) cuantizada = MAX_CLAVE;
        coordenadas[eje] = cuantizada;
    }

    uint64_t clave = 0;
    for (int bit = BITS_MORTON - 1; bit >= 0; bit--) {
        unsigned octante = 0;
        octante |= (unsigned)((coordenadas[0] >> bit) & 1ULL);
        octante |= (unsigned)(((coordenadas[1] >> bit) & 1ULL) << 1);
        octante |= (unsigned)(((coordenadas[2] >> bit) & 1ULL) << 2);
        clave = (clave << 3) | (uint64_t)octante;
    }

    return clave;
}

static NodoOctree *crear_nodo_omp(
    const double centro[3],
    double mitad,
    int profundidad
) {
    NodoOctree *nodo = (NodoOctree *)calloc(1, sizeof(NodoOctree));
    if (nodo == NULL) return NULL;

    for (int eje = 0; eje < 3; eje++) {
        nodo->centro[eje] = centro[eje];
    }

    nodo->mitad = mitad;
    nodo->profundidad = profundidad;
    return nodo;
}

static int guardar_indices(
    NodoOctree *nodo,
    const EntradaMorton *entradas,
    int inicio,
    int fin
) {
    int cantidad = fin - inicio;
    if (cantidad <= 0) return 1;

    nodo->indices = (int *)malloc((size_t)cantidad * sizeof(int));
    if (nodo->indices == NULL) return 0;

    nodo->cantidad = cantidad;
    nodo->capacidad = cantidad;

    for (int i = 0; i < cantidad; i++) {
        nodo->indices[i] = entradas[inicio + i].indice;
    }

    return 1;
}

static NodoOctree *construir_subarbol(
    ContextoConstruccion *contexto,
    int inicio,
    int fin,
    const double centro[3],
    double mitad,
    int profundidad
) {
    if (atomic_load(&contexto->error)) return NULL;

    NodoOctree *nodo = crear_nodo_omp(centro, mitad, profundidad);
    if (nodo == NULL) {
        atomic_store(&contexto->error, 1);
        return NULL;
    }

    double suma_masas = 0.0;
    double suma_ponderada[3] = {0.0, 0.0, 0.0};

    for (int i = inicio; i < fin; i++) {
        const Particula *p = &contexto->particulas[
            contexto->entradas[i].indice
        ];

        suma_masas += p->masa;
        for (int eje = 0; eje < 3; eje++) {
            suma_ponderada[eje] += p->posicion[eje] * p->masa;
        }
    }

    nodo->masa_total = suma_masas;
    if (suma_masas > 0.0) {
        for (int eje = 0; eje < 3; eje++) {
            nodo->centro_masa[eje] = suma_ponderada[eje] / suma_masas;
        }
    }

    int cantidad = fin - inicio;
    if (
        cantidad <= PARTICULAS_POR_HOJA
        || profundidad >= BITS_MORTON
        || mitad <= MIN_MITAD
    ) {
        if (!guardar_indices(
            nodo, contexto->entradas, inicio, fin
        )) {
            atomic_store(&contexto->error, 1);
            liberar_octree(nodo);
            return NULL;
        }
        return nodo;
    }

    int inicios[8];
    int finales[8];
    int cursor = inicio;
    int desplazamiento_bits = 3 * (BITS_MORTON - 1 - profundidad);

    for (int hijo = 0; hijo < 8; hijo++) {
        inicios[hijo] = cursor;
        while (cursor < fin) {
            unsigned octante = (unsigned)(
                (contexto->entradas[cursor].clave
                    >> desplazamiento_bits) & 7ULL
            );
            if (octante != (unsigned)hijo) break;
            cursor++;
        }
        finales[hijo] = cursor;
    }

    double mitad_hijo = mitad / 2.0;

    #pragma omp taskgroup
    {
        for (int hijo = 0; hijo < 8; hijo++) {
            if (inicios[hijo] == finales[hijo]) continue;

            double centro_hijo[3];
            for (int eje = 0; eje < 3; eje++) {
                int positivo = (hijo & (1 << eje)) != 0;
                centro_hijo[eje] = centro[eje]
                    + (positivo ? mitad_hijo : -mitad_hijo);
            }

            int cantidad_hijo = finales[hijo] - inicios[hijo];

            if (cantidad_hijo >= 256) {
                #pragma omp task shared(nodo, contexto) firstprivate(hijo, centro_hijo, mitad_hijo, profundidad)
                nodo->hijos[hijo] = construir_subarbol(
                    contexto,
                    inicios[hijo],
                    finales[hijo],
                    centro_hijo,
                    mitad_hijo,
                    profundidad + 1
                );
            } else {
                nodo->hijos[hijo] = construir_subarbol(
                    contexto,
                    inicios[hijo],
                    finales[hijo],
                    centro_hijo,
                    mitad_hijo,
                    profundidad + 1
                );
            }
        }
    }

    if (atomic_load(&contexto->error)) {
        liberar_octree(nodo);
        return NULL;
    }

    return nodo;
}

NodoOctree *construir_octree_omp(
    const Particula *particulas,
    int cantidad,
    int hilos
) {
    if (particulas == NULL || cantidad <= 0 || hilos <= 0) {
        return NULL;
    }

    double minimo[3];
    double maximo[3];

    for (int eje = 0; eje < 3; eje++) {
        minimo[eje] = particulas[0].posicion[eje];
        maximo[eje] = particulas[0].posicion[eje];
    }

    for (int i = 0; i < cantidad; i++) {
        if (!isfinite(particulas[i].masa) || particulas[i].masa <= 0.0) {
            return NULL;
        }

        for (int eje = 0; eje < 3; eje++) {
            double valor = particulas[i].posicion[eje];
            if (!isfinite(valor)) return NULL;
            if (valor < minimo[eje]) minimo[eje] = valor;
            if (valor > maximo[eje]) maximo[eje] = valor;
        }
    }

    double centro[3];
    double mitad = 1e-9;
    for (int eje = 0; eje < 3; eje++) {
        centro[eje] = (minimo[eje] + maximo[eje]) / 2.0;
        double extension = (maximo[eje] - minimo[eje]) / 2.0;
        if (extension > mitad) mitad = extension;
    }
    mitad *= 1.01;

    EntradaMorton *entradas = (EntradaMorton *)malloc(
        (size_t)cantidad * sizeof(EntradaMorton)
    );
    if (entradas == NULL) return NULL;

    #pragma omp parallel for num_threads(hilos) schedule(static)
    for (int i = 0; i < cantidad; i++) {
        entradas[i].clave = calcular_clave_morton(
            &particulas[i], centro, mitad
        );
        entradas[i].indice = i;
    }

    qsort(
        entradas,
        (size_t)cantidad,
        sizeof(EntradaMorton),
        comparar_entradas
    );

    ContextoConstruccion contexto = {
        .particulas = particulas,
        .entradas = entradas,
        .error = ATOMIC_VAR_INIT(0)
    };

    NodoOctree *raiz = NULL;
    #pragma omp parallel num_threads(hilos)
    {
        #pragma omp single
        {
            raiz = construir_subarbol(
                &contexto, 0, cantidad, centro, mitad, 0
            );
        }
    }

    free(entradas);

    if (atomic_load(&contexto.error)) {
        liberar_octree(raiz);
        return NULL;
    }

    return raiz;
}
