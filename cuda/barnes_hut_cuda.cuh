#pragma once

#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

#include "octree_cuda.cuh"

#define G 1.0
#define EPSILON 0.01
#ifndef TAM_BLOQUE
#define TAM_BLOQUE 128
#endif
#define TAM_PILA (MAX_PROFUNDIDAD * 7 + 1)

struct Aceleracion {
    double x, y, z;
};

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "Error CUDA: %s\n", \
                cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while (0)


// Kernel Barnes-Hut: un hilo por particula.
__global__ void kernel_barnes_hut(
    const Particula *particulas,
    int cantidad,
    const Nodo *arbol,
    const int *indices,
    int raiz,
    double theta,
    Aceleracion *resultados
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= cantidad) return;

    const Particula& objetivo = particulas[i];
    const double theta2 = theta * theta;

    double ax = 0.0;
    double ay = 0.0;
    double az = 0.0;

    int pila[TAM_PILA];
    int pendientes = 0;

    pila[pendientes++] = raiz;

    while (pendientes > 0) {
        int indice = pila[--pendientes];

        const Nodo& nodo = arbol[indice];

        if (nodo.masa_total <= 0.0) continue;

        // Procesamiento exacto de una hoja.
        if (nodo.inicio >= 0) {

            for (int k = 0; k < nodo.cantidad; k++) {

                int j = indices[nodo.inicio + k];

                if (j == i) continue;

                double dx =
                    particulas[j].posicion[0]
                    - objetivo.posicion[0];

                double dy =
                    particulas[j].posicion[1]
                    - objetivo.posicion[1];

                double dz =
                    particulas[j].posicion[2]
                    - objetivo.posicion[2];

                double r2 = dx*dx + dy*dy + dz*dz
                          + EPSILON*EPSILON;

                double factor =
                    G * particulas[j].masa
                    / (r2 * sqrt(r2));

                ax += factor * dx;
                ay += factor * dy;
                az += factor * dz;
            }

            continue;
        }

        double dx =
            nodo.centro_masa[0] - objetivo.posicion[0];

        double dy =
            nodo.centro_masa[1] - objetivo.posicion[1];

        double dz =
            nodo.centro_masa[2] - objetivo.posicion[2];

        const double distancia2 = dx*dx + dy*dy + dz*dz;

        bool contiene = true;

        for (int e = 0; e < 3; e++) {
            if (
                fabs(objetivo.posicion[e] - nodo.centro[e])
                > nodo.mitad
            ) {
                contiene = false;
            }
        }

        // Equivalente algebraicamente al criterio original para theta >= 0
        // y distancia > 0, evitando sqrt() y división en esta decisión.
        const double lado = 2.0 * nodo.mitad;
        bool aproximar =
            theta > 0.0 &&
            distancia2 > 0.0 &&
            lado * lado < theta2 * distancia2 &&
            !contiene;

        if (aproximar) {

            double r2 = distancia2 + EPSILON*EPSILON;

            double factor =
                G * nodo.masa_total
                / (r2 * sqrt(r2));

            ax += factor * dx;
            ay += factor * dy;
            az += factor * dz;

        } else {

            for (int h = 7; h >= 0; h--) {

                if (nodo.hijos[h] >= 0) {

                    if (pendientes >= TAM_PILA) {
                        resultados[i] = {NAN, NAN, NAN};
                        return;
                    }

                    pila[pendientes++] = nodo.hijos[h];
                }
            }
        }
    }

    resultados[i] = {ax, ay, az};
}


// Referencia directa secuencial.
void calcular_directo_cpu(
    const std::vector<Particula>& particulas,
    std::vector<Aceleracion>& resultados
) {
    int n = (int)particulas.size();

    resultados.resize(n);

    for (int i = 0; i < n; i++) {

        double ax = 0.0;
        double ay = 0.0;
        double az = 0.0;

        for (int j = 0; j < n; j++) {

            if (i == j) continue;

            double dx =
                particulas[j].posicion[0]
                - particulas[i].posicion[0];

            double dy =
                particulas[j].posicion[1]
                - particulas[i].posicion[1];

            double dz =
                particulas[j].posicion[2]
                - particulas[i].posicion[2];

            double r2 = dx*dx + dy*dy + dz*dz
                      + EPSILON*EPSILON;

            double factor =
                G * particulas[j].masa
                / (r2 * sqrt(r2));

            ax += factor * dx;
            ay += factor * dy;
            az += factor * dz;
        }

        resultados[i] = {ax, ay, az};
    }
}


bool validar(
    const char *nombre,
    const std::vector<Particula>& particulas
) {
    int n = (int)particulas.size();

    int raiz = construir_octree(particulas);

    if (raiz < 0) return false;

    printf("\nCaso: %s\n", nombre);
    printf("Particulas: %d\n", n);
    printf("Nodos: %zu\n", nodos.size());

    std::vector<Aceleracion> cpu;
    std::vector<Aceleracion> gpu(n);

    calcular_directo_cpu(particulas, cpu);

    Particula *d_particulas = nullptr;
    Nodo *d_nodos = nullptr;
    int *d_indices = nullptr;
    Aceleracion *d_resultados = nullptr;

    CUDA_CHECK(cudaMalloc(
        (void**)&d_particulas,
        n*sizeof(Particula)
    ));

    CUDA_CHECK(cudaMalloc(
        (void**)&d_nodos,
        nodos.size()*sizeof(Nodo)
    ));

    CUDA_CHECK(cudaMalloc(
        (void**)&d_indices,
        indices_hojas.size()*sizeof(int)
    ));

    CUDA_CHECK(cudaMalloc(
        (void**)&d_resultados,
        n*sizeof(Aceleracion)
    ));

    CUDA_CHECK(cudaMemcpy(
        d_particulas,
        particulas.data(),
        n*sizeof(Particula),
        cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        d_nodos,
        nodos.data(),
        nodos.size()*sizeof(Nodo),
        cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        d_indices,
        indices_hojas.data(),
        indices_hojas.size()*sizeof(int),
        cudaMemcpyHostToDevice
    ));

    double valores_theta[] = {0.0, 0.5, 1.0};

    bool correcto = true;

    for (double theta : valores_theta) {

        int bloques = (n + TAM_BLOQUE - 1) / TAM_BLOQUE;

        kernel_barnes_hut<<<bloques, TAM_BLOQUE>>>(
            d_particulas,
            n,
            d_nodos,
            d_indices,
            raiz,
            theta,
            d_resultados
        );

        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaMemcpy(
            gpu.data(),
            d_resultados,
            n*sizeof(Aceleracion),
            cudaMemcpyDeviceToHost
        ));

        double error_maximo = 0.0;
        double suma_error2 = 0.0;
        double suma_referencia2 = 0.0;

        for (int i = 0; i < n; i++) {

            double diferencias[3] = {
                gpu[i].x - cpu[i].x,
                gpu[i].y - cpu[i].y,
                gpu[i].z - cpu[i].z
            };

            double valores[3] = {
                cpu[i].x, cpu[i].y, cpu[i].z
            };

            for (int e = 0; e < 3; e++) {

                double error = fabs(diferencias[e]);

                if (!isfinite(error)) {
                    correcto = false;
                }

                if (error > error_maximo) {
                    error_maximo = error;
                }

                suma_error2 +=
                    diferencias[e]*diferencias[e];

                suma_referencia2 +=
                    valores[e]*valores[e];
            }
        }

        double error_relativo =
            sqrt(suma_error2) /
            fmax(sqrt(suma_referencia2), 1e-15);

        printf(
            "Theta=%.1f | Error maximo=%.12e "
            "| Error relativo=%.8f%%\n",
            theta,
            error_maximo,
            error_relativo*100.0
        );

        if (theta == 0.0 && error_maximo > 1e-9) {
            correcto = false;
        }
    }

    CUDA_CHECK(cudaFree(d_particulas));
    CUDA_CHECK(cudaFree(d_nodos));
    CUDA_CHECK(cudaFree(d_indices));
    CUDA_CHECK(cudaFree(d_resultados));

    return correcto;
}


