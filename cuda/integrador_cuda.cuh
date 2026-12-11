#pragma once

#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <cstddef>
#include <chrono>
#include <cuda_runtime.h>

#include "barnes_hut_cuda.cuh"

struct ParticulaSimulacion {
    double posicion[3];
    double velocidad[3];
    double masa;
};


// Memoria CUDA persistente reutilizada durante la simulacion.
struct MemoriaCUDAIntegrador {
    Particula* d_particulas = nullptr;
    Nodo* d_nodos = nullptr;
    int* d_indices = nullptr;
    Aceleracion* d_aceleraciones = nullptr;
    ParticulaSimulacion* d_estado = nullptr;

    size_t capacidad_particulas = 0;
    size_t capacidad_nodos = 0;
    size_t capacidad_indices = 0;
    size_t capacidad_aceleraciones = 0;
    size_t capacidad_estado = 0;
};

static MemoriaCUDAIntegrador memoria_cuda;

// Acumuladores de rendimiento. Los tiempos CUDA se miden con eventos,
// mientras que el trabajo de CPU se mide con std::chrono.
struct EstadisticasCUDAIntegrador {
    double conversion_particulas_ms = 0.0;
    double construccion_octree_ms = 0.0;
    double transferencia_h2d_ms = 0.0;
    double kernel_barnes_hut_ms = 0.0;
    double kernel_integrador_ms = 0.0;
    double transferencia_d2h_ms = 0.0;
    double tiempo_total_ms = 0.0;
};

static EstadisticasCUDAIntegrador estadisticas_cuda_integrador;
static cudaEvent_t evento_cuda_inicio = nullptr;
static cudaEvent_t evento_cuda_fin = nullptr;

inline void reiniciar_estadisticas_cuda_integrador() {
    estadisticas_cuda_integrador = EstadisticasCUDAIntegrador{};
}

inline const EstadisticasCUDAIntegrador& obtener_estadisticas_cuda_integrador() {
    return estadisticas_cuda_integrador;
}

inline void asegurar_eventos_medicion_cuda() {
    if (evento_cuda_inicio == nullptr) {
        CUDA_CHECK(cudaEventCreate(&evento_cuda_inicio));
        CUDA_CHECK(cudaEventCreate(&evento_cuda_fin));
    }
}

inline void iniciar_medicion_cuda() {
    asegurar_eventos_medicion_cuda();
    CUDA_CHECK(cudaEventRecord(evento_cuda_inicio));
}

inline double finalizar_medicion_cuda() {
    CUDA_CHECK(cudaEventRecord(evento_cuda_fin));
    CUDA_CHECK(cudaEventSynchronize(evento_cuda_fin));
    float milisegundos = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&milisegundos, evento_cuda_inicio, evento_cuda_fin));
    return static_cast<double>(milisegundos);
}


// Reserva memoria solamente cuando la capacidad actual no es suficiente.
template <typename T>
void asegurar_memoria_cuda(
    T*& dispositivo,
    size_t& capacidad,
    size_t requerida
) {
    if (requerida <= capacidad) {
        return;
    }

    size_t nueva_capacidad = capacidad > 0 ? capacidad : 1;

    while (nueva_capacidad < requerida) {
        nueva_capacidad *= 2;
    }

    T* nuevo_dispositivo = nullptr;

    CUDA_CHECK(cudaMalloc(
        (void**)&nuevo_dispositivo,
        nueva_capacidad * sizeof(T)
    ));

    if (dispositivo != nullptr) {
        CUDA_CHECK(cudaFree(dispositivo));
    }

    dispositivo = nuevo_dispositivo;
    capacidad = nueva_capacidad;
}


// Convierte las particulas de simulacion al formato del octree.
std::vector<Particula> convertir_particulas(
    const std::vector<ParticulaSimulacion>& entrada
) {
    std::vector<Particula> salida(entrada.size());

    for (int i = 0; i < (int)entrada.size(); i++) {
        for (int e = 0; e < 3; e++) {
            salida[i].posicion[e] = entrada[i].posicion[e];
        }

        salida[i].masa = entrada[i].masa;
    }

    return salida;
}


// Primer medio Kick y Drift: un hilo por particula.
__global__ void kernel_kick_drift(
    ParticulaSimulacion* particulas,
    const Aceleracion* aceleraciones,
    int cantidad,
    double dt
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= cantidad) return;

    particulas[i].velocidad[0] +=
        0.5 * dt * aceleraciones[i].x;

    particulas[i].velocidad[1] +=
        0.5 * dt * aceleraciones[i].y;

    particulas[i].velocidad[2] +=
        0.5 * dt * aceleraciones[i].z;

    particulas[i].posicion[0] +=
        dt * particulas[i].velocidad[0];

    particulas[i].posicion[1] +=
        dt * particulas[i].velocidad[1];

    particulas[i].posicion[2] +=
        dt * particulas[i].velocidad[2];
}


// Segundo medio Kick: un hilo por particula.
__global__ void kernel_segundo_kick(
    ParticulaSimulacion* particulas,
    const Aceleracion* aceleraciones,
    int cantidad,
    double dt
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= cantidad) return;

    particulas[i].velocidad[0] +=
        0.5 * dt * aceleraciones[i].x;

    particulas[i].velocidad[1] +=
        0.5 * dt * aceleraciones[i].y;

    particulas[i].velocidad[2] +=
        0.5 * dt * aceleraciones[i].z;
}


// Calcula aceleraciones mediante Barnes-Hut CUDA.
// Los buffers se reutilizan entre llamadas. La copia de resultados a CPU
// es opcional para evitar un viaje GPU->CPU->GPU dentro del integrador.
static void calcular_aceleraciones_integrador_interno(
    const std::vector<ParticulaSimulacion>& particulas,
    std::vector<Aceleracion>* resultados_host,
    double theta
) {
    int cantidad = (int)particulas.size();

    if (cantidad == 0) {
        if (resultados_host != nullptr) resultados_host->clear();
        return;
    }

    auto inicio_conversion = std::chrono::steady_clock::now();
    std::vector<Particula> datos = convertir_particulas(particulas);
    auto fin_conversion = std::chrono::steady_clock::now();
    estadisticas_cuda_integrador.conversion_particulas_ms +=
        std::chrono::duration<double, std::milli>(fin_conversion - inicio_conversion).count();

    auto inicio_octree = std::chrono::steady_clock::now();
    int raiz = construir_octree(datos);
    auto fin_octree = std::chrono::steady_clock::now();
    estadisticas_cuda_integrador.construccion_octree_ms +=
        std::chrono::duration<double, std::milli>(fin_octree - inicio_octree).count();

    if (raiz < 0) {
        fprintf(stderr, "Error construyendo octree\n");
        exit(EXIT_FAILURE);
    }

    asegurar_memoria_cuda(
        memoria_cuda.d_particulas,
        memoria_cuda.capacidad_particulas,
        cantidad
    );
    asegurar_memoria_cuda(
        memoria_cuda.d_nodos,
        memoria_cuda.capacidad_nodos,
        nodos.size()
    );
    asegurar_memoria_cuda(
        memoria_cuda.d_indices,
        memoria_cuda.capacidad_indices,
        indices_hojas.size()
    );
    asegurar_memoria_cuda(
        memoria_cuda.d_aceleraciones,
        memoria_cuda.capacidad_aceleraciones,
        cantidad
    );

    iniciar_medicion_cuda();
    CUDA_CHECK(cudaMemcpy(
        memoria_cuda.d_particulas, datos.data(),
        cantidad * sizeof(Particula), cudaMemcpyHostToDevice
    ));
    CUDA_CHECK(cudaMemcpy(
        memoria_cuda.d_nodos, nodos.data(),
        nodos.size() * sizeof(Nodo), cudaMemcpyHostToDevice
    ));
    CUDA_CHECK(cudaMemcpy(
        memoria_cuda.d_indices, indices_hojas.data(),
        indices_hojas.size() * sizeof(int), cudaMemcpyHostToDevice
    ));
    estadisticas_cuda_integrador.transferencia_h2d_ms += finalizar_medicion_cuda();

    int bloques = (cantidad + TAM_BLOQUE - 1) / TAM_BLOQUE;
    iniciar_medicion_cuda();
    kernel_barnes_hut<<<bloques, TAM_BLOQUE>>>(
        memoria_cuda.d_particulas, cantidad, memoria_cuda.d_nodos,
        memoria_cuda.d_indices, raiz, theta, memoria_cuda.d_aceleraciones
    );
    CUDA_CHECK(cudaGetLastError());
    estadisticas_cuda_integrador.kernel_barnes_hut_ms += finalizar_medicion_cuda();

    if (resultados_host != nullptr) {
        resultados_host->resize(cantidad);
        iniciar_medicion_cuda();
        CUDA_CHECK(cudaMemcpy(
            resultados_host->data(), memoria_cuda.d_aceleraciones,
            cantidad * sizeof(Aceleracion), cudaMemcpyDeviceToHost
        ));
        estadisticas_cuda_integrador.transferencia_d2h_ms += finalizar_medicion_cuda();
    }
}

// Interfaz pública: calcula y devuelve aceleraciones en CPU.
void calcular_aceleraciones_integrador(
    const std::vector<ParticulaSimulacion>& particulas,
    std::vector<Aceleracion>& aceleraciones,
    double theta
) {
    calcular_aceleraciones_integrador_interno(
        particulas, &aceleraciones, theta
    );
}


// Integrador Leapfrog Kick-Drift-Kick.
// La memoria del estado y de las aceleraciones se reutiliza.
void paso_leapfrog_cuda(
    std::vector<ParticulaSimulacion>& particulas,
    double dt,
    double theta
) {
    auto inicio_total = std::chrono::steady_clock::now();
    int cantidad = (int)particulas.size();

    if (cantidad == 0) return;

    if (!std::isfinite(dt) || dt <= 0.0 ||
        !std::isfinite(theta) || theta < 0.0) {
        fprintf(stderr, "Parametros invalidos en Leapfrog CUDA\n");
        exit(EXIT_FAILURE);
    }

    asegurar_memoria_cuda(
        memoria_cuda.d_estado,
        memoria_cuda.capacidad_estado,
        cantidad
    );

    asegurar_memoria_cuda(
        memoria_cuda.d_aceleraciones,
        memoria_cuda.capacidad_aceleraciones,
        cantidad
    );

    iniciar_medicion_cuda();
    CUDA_CHECK(cudaMemcpy(
        memoria_cuda.d_estado, particulas.data(),
        cantidad * sizeof(ParticulaSimulacion), cudaMemcpyHostToDevice
    ));
    estadisticas_cuda_integrador.transferencia_h2d_ms += finalizar_medicion_cuda();

    int bloques =
        (cantidad + TAM_BLOQUE - 1) / TAM_BLOQUE;

    // 1. Primera aceleracion. El resultado permanece en GPU.
    calcular_aceleraciones_integrador_interno(
        particulas, nullptr, theta
    );

    // 2. Primer Kick y Drift en GPU, sin copiar aceleraciones a CPU.

    iniciar_medicion_cuda();
    kernel_kick_drift<<<bloques, TAM_BLOQUE>>>(
        memoria_cuda.d_estado, memoria_cuda.d_aceleraciones, cantidad, dt
    );
    CUDA_CHECK(cudaGetLastError());
    estadisticas_cuda_integrador.kernel_integrador_ms += finalizar_medicion_cuda();

    // Recuperar posiciones actualizadas para construir el nuevo octree.
    iniciar_medicion_cuda();
    CUDA_CHECK(cudaMemcpy(
        particulas.data(), memoria_cuda.d_estado,
        cantidad * sizeof(ParticulaSimulacion), cudaMemcpyDeviceToHost
    ));
    estadisticas_cuda_integrador.transferencia_d2h_ms += finalizar_medicion_cuda();

    // 3. Segunda aceleracion sobre las nuevas posiciones.
    // El resultado permanece en GPU para el segundo Kick.
    calcular_aceleraciones_integrador_interno(
        particulas, nullptr, theta
    );

    // 4. Segundo Kick en GPU.

    iniciar_medicion_cuda();
    kernel_segundo_kick<<<bloques, TAM_BLOQUE>>>(
        memoria_cuda.d_estado, memoria_cuda.d_aceleraciones, cantidad, dt
    );
    CUDA_CHECK(cudaGetLastError());
    estadisticas_cuda_integrador.kernel_integrador_ms += finalizar_medicion_cuda();

    // Recuperar el estado final.
    iniciar_medicion_cuda();
    CUDA_CHECK(cudaMemcpy(
        particulas.data(), memoria_cuda.d_estado,
        cantidad * sizeof(ParticulaSimulacion), cudaMemcpyDeviceToHost
    ));
    estadisticas_cuda_integrador.transferencia_d2h_ms += finalizar_medicion_cuda();

    auto fin_total = std::chrono::steady_clock::now();
    estadisticas_cuda_integrador.tiempo_total_ms +=
        std::chrono::duration<double, std::milli>(fin_total - inicio_total).count();
}


// Liberacion explicita de los buffers persistentes.
// Puede llamarse al finalizar la simulacion.
void liberar_memoria_cuda_integrador() {
    if (memoria_cuda.d_particulas != nullptr) {
        CUDA_CHECK(cudaFree(memoria_cuda.d_particulas));
        memoria_cuda.d_particulas = nullptr;
    }

    if (memoria_cuda.d_nodos != nullptr) {
        CUDA_CHECK(cudaFree(memoria_cuda.d_nodos));
        memoria_cuda.d_nodos = nullptr;
    }

    if (memoria_cuda.d_indices != nullptr) {
        CUDA_CHECK(cudaFree(memoria_cuda.d_indices));
        memoria_cuda.d_indices = nullptr;
    }

    if (memoria_cuda.d_aceleraciones != nullptr) {
        CUDA_CHECK(cudaFree(memoria_cuda.d_aceleraciones));
        memoria_cuda.d_aceleraciones = nullptr;
    }

    if (memoria_cuda.d_estado != nullptr) {
        CUDA_CHECK(cudaFree(memoria_cuda.d_estado));
        memoria_cuda.d_estado = nullptr;
    }

    memoria_cuda.capacidad_particulas = 0;
    memoria_cuda.capacidad_nodos = 0;
    memoria_cuda.capacidad_indices = 0;
    memoria_cuda.capacidad_aceleraciones = 0;
    memoria_cuda.capacidad_estado = 0;

    if (evento_cuda_inicio != nullptr) {
        CUDA_CHECK(cudaEventDestroy(evento_cuda_inicio));
        CUDA_CHECK(cudaEventDestroy(evento_cuda_fin));
        evento_cuda_inicio = nullptr;
        evento_cuda_fin = nullptr;
    }
}
