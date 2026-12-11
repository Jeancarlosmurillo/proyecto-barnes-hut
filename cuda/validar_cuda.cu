
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <limits>

#include "integrador_cuda.cuh"

// Referencia secuencial Barnes-Hut.
void calcular_aceleraciones_cpu(
    const std::vector<ParticulaSimulacion>& particulas,
    std::vector<Aceleracion>& aceleraciones,
    double theta
) {
    std::vector<Particula> datos = convertir_particulas(particulas);

    int raiz = construir_octree(datos);
    int n = (int)datos.size();

    if (raiz < 0) {
        fprintf(stderr, "Error construyendo octree CPU\n");
        exit(EXIT_FAILURE);
    }

    aceleraciones.resize(n);

    for (int i = 0; i < n; i++) {
        double ax = 0.0, ay = 0.0, az = 0.0;
        const double theta2 = theta * theta;

        int pila[TAM_PILA];
        int pendientes = 0;
        pila[pendientes++] = raiz;

        while (pendientes > 0) {
            int indice = pila[--pendientes];
            const Nodo& nodo = nodos[indice];

            if (nodo.masa_total <= 0.0) continue;

            if (nodo.inicio >= 0) {
                for (int k = 0; k < nodo.cantidad; k++) {
                    int j = indices_hojas[nodo.inicio + k];
                    if (j == i) continue;

                    double dx = datos[j].posicion[0] - datos[i].posicion[0];
                    double dy = datos[j].posicion[1] - datos[i].posicion[1];
                    double dz = datos[j].posicion[2] - datos[i].posicion[2];

                    double r2 = dx * dx + dy * dy + dz * dz
                              + EPSILON * EPSILON;

                    double factor = G * datos[j].masa /
                                    (r2 * sqrt(r2));

                    ax += factor * dx;
                    ay += factor * dy;
                    az += factor * dz;
                }
                continue;
            }

            double dx = nodo.centro_masa[0] - datos[i].posicion[0];
            double dy = nodo.centro_masa[1] - datos[i].posicion[1];
            double dz = nodo.centro_masa[2] - datos[i].posicion[2];

            const double distancia2 = dx * dx + dy * dy + dz * dz;

            bool contiene = true;

            for (int e = 0; e < 3; e++) {
                if (fabs(datos[i].posicion[e] - nodo.centro[e]) > nodo.mitad) {
                    contiene = false;
                }
            }

            const double lado = 2.0 * nodo.mitad;
            bool aproximar =
                theta > 0.0 && distancia2 > 0.0 &&
                lado * lado < theta2 * distancia2 && !contiene;

            if (aproximar) {
                double r2 = distancia2 + EPSILON * EPSILON;
                double factor = G * nodo.masa_total /
                                (r2 * sqrt(r2));

                ax += factor * dx;
                ay += factor * dy;
                az += factor * dz;
            } else {
                for (int h = 7; h >= 0; h--) {
                    if (nodo.hijos[h] >= 0) {
                        if (pendientes >= TAM_PILA) {
                            fprintf(stderr, "Desbordamiento de pila CPU\n");
                            exit(EXIT_FAILURE);
                        }

                        pila[pendientes++] = nodo.hijos[h];
                    }
                }
            }
        }

        aceleraciones[i] = {ax, ay, az};
    }
}

// Integrador Leapfrog de referencia CPU.
void paso_leapfrog_cpu(
    std::vector<ParticulaSimulacion>& particulas,
    double dt,
    double theta
) {
    std::vector<Aceleracion> aceleraciones;

    calcular_aceleraciones_cpu(particulas, aceleraciones, theta);

    int n = (int)particulas.size();

    // Primer medio paso de velocidad.
    for (int i = 0; i < n; i++) {
        particulas[i].velocidad[0] += 0.5 * dt * aceleraciones[i].x;
        particulas[i].velocidad[1] += 0.5 * dt * aceleraciones[i].y;
        particulas[i].velocidad[2] += 0.5 * dt * aceleraciones[i].z;
    }

    // Actualización de posiciones.
    for (int i = 0; i < n; i++) {
        for (int e = 0; e < 3; e++) {
            particulas[i].posicion[e] += dt * particulas[i].velocidad[e];
        }
    }

    // Segundo cálculo de aceleraciones.
    calcular_aceleraciones_cpu(particulas, aceleraciones, theta);

    // Segundo medio paso de velocidad.
    for (int i = 0; i < n; i++) {
        particulas[i].velocidad[0] += 0.5 * dt * aceleraciones[i].x;
        particulas[i].velocidad[1] += 0.5 * dt * aceleraciones[i].y;
        particulas[i].velocidad[2] += 0.5 * dt * aceleraciones[i].z;
    }
}

// Calcula la diferencia absoluta maxima entre dos vectores
// de aceleraciones.

double error_maximo_aceleracion(
    const std::vector<Aceleracion>& cpu,
    const std::vector<Aceleracion>& gpu
) {
    if (cpu.size() != gpu.size()) {
        fprintf(stderr,
                "Los vectores de aceleracion tienen tamanos diferentes\n");
        exit(EXIT_FAILURE);
    }

    double error = 0.0;
    size_t particula_maxima = 0;
    int componente_maxima = 0;

    for (size_t i = 0; i < cpu.size(); i++) {
        const double componentes_cpu[3] = {cpu[i].x, cpu[i].y, cpu[i].z};
        const double componentes_gpu[3] = {gpu[i].x, gpu[i].y, gpu[i].z};
        for (int e = 0; e < 3; ++e) {
            if (!std::isfinite(componentes_cpu[e]) ||
                !std::isfinite(componentes_gpu[e])) {
                fprintf(stderr,
                        "Aceleracion no finita en particula %zu componente %d\n",
                        i, e);
                return std::numeric_limits<double>::infinity();
            }
        }

        double diferencias[3] = {
            fabs(cpu[i].x - gpu[i].x),
            fabs(cpu[i].y - gpu[i].y),
            fabs(cpu[i].z - gpu[i].z)
        };

        for (int e = 0; e < 3; e++) {
            if (diferencias[e] > error) {
                error = diferencias[e];
                particula_maxima = i;
                componente_maxima = e;
            }
        }
    }

    const char* nombres[] = {"X", "Y", "Z"};

    printf(
        "Mayor diferencia aceleracion | Particula: %zu | Componente: %s | CPU: %.12e | CUDA: %.12e | Error: %.12e\n",
        particula_maxima,
        nombres[componente_maxima],
        componente_maxima == 0 ? cpu[particula_maxima].x :
        componente_maxima == 1 ? cpu[particula_maxima].y :
                                 cpu[particula_maxima].z,
        componente_maxima == 0 ? gpu[particula_maxima].x :
        componente_maxima == 1 ? gpu[particula_maxima].y :
                                 gpu[particula_maxima].z,
        error
    );

    return error;
}

int main(int argc, char* argv[]) {
    int N = 100;
    int PASOS = 20;
    const double DT = 0.001;
    double THETA = 0.5;

    if (argc > 1) N = atoi(argv[1]);
    if (argc > 2) PASOS = atoi(argv[2]);
    if (argc > 3) THETA = atof(argv[3]);

    if (N < 1 || PASOS < 1 || !std::isfinite(THETA) || THETA < 0.0) {
        fprintf(stderr,
                "Uso: %s [particulas] [pasos] [theta]\n",
                argv[0]);
        return 1;
    }

    std::vector<ParticulaSimulacion> cpu(N);
    std::vector<ParticulaSimulacion> gpu(N);

    // Condiciones iniciales deterministas.
    for (int i = 0; i < N; i++) {
        double x = (i * 37 % 101) / 101.0;
        double y = (i * 67 % 103) / 103.0;
        double z = (i * 97 % 107) / 107.0;
        double masa = 0.5 + (i % 7) * 0.1;

        cpu[i] = {{x, y, z}, {0.0, 0.0, 0.0}, masa};
        gpu[i] = cpu[i];
    }

    printf("=== VALIDACION CPU VS CUDA ===\n");
    printf("Particulas: %d\n", N);
    printf("Pasos: %d\n", PASOS);
    printf("Theta: %.2f\n", THETA);

    // -------------------------------------------------
    // 1. Comparacion inicial de aceleraciones CPU vs CUDA.
    // -------------------------------------------------

    std::vector<Aceleracion> aceleraciones_cpu;
    std::vector<Aceleracion> aceleraciones_gpu;

    calcular_aceleraciones_cpu(
        cpu,
        aceleraciones_cpu,
        THETA
    );

    calcular_aceleraciones_integrador(
        gpu,
        aceleraciones_gpu,
        THETA
    );

    double error_aceleracion_inicial =
        error_maximo_aceleracion(
            aceleraciones_cpu,
            aceleraciones_gpu
        );

    printf(
        "Error maximo aceleracion inicial: %.12e\n",
        error_aceleracion_inicial
    );

    // -------------------------------------------------
    // 2. Simulacion y errores por cada paso.
    // -------------------------------------------------



    


for (int paso = 0; paso < PASOS; paso++) {

    std::vector<Aceleracion> cpu_sobre_cpu;
    std::vector<Aceleracion> cuda_sobre_cpu;
    std::vector<Aceleracion> cpu_sobre_gpu;
    std::vector<Aceleracion> cuda_sobre_gpu;

    // Estado CPU: ambos calculos utilizan exactamente el mismo estado.
    calcular_aceleraciones_cpu(cpu, cpu_sobre_cpu, THETA);
    calcular_aceleraciones_integrador(cpu, cuda_sobre_cpu, THETA);

    double error_mismo_estado_cpu = error_maximo_aceleracion(
        cpu_sobre_cpu, cuda_sobre_cpu
    );

    // Estado CUDA: ambos calculos utilizan exactamente el mismo estado.
    calcular_aceleraciones_cpu(gpu, cpu_sobre_gpu, THETA);
    calcular_aceleraciones_integrador(gpu, cuda_sobre_gpu, THETA);

    double error_mismo_estado_gpu = error_maximo_aceleracion(
        cpu_sobre_gpu, cuda_sobre_gpu
    );

    // Comparar las aceleraciones CPU sobre estados diferentes.
    double error_entre_estados = error_maximo_aceleracion(
        cpu_sobre_cpu, cpu_sobre_gpu
    );

    // Ejecutar los integradores independientes originales.
    paso_leapfrog_cpu(cpu, DT, THETA);
    paso_leapfrog_cuda(gpu, DT, THETA);

    double error_posicion_paso = 0.0;
    double error_velocidad_paso = 0.0;

    for (int i = 0; i < N; i++) {
        for (int e = 0; e < 3; e++) {
            error_posicion_paso = std::max(
                error_posicion_paso,
                fabs(cpu[i].posicion[e] - gpu[i].posicion[e])
            );

            error_velocidad_paso = std::max(
                error_velocidad_paso,
                fabs(cpu[i].velocidad[e] - gpu[i].velocidad[e])
            );
        }
    }

    printf(
        "Paso %d | Aceleracion mismo estado CPU: %.12e | mismo estado CUDA: %.12e | diferencia entre estados: %.12e\n",
        paso + 1,
        error_mismo_estado_cpu,
        error_mismo_estado_gpu,
        error_entre_estados
    );

    printf(
        "Paso %d | Error posicion: %.12e | Error velocidad: %.12e\n",
        paso + 1,
        error_posicion_paso,
        error_velocidad_paso
    );
}

    // -------------------------------------------------
    // 3. Comparacion final de aceleraciones.
    //    Ambos calculos utilizan exactamente el mismo estado.
    // -------------------------------------------------

    std::vector<ParticulaSimulacion> estado_comun = cpu;

    calcular_aceleraciones_cpu(
        estado_comun,
        aceleraciones_cpu,
        THETA
    );

    calcular_aceleraciones_integrador(
        estado_comun,
        aceleraciones_gpu,
        THETA
    );

    double error_aceleracion_final =
        error_maximo_aceleracion(
            aceleraciones_cpu,
            aceleraciones_gpu
        );

    printf(
        "Error maximo aceleracion final (mismo estado): %.12e\n",
        error_aceleracion_final
    );

    // -------------------------------------------------
    // 4. Validacion final de posiciones y velocidades.
    // -------------------------------------------------

    double error_posicion = 0.0;
    double error_velocidad = 0.0;
    bool estados_finitos = true;

    for (int i = 0; i < N; i++) {
        for (int e = 0; e < 3; e++) {
            if (!std::isfinite(cpu[i].posicion[e]) ||
                !std::isfinite(gpu[i].posicion[e]) ||
                !std::isfinite(cpu[i].velocidad[e]) ||
                !std::isfinite(gpu[i].velocidad[e])) {
                estados_finitos = false;
            }

            error_posicion = std::max(
                error_posicion,
                fabs(cpu[i].posicion[e] - gpu[i].posicion[e])
            );

            error_velocidad = std::max(
                error_velocidad,
                fabs(cpu[i].velocidad[e] - gpu[i].velocidad[e])
            );
        }
    }

    printf("Error maximo posicion: %.12e\n", error_posicion);
    printf("Error maximo velocidad: %.12e\n", error_velocidad);

    // -------------------------------------------------
    // 5. Resultado de la validacion.
    // -------------------------------------------------

    if (estados_finitos &&
        std::isfinite(error_aceleracion_inicial) &&
        std::isfinite(error_aceleracion_final) &&
        error_aceleracion_inicial < 1e-9 &&
        error_aceleracion_final < 1e-9 &&
        error_posicion < 1e-9 &&
        error_velocidad < 1e-9) {

        printf("VALIDACION CPU VS CUDA SUPERADA\n");
        liberar_memoria_cuda_integrador();
        return 0;
    }

    printf("VALIDACION CPU VS CUDA FALLIDA\n");
    liberar_memoria_cuda_integrador();
    return 1;
}
