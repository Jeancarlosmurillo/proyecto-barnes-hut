#include <cstdio>
#include <cmath>
#include <vector>

#include "integrador_cuda.cuh"

int main() {
    printf("=== VALIDACION LEAPFROG CUDA ===\n");

    std::vector<ParticulaSimulacion> particulas(2);
    particulas[0] = {{-1.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, 1.0};
    particulas[1] = {{ 1.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, 1.0};

    const double distancia_inicial = 2.0;
    const double dt = 0.001;
    const double theta = 0.5;
    const int pasos = 100;

    for (int i = 0; i < pasos; i++) {
        paso_leapfrog_cuda(particulas, dt, theta);
    }

    double distancia_final =
        particulas[1].posicion[0] - particulas[0].posicion[0];

    double momento =
        particulas[0].masa * particulas[0].velocidad[0] +
        particulas[1].masa * particulas[1].velocidad[0];

    printf("Particulas: 2\n");
    printf("Pasos: %d\n", pasos);
    printf("Distancia inicial: %.12f\n", distancia_inicial);
    printf("Distancia final: %.12f\n", distancia_final);
    printf("Momento total X: %.12e\n", momento);

    bool correcto =
        std::isfinite(distancia_final) &&
        distancia_final > 0.0 &&
        distancia_final < distancia_inicial &&
        particulas[0].velocidad[0] > 0.0 &&
        particulas[1].velocidad[0] < 0.0 &&
        std::fabs(momento) < 1e-10;

    liberar_memoria_cuda_integrador();

    if (correcto) {
        printf("VALIDACION LEAPFROG CUDA SUPERADA\n");
        return 0;
    }

    printf("VALIDACION LEAPFROG CUDA FALLIDA\n");
    return 1;
}
