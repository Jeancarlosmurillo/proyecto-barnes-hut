#include <cstdio>
#include <vector>

#include "barnes_hut_cuda.cuh"

int main() {
    printf("=== VALIDACION BARNES-HUT CUDA ===\n");

    std::vector<Particula> normales(10);

    for (int i = 0; i < 10; i++) {
        normales[i].masa = 1.0 + i * 0.1;
        normales[i].posicion[0] = i * 0.13;
        normales[i].posicion[1] = (i % 3) * 0.27;
        normales[i].posicion[2] = (i % 4) * 0.19;
    }

    std::vector<Particula> coincidentes(6);
    for (int i = 0; i < 6; i++) {
        coincidentes[i] = {{0.0, 0.0, 0.0}, 1.0};
    }
    coincidentes[5].posicion[0] = 1.0;

    bool caso1 = validar("Distribucion normal", normales);
    bool caso2 = validar("Particulas coincidentes", coincidentes);

    if (caso1 && caso2) {
        printf("\nVALIDACION BARNES-HUT CUDA SUPERADA\n");
        return 0;
    }

    printf("\nVALIDACION BARNES-HUT CUDA FALLIDA\n");
    return 1;
}
