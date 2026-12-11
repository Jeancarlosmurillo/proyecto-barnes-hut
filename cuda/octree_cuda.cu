#include <cstdio>
#include <cmath>
#include <vector>
#include "octree_cuda.cuh"

int main() {
    printf("=== VALIDACION OCTREE CUDA ===\n");
    std::vector<Particula> particulas(6);
    for (int i = 0; i < 6; ++i) particulas[i] = {{0.0, 0.0, 0.0}, 1.0};
    particulas[5].posicion[0] = 1.0;

    const int raiz = construir_octree(particulas);
    if (raiz < 0) return 1;
    const Nodo& root = nodos[raiz];

    int frecuencias[6] = {0};
    for (int id : indices_hojas) {
        if (id < 0 || id >= 6) return 1;
        ++frecuencias[id];
    }
    for (int f : frecuencias) if (f != 1) return 1;

    const bool ok = nodos.size() == 34 && indices_hojas.size() == 6 &&
        std::fabs(root.masa_total - 6.0) < 1e-12 &&
        std::fabs(root.centro_masa[0] - 1.0 / 6.0) < 1e-12 &&
        std::fabs(root.centro_masa[1]) < 1e-12 &&
        std::fabs(root.centro_masa[2]) < 1e-12;
    printf("Particulas: %zu | Nodos: %zu | Indices: %zu\n",
           particulas.size(), nodos.size(), indices_hojas.size());
    printf("Masa total: %.12f | CM: (%.12f, %.12f, %.12f)\n",
           root.masa_total, root.centro_masa[0], root.centro_masa[1], root.centro_masa[2]);
    // Caso escalable: verifica que cada índice aparezca exactamente una vez.
    std::vector<Particula> grandes(4096);
    double masa_esperada = 0.0;
    for (int i = 0; i < static_cast<int>(grandes.size()); ++i) {
        grandes[i].posicion[0] = ((i * 37) % 1009) / 1009.0;
        grandes[i].posicion[1] = ((i * 67) % 1013) / 1013.0;
        grandes[i].posicion[2] = ((i * 97) % 1019) / 1019.0;
        grandes[i].masa = 0.5 + (i % 7) * 0.1;
        masa_esperada += grandes[i].masa;
    }

    bool caso_grande = construir_octree(grandes) >= 0;
    std::vector<unsigned char> vistos(grandes.size(), 0);
    for (int id : indices_hojas) {
        if (id < 0 || id >= static_cast<int>(vistos.size())) {
            caso_grande = false;
            break;
        }
        ++vistos[id];
    }
    for (unsigned char veces : vistos)
        if (veces != 1) caso_grande = false;
    if (caso_grande &&
        std::fabs(nodos[0].masa_total - masa_esperada) > 1e-9)
        caso_grande = false;

    // Caso degenerado: partículas coincidentes terminan por profundidad.
    std::vector<Particula> coincidentes(32);
    for (auto& p : coincidentes)
        p = {{0.25, -0.5, 0.75}, 1.0};
    bool caso_degenerado = construir_octree(coincidentes) >= 0 &&
                           indices_hojas.size() == coincidentes.size();
    if (caso_degenerado) {
        for (int id : indices_hojas)
            if (id < 0 || id >= static_cast<int>(coincidentes.size()))
                caso_degenerado = false;
    }

    printf("Caso 4096 particulas: %s | Caso coincidente: %s\n",
           caso_grande ? "OK" : "FALLIDO",
           caso_degenerado ? "OK" : "FALLIDO");
    const bool todo_ok = ok && caso_grande && caso_degenerado;
    printf(todo_ok ? "VALIDACION OCTREE SUPERADA\n" : "VALIDACION OCTREE FALLIDA\n");
    return todo_ok ? 0 : 1;
}
