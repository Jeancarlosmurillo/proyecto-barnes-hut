
#pragma once
#include <cstdio>
#include <cmath>
#include <vector>
#include <algorithm>
#include <limits>

#define MAX_PROFUNDIDAD 32
#define MIN_MITAD 1e-12

struct Particula {
    double posicion[3];
    double masa;
};

struct Nodo {
    double centro[3];
    double mitad;

    double masa_total;
    double centro_masa[3];

    int hijos[8];

    int inicio;
    int cantidad;

    Nodo() {
        mitad = 0.0;
        masa_total = 0.0;
        inicio = -1;
        cantidad = 0;

        for (int e = 0; e < 3; e++) {
            centro[e] = 0.0;
            centro_masa[e] = 0.0;
        }

        for (int h = 0; h < 8; h++) {
            hijos[h] = -1;
        }
    }
};

std::vector<Nodo> nodos;
std::vector<int> indices_hojas;


// Construye el octree con rangos contiguos de índices y un único buffer
// temporal reutilizable. Evita crear ocho std::vector por cada nodo.
int construir_nodo(
    const std::vector<Particula>& particulas,
    std::vector<int>& orden,
    std::vector<int>& temporal,
    int inicio, int fin,
    const double centro[3], double mitad, int profundidad
) {
    const int actual = static_cast<int>(nodos.size());
    Nodo nodo;
    nodo.mitad = mitad;
    for (int e = 0; e < 3; ++e) nodo.centro[e] = centro[e];

    double suma_ponderada[3] = {0.0, 0.0, 0.0};
    for (int pos = inicio; pos < fin; ++pos) {
        const Particula& p = particulas[orden[pos]];
        nodo.masa_total += p.masa;
        for (int e = 0; e < 3; ++e)
            suma_ponderada[e] += p.masa * p.posicion[e];
    }
    if (!std::isfinite(nodo.masa_total) || nodo.masa_total <= 0.0)
        return -1;
    for (int e = 0; e < 3; ++e)
        nodo.centro_masa[e] = suma_ponderada[e] / nodo.masa_total;

    nodos.push_back(nodo);
    const int cantidad = fin - inicio;
    if (cantidad <= 1 || profundidad >= MAX_PROFUNDIDAD || mitad <= MIN_MITAD) {
        nodos[actual].inicio = inicio;
        nodos[actual].cantidad = cantidad;
        return actual;
    }

    int conteos[8] = {0};
    for (int pos = inicio; pos < fin; ++pos) {
        const Particula& p = particulas[orden[pos]];
        int octante = 0;
        for (int e = 0; e < 3; ++e)
            if (p.posicion[e] >= centro[e]) octante |= (1 << e);
        ++conteos[octante];
    }

    int offsets[8], cursores[8];
    int acumulado = inicio;
    for (int h = 0; h < 8; ++h) {
        offsets[h] = acumulado;
        cursores[h] = acumulado;
        acumulado += conteos[h];
    }
    for (int pos = inicio; pos < fin; ++pos) {
        const int id = orden[pos];
        const Particula& p = particulas[id];
        int octante = 0;
        for (int e = 0; e < 3; ++e)
            if (p.posicion[e] >= centro[e]) octante |= (1 << e);
        temporal[cursores[octante]++] = id;
    }
    std::copy(temporal.begin() + inicio, temporal.begin() + fin,
              orden.begin() + inicio);

    const double nueva_mitad = mitad * 0.5;
    for (int h = 0; h < 8; ++h) {
        if (conteos[h] == 0) continue;
        double nuevo_centro[3];
        for (int e = 0; e < 3; ++e)
            nuevo_centro[e] = centro[e] +
                ((h & (1 << e)) ? nueva_mitad : -nueva_mitad);
        const int hijo = construir_nodo(
            particulas, orden, temporal, offsets[h],
            offsets[h] + conteos[h], nuevo_centro,
            nueva_mitad, profundidad + 1
        );
        if (hijo < 0) return -1;
        nodos[actual].hijos[h] = hijo;
    }
    return actual;
}

// Construcción del nodo raíz.
int construir_octree(
    const std::vector<Particula>& particulas
) {
    nodos.clear();
    indices_hojas.clear();

    if (particulas.empty() ||
        particulas.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
        return -1;
    nodos.reserve(particulas.size() * 2);

    double minimo[3];
    double maximo[3];

    for (int e = 0; e < 3; e++) {
        minimo[e] = particulas[0].posicion[e];
        maximo[e] = particulas[0].posicion[e];
    }

    for (const auto& p : particulas) {
        if (!std::isfinite(p.masa) || p.masa <= 0.0) {
            return -1;
        }

        for (int e = 0; e < 3; e++) {
            double x = p.posicion[e];

            if (!std::isfinite(x)) {
                return -1;
            }

            if (x < minimo[e]) minimo[e] = x;
            if (x > maximo[e]) maximo[e] = x;
        }
    }

    double centro[3];
    double mitad = 1e-9;

    for (int e = 0; e < 3; e++) {
        centro[e] = (minimo[e] + maximo[e]) / 2.0;

        double extension =
            (maximo[e] - minimo[e]) / 2.0;

        if (extension > mitad) {
            mitad = extension;
        }
    }

    std::vector<int> orden(particulas.size());
    std::vector<int> temporal(particulas.size());
    for (int i = 0; i < static_cast<int>(particulas.size()); ++i)
        orden[i] = i;

    const int raiz = construir_nodo(
        particulas, orden, temporal, 0,
        static_cast<int>(particulas.size()), centro, mitad * 1.01, 0
    );
    if (raiz >= 0) indices_hojas.swap(orden);
    return raiz;
}


