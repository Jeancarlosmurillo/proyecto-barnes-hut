#ifndef OCTREE_OMP_H
#define OCTREE_OMP_H

#include "octree.h"

NodoOctree *construir_octree_omp(
    const Particula *particulas,
    int cantidad,
    int hilos
);

#endif
