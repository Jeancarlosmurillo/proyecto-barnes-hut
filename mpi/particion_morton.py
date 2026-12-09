"""Utilidades para particionamiento espacial 3D mediante claves Morton.

Las claves Morton (Z-order) convierten una posición 3D normalizada en una
clave entera de 64 bits. El módulo no realiza comunicación MPI ni construye
el árbol esencial: prepara un orden espacial determinista que puede usarse
para repartir partículas entre ranks.
"""
from __future__ import annotations

import numpy as np

_BITS_PER_AXIS = 21
_MAX_COORD = (1 << _BITS_PER_AXIS) - 1


def _expandir_bits_21(valor: int) -> np.uint64:
    """Intercala 21 bits dejando dos espacios entre bits consecutivos."""
    x = np.uint64(valor) & np.uint64(0x1FFFFF)
    x = (x | (x << np.uint64(32))) & np.uint64(0x1F00000000FFFF)
    x = (x | (x << np.uint64(16))) & np.uint64(0x1F0000FF0000FF)
    x = (x | (x << np.uint64(8))) & np.uint64(0x100F00F00F00F00F)
    x = (x | (x << np.uint64(4))) & np.uint64(0x10C30C30C30C30C3)
    x = (x | (x << np.uint64(2))) & np.uint64(0x1249249249249249)
    return x


def calcular_claves_morton(posiciones: np.ndarray) -> np.ndarray:
    """Devuelve una clave Morton uint64 por fila de posiciones (N, 3).

    Cada eje se normaliza de forma independiente al bounding box global.
    Coordenadas degeneradas (mínimo == máximo) se asignan al centro entero.
    """
    puntos = np.asarray(posiciones, dtype=np.float64)
    if puntos.ndim != 2 or puntos.shape[1] != 3:
        raise ValueError("posiciones debe tener forma (N, 3)")
    if puntos.shape[0] == 0:
        return np.empty(0, dtype=np.uint64)
    if not np.all(np.isfinite(puntos)):
        raise ValueError("Las posiciones deben ser finitas")

    minimo = puntos.min(axis=0)
    extension = puntos.max(axis=0) - minimo
    normalizadas = np.full_like(puntos, 0.5)
    activos = extension > 0.0
    normalizadas[:, activos] = (
        (puntos[:, activos] - minimo[activos]) / extension[activos]
    )
    cuantizadas = np.rint(
        np.clip(normalizadas, 0.0, 1.0) * _MAX_COORD
    ).astype(np.uint32)

    claves = np.empty(puntos.shape[0], dtype=np.uint64)
    for i, (x, y, z) in enumerate(cuantizadas):
        claves[i] = (
            _expandir_bits_21(int(x))
            | (_expandir_bits_21(int(y)) << np.uint64(1))
            | (_expandir_bits_21(int(z)) << np.uint64(2))
        )
    return claves


def ordenar_por_morton(posiciones: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Retorna (indices_ordenados, claves_ordenadas), con desempate estable."""
    claves = calcular_claves_morton(posiciones)
    indices = np.arange(claves.size, dtype=np.int64)
    orden = np.lexsort((indices, claves))
    return indices[orden], claves[orden]


def calcular_particiones(cantidad: int, procesos: int) -> tuple[np.ndarray, np.ndarray]:
    """Calcula conteos y desplazamientos balanceados, incluso si N < procesos."""
    if cantidad < 0:
        raise ValueError("cantidad no puede ser negativa")
    if procesos < 1:
        raise ValueError("procesos debe ser al menos 1")

    base, resto = divmod(cantidad, procesos)
    conteos = np.full(procesos, base, dtype=np.int64)
    conteos[:resto] += 1
    desplazamientos = np.zeros(procesos, dtype=np.int64)
    if procesos > 1:
        desplazamientos[1:] = np.cumsum(conteos[:-1])
    return conteos, desplazamientos


def particionar_por_morton(
    posiciones: np.ndarray, procesos: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ordena espacialmente y divide el orden Morton en bloques balanceados.

    Retorna indices_globales_ordenados, conteos_por_rank y desplazamientos.
    Cada rank puede obtener su bloque con el slice correspondiente.
    """
    indices, _ = ordenar_por_morton(posiciones)
    conteos, desplazamientos = calcular_particiones(len(indices), procesos)
    return indices, conteos, desplazamientos
