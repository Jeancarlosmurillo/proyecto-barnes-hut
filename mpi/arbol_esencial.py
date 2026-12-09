"""Construcción de listas de interacción esenciales para objetivos MPI.

Cada objetivo conserva su propio recorrido Barnes-Hut. Esto evita que la unión
de recorridos de varios objetivos altere las decisiones de apertura de otros.
El rank raíz puede construir estas listas desde el octree global y enviar a
cada rank únicamente las interacciones de sus objetivos locales.
"""
from __future__ import annotations

import math
import numpy as np

from base.gravedad import G, EPSILON


def construir_arbol_esencial(particulas, raiz, theta=0.5):
    """Construye listas compactas de fuentes para cada objetivo local.

    Cada fuente es una partícula de una hoja (interacción directa) o el centro
    de masa de un nodo aceptado por el criterio Barnes-Hut de ese objetivo.
    """
    if not np.isfinite(theta) or theta < 0.0:
        raise ValueError("theta debe ser finito y no negativo")
    if raiz is None or raiz.masa_total <= 0.0:
        raise ValueError("El árbol fuente no puede estar vacío")
    if not particulas:
        raise ValueError("Se requiere al menos una partícula objetivo")

    offsets = [0]
    posiciones = []
    masas = []
    ids = []

    for objetivo in particulas:
        px, py, pz = objetivo.posicion
        pendientes = [raiz]

        while pendientes:
            nodo = pendientes.pop()
            if nodo.masa_total <= 0.0:
                continue

            if nodo.es_hoja():
                for fuente in nodo.particulas:
                    if int(fuente.identificador) == int(objetivo.identificador):
                        continue
                    posiciones.append(fuente.posicion.copy())
                    masas.append(float(fuente.masa))
                    ids.append(int(fuente.identificador))
                continue

            dx = nodo.centro_masa[0] - px
            dy = nodo.centro_masa[1] - py
            dz = nodo.centro_masa[2] - pz
            distancia = math.sqrt(dx * dx + dy * dy + dz * dz)
            contiene = (
                abs(px - nodo.centro[0]) <= nodo.mitad
                and abs(py - nodo.centro[1]) <= nodo.mitad
                and abs(pz - nodo.centro[2]) <= nodo.mitad
            )
            acepta = (
                theta > 0.0
                and distancia > 0.0
                and (2.0 * nodo.mitad) / distancia < theta
                and not contiene
            )

            if acepta:
                posiciones.append(nodo.centro_masa.copy())
                masas.append(float(nodo.masa_total))
                ids.append(-1)  # Fuente agregada: no corresponde a una partícula.
            else:
                for hijo in reversed(nodo.hijos):
                    if hijo is not None:
                        pendientes.append(hijo)

        offsets.append(len(masas))

    return {
        "offsets": np.asarray(offsets, dtype=np.int64),
        "posiciones": np.asarray(posiciones, dtype=np.float64).reshape(-1, 3),
        "masas": np.asarray(masas, dtype=np.float64),
        "ids": np.asarray(ids, dtype=np.int64),
    }


def calcular_aceleraciones_esenciales(objetivos, datos, theta=0.5):
    """Evalúa las interacciones precomputadas para cada objetivo."""
    if not np.isfinite(theta) or theta < 0.0:
        raise ValueError("theta debe ser finito y no negativo")

    cantidad = len(objetivos)
    if len(datos["offsets"]) != cantidad + 1:
        raise ValueError("El payload no corresponde al número de objetivos")

    aceleraciones = np.zeros((cantidad, 3), dtype=np.float64)
    epsilon2 = EPSILON ** 2

    for i, objetivo in enumerate(objetivos):
        inicio = int(datos["offsets"][i])
        fin = int(datos["offsets"][i + 1])
        diferencia = datos["posiciones"][inicio:fin] - objetivo.posicion
        distancia2 = np.einsum("ij,ij->i", diferencia, diferencia) + epsilon2
        factores = G * datos["masas"][inicio:fin] / (distancia2 ** 1.5)
        aceleraciones[i] = np.sum(diferencia * factores[:, None], axis=0)

    return aceleraciones
