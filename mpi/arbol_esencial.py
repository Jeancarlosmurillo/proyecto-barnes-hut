"""Construcción de un árbol esencial compacto para un conjunto de objetivos.

El árbol fuente se construye con todas las partículas. Para el conjunto de
partículas objetivo se conserva la unión de los nodos que alguno de esos
objetivos necesita visitar según el criterio Barnes-Hut. Los nodos agregados
se conservan como resúmenes; las hojas conservan solo sus partículas.

Este módulo prepara el payload compacto. La construcción fuente aún puede
ser centralizada; el transporte MPI y el árbol espacial distribuido por
propietario se integran en una etapa posterior.
"""
from __future__ import annotations

import numpy as np


def construir_arbol_esencial(particulas, raiz, theta=0.5):
    """Devuelve una representación plana compacta útil para ``particulas``.

    ``particulas`` son los objetivos locales del rank; ``raiz`` contiene el
    árbol fuente global. El resultado conserva la estructura de hijos solo
    cuando algún objetivo necesita descender por ella.
    """
    if not np.isfinite(theta) or theta < 0.0:
        raise ValueError("theta debe ser finito y no negativo")
    if raiz is None or raiz.masa_total <= 0.0:
        raise ValueError("El árbol fuente no puede estar vacío")
    if not particulas:
        raise ValueError("Se requiere al menos una partícula objetivo")

    seleccionados = set()
    terminales_agregados = set()
    hojas_necesarias = set()

    for objetivo in particulas:
        px, py, pz = objetivo.posicion
        pendientes = [raiz]
        while pendientes:
            nodo = pendientes.pop()
            if nodo.masa_total <= 0.0:
                continue
            seleccionados.add(id(nodo))
            if nodo.es_hoja():
                hojas_necesarias.add(id(nodo))
                continue
            dx = nodo.centro_masa[0] - px
            dy = nodo.centro_masa[1] - py
            dz = nodo.centro_masa[2] - pz
            distancia2 = dx * dx + dy * dy + dz * dz
            distancia = float(np.sqrt(distancia2))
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
                terminales_agregados.add(id(nodo))
            else:
                for hijo in nodo.hijos:
                    if hijo is not None:
                        pendientes.append(hijo)

    # Construir un arreglo compacto en recorrido por niveles. Los hijos que
    # no pertenecen a la unión necesaria quedan marcados como inexistentes.
    nodos = [raiz]
    indices = {id(raiz): 0}
    centros, mitades, masas, centros_masa = [], [], [], []
    hijos, hojas, indices_hojas, offsets_hojas = [], [], [], [0]
    posiciones_hoja, masas_hoja, ids_hoja = [], [], []

    # Los identificadores permiten excluir la interacción consigo misma,
    # incluso cuando el objetivo local es una copia reconstruida del objeto.
    mapa_ids = {}
    for p in particulas:
        mapa_ids[int(p.identificador)] = p

    # Recoger referencias de partículas de todas las hojas fuente necesarias.
    particulas_hoja = {}
    for nodo in _recorrer_nodos(raiz):
        if id(nodo) in hojas_necesarias:
            for p in nodo.particulas:
                particulas_hoja[int(p.identificador)] = p

    actual = 0
    while actual < len(nodos):
        nodo = nodos[actual]
        centros.append(nodo.centro.copy())
        mitades.append(nodo.mitad)
        masas.append(nodo.masa_total)
        centros_masa.append(nodo.centro_masa.copy())
        es_hoja = nodo.es_hoja()
        hojas.append(es_hoja)
        fila_hijos = [-1] * 8

        if es_hoja:
            if id(nodo) in hojas_necesarias:
                for p in nodo.particulas:
                    posiciones_hoja.append(p.posicion.copy())
                    masas_hoja.append(p.masa)
                    ids_hoja.append(int(p.identificador))
                    indices_hojas.append(len(posiciones_hoja) - 1)
        elif id(nodo) not in terminales_agregados:
            for j, hijo in enumerate(nodo.hijos):
                if hijo is not None and id(hijo) in seleccionados:
                    if id(hijo) not in indices:
                        indices[id(hijo)] = len(nodos)
                        nodos.append(hijo)
                    fila_hijos[j] = indices[id(hijo)]
        hijos.append(fila_hijos)
        offsets_hojas.append(len(indices_hojas))
        actual += 1

    return {
        "centros": np.asarray(centros, dtype=np.float64),
        "mitades": np.asarray(mitades, dtype=np.float64),
        "masas": np.asarray(masas, dtype=np.float64),
        "centros_masa": np.asarray(centros_masa, dtype=np.float64),
        "hijos": np.asarray(hijos, dtype=np.int64),
        "es_hoja": np.asarray(hojas, dtype=np.bool_),
        "indices_hojas": np.asarray(indices_hojas, dtype=np.int64),
        "offsets_hojas": np.asarray(offsets_hojas, dtype=np.int64),
        "posiciones": np.asarray(posiciones_hoja, dtype=np.float64).reshape(-1, 3),
        "masas_particulas": np.asarray(masas_hoja, dtype=np.float64),
        "ids_particulas": np.asarray(ids_hoja, dtype=np.int64),
    }


def _recorrer_nodos(raiz):
    pendientes = [raiz]
    while pendientes:
        nodo = pendientes.pop()
        yield nodo
        for hijo in nodo.hijos:
            if hijo is not None:
                pendientes.append(hijo)



def calcular_aceleraciones_esenciales(objetivos, datos, theta=0.5):
    """Calcula fuerzas locales recorriendo el árbol esencial compacto."""
    import math
    from base.gravedad import G, EPSILON

    if not np.isfinite(theta) or theta < 0.0:
        raise ValueError("theta debe ser finito y no negativo")
    cantidad = len(objetivos)
    aceleraciones = np.zeros((cantidad, 3), dtype=np.float64)
    epsilon2 = EPSILON ** 2

    for i, objetivo in enumerate(objetivos):
        px, py, pz = objetivo.posicion
        identificador = int(objetivo.identificador)
        ax = ay = az = 0.0
        pendientes = [0]

        while pendientes:
            actual = pendientes.pop()
            if datos["masas"][actual] <= 0.0:
                continue

            if datos["es_hoja"][actual]:
                inicio = int(datos["offsets_hojas"][actual])
                fin = int(datos["offsets_hojas"][actual + 1])
                for k in range(inicio, fin):
                    j = int(datos["indices_hojas"][k])
                    if int(datos["ids_particulas"][j]) == identificador:
                        continue
                    dx = datos["posiciones"][j, 0] - px
                    dy = datos["posiciones"][j, 1] - py
                    dz = datos["posiciones"][j, 2] - pz
                    distancia2 = dx * dx + dy * dy + dz * dz + epsilon2
                    factor = G * datos["masas_particulas"][j] / (
                        distancia2 * math.sqrt(distancia2)
                    )
                    ax += factor * dx
                    ay += factor * dy
                    az += factor * dz
                continue

            dx = datos["centros_masa"][actual, 0] - px
            dy = datos["centros_masa"][actual, 1] - py
            dz = datos["centros_masa"][actual, 2] - pz
            distancia2 = dx * dx + dy * dy + dz * dz
            distancia = math.sqrt(distancia2)
            centro = datos["centros"][actual]
            mitad = datos["mitades"][actual]
            contiene = (
                abs(px - centro[0]) <= mitad
                and abs(py - centro[1]) <= mitad
                and abs(pz - centro[2]) <= mitad
            )

            if (
                theta > 0.0
                and distancia > 0.0
                and (2.0 * mitad) / distancia < theta
                and not contiene
            ):
                distancia_suavizada2 = distancia2 + epsilon2
                factor = datos["masas"][actual] / (
                    distancia_suavizada2 * math.sqrt(distancia_suavizada2)
                )
                factor *= G
                ax += factor * dx
                ay += factor * dy
                az += factor * dz
            else:
                for hijo in datos["hijos"][actual]:
                    if hijo >= 0:
                        pendientes.append(int(hijo))

        aceleraciones[i] = (ax, ay, az)

    return aceleraciones
