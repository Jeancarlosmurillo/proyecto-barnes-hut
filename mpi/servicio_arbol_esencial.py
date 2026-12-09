"""Coordinación MPI del árbol esencial compacto.

Prototipo de integración: cada rank conserva partículas objetivo locales y
recibe únicamente el payload esencial que necesita. El rank raíz reúne
temporalmente el estado global, construye el octree fuente y genera un
payload diferente por rank. No se transmite el octree completo a los demás
ranks, aunque la construcción centralizada sigue siendo un cuello de botella.
"""
import numpy as np

from base.octree import construir_octree
from mpi.arbol_esencial import (
    construir_arbol_esencial,
    calcular_aceleraciones_esenciales,
)
from mpi.distribucion_morton import (
    empaquetar_particulas,
    reconstruir_particulas,
    distribuir_particulas_morton,
)


def _combinar_bloques(bloques):
    datos = [bloque[0] for bloque in bloques if len(bloque[0])]
    ids = [bloque[1] for bloque in bloques if len(bloque[1])]
    if not datos:
        return np.empty((0, 7), dtype=np.float64), np.empty(0, dtype=np.int64)
    return np.concatenate(datos, axis=0), np.concatenate(ids, axis=0)


def calcular_aceleraciones_mpi_esencial(comm, particulas_locales, theta=0.5):
    """Calcula aceleraciones locales mediante un payload esencial por rank."""
    rank = comm.Get_rank()
    datos_locales, ids_locales = empaquetar_particulas(particulas_locales)
    bloques = comm.gather((datos_locales, ids_locales), root=0)

    payloads = None
    if rank == 0:
        datos_globales, ids_globales = _combinar_bloques(bloques)
        if len(datos_globales) == 0:
            raise ValueError("No hay partículas globales para calcular fuerzas")
        globales = reconstruir_particulas(datos_globales, ids_globales)
        arbol_global = construir_octree(globales)
        payloads = []
        for datos_rank, ids_rank in bloques:
            objetivos = reconstruir_particulas(datos_rank, ids_rank)
            if objetivos:
                payload = construir_arbol_esencial(
                    objetivos, arbol_global, theta=theta
                )
            else:
                payload = {
                    "centros": np.empty((0, 3), dtype=np.float64),
                    "mitades": np.empty(0, dtype=np.float64),
                    "masas": np.empty(0, dtype=np.float64),
                    "centros_masa": np.empty((0, 3), dtype=np.float64),
                    "hijos": np.empty((0, 8), dtype=np.int64),
                    "es_hoja": np.empty(0, dtype=np.bool_),
                    "indices_hojas": np.empty(0, dtype=np.int64),
                    "offsets_hojas": np.array([0], dtype=np.int64),
                    "posiciones": np.empty((0, 3), dtype=np.float64),
                    "masas_particulas": np.empty(0, dtype=np.float64),
                    "ids_particulas": np.empty(0, dtype=np.int64),
                }
            payloads.append(payload)

    payload_local = comm.scatter(payloads, root=0)
    if not particulas_locales:
        return np.empty((0, 3), dtype=np.float64), payload_local
    aceleraciones = calcular_aceleraciones_esenciales(
        particulas_locales, payload_local, theta=theta
    )
    return aceleraciones, payload_local


def reparticionar_particulas_morton(comm, particulas_locales, raiz=0):
    """Migra partículas tras el drift y vuelve a balancear por Morton."""
    rank = comm.Get_rank()
    datos_locales, ids_locales = empaquetar_particulas(particulas_locales)
    bloques = comm.gather((datos_locales, ids_locales), root=raiz)
    globales = None
    if rank == raiz:
        datos_globales, ids_globales = _combinar_bloques(bloques)
        globales = reconstruir_particulas(datos_globales, ids_globales)
    return distribuir_particulas_morton(comm, globales, raiz=raiz)[0]
