"""Distribución inicial de partículas por orden espacial Morton con MPI.

Implementa distribución real mediante Scatterv. No implementa todavía el
árbol esencial ni las interacciones gravitacionales entre dominios remotos.
"""
from __future__ import annotations

import numpy as np

from base.particula import Particula
from mpi.particion_morton import particionar_por_morton


def empaquetar_particulas(particulas):
    """Convierte partículas a datos Nx7 e identificadores int64."""
    if particulas is None:
        raise ValueError("El proceso raíz debe proporcionar las partículas.")
    datos = np.empty((len(particulas), 7), dtype=np.float64)
    identificadores = np.empty(len(particulas), dtype=np.int64)
    for i, particula in enumerate(particulas):
        identificadores[i] = int(particula.identificador)
        datos[i, 0:3] = particula.posicion
        datos[i, 3:6] = particula.velocidad
        datos[i, 6] = particula.masa
    if not np.all(np.isfinite(datos)):
        raise ValueError("Los datos de partículas deben ser finitos.")
    if np.any(datos[:, 6] <= 0.0):
        raise ValueError("Todas las masas deben ser positivas.")
    if len(np.unique(identificadores)) != len(identificadores):
        raise ValueError("Los identificadores deben ser únicos.")
    return datos, identificadores


def reconstruir_particulas(datos, identificadores):
    """Reconstruye objetos Particula a partir de buffers recibidos."""
    datos = np.asarray(datos, dtype=np.float64)
    identificadores = np.asarray(identificadores, dtype=np.int64)
    if datos.ndim != 2 or datos.shape[1] != 7:
        raise ValueError("datos debe tener forma (N, 7).")
    if identificadores.shape != (len(datos),):
        raise ValueError("La cantidad de identificadores no coincide.")
    return [
        Particula(int(identificadores[i]), datos[i, 0:3],
                  datos[i, 3:6], datos[i, 6])
        for i in range(len(datos))
    ]


def distribuir_particulas_morton(comm, particulas_raiz=None, raiz=0):
    """Ordena globalmente por Morton y distribuye bloques mediante Scatterv.

    Solo el rank raíz proporciona particulas_raiz. Retorna las partículas
    locales y los conteos/desplazamientos globales.
    """
    from mpi4py import MPI
    rank = comm.Get_rank()
    procesos = comm.Get_size()

    if rank == raiz:
        datos_globales, ids_globales = empaquetar_particulas(particulas_raiz)
        indices, conteos, desplazamientos = particionar_por_morton(
            datos_globales[:, 0:3], procesos
        )
        datos_ordenados = np.ascontiguousarray(datos_globales[indices])
        ids_ordenados = np.ascontiguousarray(ids_globales[indices])
    else:
        datos_ordenados = ids_ordenados = None
        conteos = desplazamientos = None

    metadatos = (conteos, desplazamientos) if rank == raiz else None
    conteos, desplazamientos = comm.bcast(metadatos, root=raiz)
    conteos_datos = (conteos * 7).astype(np.int32)
    desplazamientos_datos = (desplazamientos * 7).astype(np.int32)
    conteos_ids = conteos.astype(np.int32)
    desplazamientos_ids = desplazamientos.astype(np.int32)

    cantidad_local = int(conteos[rank])
    datos_locales = np.empty((cantidad_local, 7), dtype=np.float64)
    ids_locales = np.empty(cantidad_local, dtype=np.int64)

    envio_datos = (datos_ordenados, conteos_datos,
                   desplazamientos_datos, MPI.DOUBLE) if rank == raiz else None
    envio_ids = (ids_ordenados, conteos_ids,
                 desplazamientos_ids, MPI.INT64_T) if rank == raiz else None
    comm.Scatterv(envio_datos, datos_locales, root=raiz)
    comm.Scatterv(envio_ids, ids_locales, root=raiz)

    locales = reconstruir_particulas(datos_locales, ids_locales)
    return locales, conteos, desplazamientos
