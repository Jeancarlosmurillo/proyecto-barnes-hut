"""Valida la distribución Morton de partículas entre procesos MPI.

Ejemplo:
    mpirun -np 4 python -m mpi.validar_distribucion_morton --particulas 1000
"""
import argparse
import numpy as np
from mpi4py import MPI

from base.generador import generar_particulas
from mpi.distribucion_morton import (\n    distribuir_particulas_morton,\n    empaquetar_particulas,\n)
from mpi.particion_morton import particionar_por_morton


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    procesos = comm.Get_size()
    parser = argparse.ArgumentParser()
    parser.add_argument("--particulas", type=int, default=1000)
    args = parser.parse_args()
    if args.particulas < 1:
        parser.error("--particulas debe ser mayor que cero")

    originales = (
        generar_particulas(args.particulas, semilla=42)
        if rank == 0 else None
    )
    locales, conteos, desplazamientos = distribuir_particulas_morton(
        comm, originales
    )
    ids_locales = [p.identificador for p in locales]
    ids_por_rank = comm.gather(ids_locales, root=0)
    masas_locales = sum(p.masa for p in locales)
    masa_total = comm.reduce(masas_locales, op=MPI.SUM, root=0)

    if rank == 0:
        ids_recibidos = [ident for bloque in ids_por_rank for ident in bloque]
        datos, ids = __import__(
            "mpi.distribucion_morton", fromlist=["empaquetar_particulas"]
        ).empaquetar_particulas(originales)
        indices, conteos_ref, offsets_ref = particionar_por_morton(
            datos[:, :3], procesos
        )
        ids_esperados = ids[indices].tolist()
        assert ids_recibidos == ids_esperados, (
            "Los identificadores no conservan el orden Morton global"
        )
        assert len(ids_recibidos) == args.particulas
        assert len(set(ids_recibidos)) == args.particulas
        assert np.array_equal(conteos, conteos_ref)
        assert np.array_equal(desplazamientos, offsets_ref)
        assert np.isclose(masa_total, 1.0, rtol=1e-12, atol=1e-12)
        print("VALIDACION DE DISTRIBUCION MORTON SUPERADA")
        print(f"Partículas: {args.particulas}")
        print(f"Procesos: {procesos}")
        print(f"Conteos por rank: {conteos.tolist()}")
        print(f"Masa global: {masa_total:.16f}")


if __name__ == "__main__":
    main()
