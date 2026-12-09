"""Integrador leapfrog MPI con distribución Morton y árbol esencial.

Ejemplo:
    mpirun -np 4 python -m mpi.simulacion_mpi_esencial --particulas 1000 --pasos 10

El prototipo reconstruye el árbol fuente en rank 0 y distribuye payloads
esenciales distintos por rank. Es correcto como etapa de integración, pero
la construcción centralizada limita la escalabilidad.
"""
import argparse
import time
import numpy as np
from mpi4py import MPI

from base.generador import generar_particulas
from base.integrador import paso_leapfrog
from mpi.distribucion_morton import (
    distribuir_particulas_morton,
    empaquetar_particulas,
    reconstruir_particulas,
)
from mpi.servicio_arbol_esencial import (
    calcular_aceleraciones_mpi_esencial,
    reparticionar_particulas_morton,
)


def simular_mpi_esencial(comm, particulas_raiz=None, pasos=10, dt=0.001, theta=0.5):
    if pasos < 1 or not np.isfinite(dt) or dt <= 0:
        raise ValueError("pasos y dt deben ser positivos")
    if not np.isfinite(theta) or theta < 0:
        raise ValueError("theta debe ser finito y no negativo")

    rank = comm.Get_rank()
    locales, _, _ = distribuir_particulas_morton(comm, particulas_raiz)
    comm.Barrier()
    inicio = MPI.Wtime()

    aceleraciones, _ = calcular_aceleraciones_mpi_esencial(
        comm, locales, theta=theta
    )
    for _ in range(pasos):
        for particula, aceleracion in zip(locales, aceleraciones):
            particula.velocidad += 0.5 * dt * aceleracion
            particula.posicion += dt * particula.velocidad

        # Reasignar propietarios después del drift evita perder partículas
        # que cruzan los límites Morton del paso anterior.
        locales = reparticionar_particulas_morton(comm, locales)
        aceleraciones_nuevas, _ = calcular_aceleraciones_mpi_esencial(
            comm, locales, theta=theta
        )
        for particula, aceleracion in zip(locales, aceleraciones_nuevas):
            particula.velocidad += 0.5 * dt * aceleracion
        aceleraciones = aceleraciones_nuevas

    comm.Barrier()
    tiempo_local = MPI.Wtime() - inicio
    tiempo_total = comm.reduce(tiempo_local, op=MPI.MAX, root=0)
    return locales, tiempo_total


def reunir_particulas_globales(comm, locales, raiz=0):
    datos, ids = empaquetar_particulas(locales)
    bloques = comm.gather((datos, ids), root=raiz)
    if comm.Get_rank() != raiz:
        return None
    datos_globales = [b[0] for b in bloques if len(b[0])]
    ids_globales = [b[1] for b in bloques if len(b[1])]
    if not datos_globales:
        return []
    datos = np.concatenate(datos_globales, axis=0)
    ids = np.concatenate(ids_globales, axis=0)
    orden = np.argsort(ids, kind="stable")
    return reconstruir_particulas(datos[orden], ids[orden])


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    parser = argparse.ArgumentParser()
    parser.add_argument("--particulas", type=int, default=1000)
    parser.add_argument("--pasos", type=int, default=10)
    parser.add_argument("--dt", type=float, default=0.001)
    parser.add_argument("--theta", type=float, default=0.5)
    parser.add_argument("--sin-validacion", action="store_true")
    args = parser.parse_args()
    if args.particulas < 1 or args.pasos < 1 or args.dt <= 0 or args.theta < 0:
        parser.error("Parámetros inválidos")

    iniciales = generar_particulas(args.particulas, semilla=42) if rank == 0 else None
    locales, tiempo = simular_mpi_esencial(
        comm, iniciales, pasos=args.pasos, dt=args.dt, theta=args.theta
    )
    finales = reunir_particulas_globales(comm, locales)
    if rank != 0:
        return

    print("=== MPI MORTON + ARBOL ESENCIAL ===")
    print(f"Partículas: {args.particulas} | procesos: {comm.Get_size()}")
    print(f"Pasos: {args.pasos} | dt: {args.dt} | theta: {args.theta}")
    print(f"Tiempo MPI total: {tiempo:.6f} s")
    if args.sin_validacion:
        print("Validación secuencial omitida")
        return

    referencia = generar_particulas(args.particulas, semilla=42)
    inicio = time.perf_counter()
    for _ in range(args.pasos):
        paso_leapfrog(referencia, args.dt, args.theta)
    tiempo_sec = time.perf_counter() - inicio
    pos_mpi = np.asarray([p.posicion for p in finales])
    vel_mpi = np.asarray([p.velocidad for p in finales])
    pos_ref = np.asarray([p.posicion for p in referencia])
    vel_ref = np.asarray([p.velocidad for p in referencia])
    error_pos = float(np.max(np.abs(pos_mpi - pos_ref)))
    error_vel = float(np.max(np.abs(vel_mpi - vel_ref)))
    print(f"Tiempo secuencial: {tiempo_sec:.6f} s")
    print(f"Error máximo posiciones: {error_pos:.12e}")
    print(f"Error máximo velocidades: {error_vel:.12e}")
    if not (np.allclose(pos_mpi, pos_ref, rtol=1e-9, atol=1e-11)
            and np.allclose(vel_mpi, vel_ref, rtol=1e-9, atol=1e-11)):
        raise AssertionError("La simulación MPI no coincide con la referencia")
    print("VALIDACION DE SIMULACION MPI ESENCIAL SUPERADA")


if __name__ == "__main__":
    main()
