"""Benchmark CPU reproducible de fuerza directa y Barnes-Hut."""
import argparse
import csv
import platform
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

# Permite ejecutar el script tanto como archivo como desde otro directorio.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from base.barnes_hut import calcular_todas_barnes_hut
from base.generador import generar_particulas
from base.gravedad import calcular_todas_aceleraciones
from base.octree import construir_octree


def medir_barnes_hut(particulas, theta, warmups, repeticiones):
    for _ in range(warmups):
        arbol = construir_octree(particulas)
        calcular_todas_barnes_hut(particulas, arbol, theta)

    tiempos_arbol = []
    tiempos_fuerza = []
    aceleraciones = None
    for _ in range(repeticiones):
        inicio = time.perf_counter()
        arbol = construir_octree(particulas)
        tiempos_arbol.append(time.perf_counter() - inicio)

        inicio = time.perf_counter()
        aceleraciones = calcular_todas_barnes_hut(particulas, arbol, theta)
        tiempos_fuerza.append(time.perf_counter() - inicio)

    return tiempos_arbol, tiempos_fuerza, aceleraciones


def _estadisticas(valores, prefijo):
    return {
        f"{prefijo}_media_s": statistics.mean(valores),
        f"{prefijo}_mediana_s": statistics.median(valores),
        f"{prefijo}_desviacion_s": statistics.stdev(valores) if len(valores) > 1 else 0.0,
    }


def ejecutar(cantidades, theta=0.5, warmups=2, repeticiones=10,
             max_directas=2000, salida=None):
    cantidades = list(cantidades)
    if not cantidades:
        raise ValueError("Se requiere al menos un tamaño de partículas.")
    if salida is None:
        marca_tiempo = datetime.now().strftime("%Y%m%d_%H%M%S")
        salida = Path("resultados") / f"benchmark_cpu_{marca_tiempo}.csv"
    else:
        salida = Path(salida)
    salida.parent.mkdir(parents=True, exist_ok=True)

    filas = []
    with salida.open("x", newline="", encoding="utf-8") as archivo:
        escritor = None
        for cantidad in cantidades:
            particulas = generar_particulas(cantidad, semilla=42)
            t_arbol, t_fuerza, aceleraciones = medir_barnes_hut(
                particulas, theta, warmups, repeticiones
            )
            totales = [a + b for a, b in zip(t_arbol, t_fuerza)]
            fila = {
                "particulas": cantidad,
                "theta": theta,
                "repeticiones": repeticiones,
                "warmups": warmups,
                "python": platform.python_version(),
                "numpy": np.__version__,
                "plataforma": platform.platform(),
                **_estadisticas(t_arbol, "arbol"),
                **_estadisticas(t_fuerza, "barnes_hut"),
                **_estadisticas(totales, "total_barnes_hut"),
                "directa_s": "",
                "speedup_directa_vs_bh": "",
                "error_max_abs": "",
                "error_rel_l2": "",
            }

            # La referencia O(N^2) se limita explícitamente para no hacer
            # impracticables las mediciones grandes.
            if cantidad <= max_directas:
                inicio = time.perf_counter()
                directa = calcular_todas_aceleraciones(particulas)
                fila["directa_s"] = time.perf_counter() - inicio
                diferencia = aceleraciones - directa
                fila["speedup_directa_vs_bh"] = (
                    fila["directa_s"] / statistics.median(totales)
                )
                fila["error_max_abs"] = float(np.max(np.abs(diferencia)))
                norma = np.linalg.norm(directa)
                fila["error_rel_l2"] = float(
                    np.linalg.norm(diferencia) / max(norma, np.finfo(float).tiny)
                )
            if escritor is None:
                escritor = csv.DictWriter(archivo, fieldnames=fila.keys())
                escritor.writeheader()
            escritor.writerow(fila)
            archivo.flush()
            filas.append(fila)
            print(f"N={cantidad}: Barnes-Hut mediana "
                  f"{statistics.median(totales):.6f} s; "
                  f"speedup={fila['speedup_directa_vs_bh'] or 'n/a'}",
                  flush=True)
    print(f"CSV guardado en {salida}")
    return filas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int,
                        default=[2000, 5000, 10000, 20000])
    parser.add_argument("--theta", type=float, default=0.5)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repetitions", type=int, default=10)
    parser.add_argument("--direct-max", type=int, default=2000,
                        help="N máximo para medir referencia exacta O(N²)")
    parser.add_argument("--output", help="CSV nuevo; falla si ya existe")
    args = parser.parse_args()
    if not args.sizes or min(args.sizes) <= 0:
        parser.error("todos los tamaños deben ser positivos")
    if args.warmups < 0 or args.repetitions < 1 or args.direct_max < 0:
        parser.error("warmups/direct-max deben ser >=0 y repetitions >=1")
    ejecutar(args.sizes, args.theta, args.warmups, args.repetitions,
             args.direct_max, args.output)


if __name__ == "__main__":
    main()
