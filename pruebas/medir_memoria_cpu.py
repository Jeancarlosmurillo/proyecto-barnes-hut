"""Measure Python-traced peak allocations for one CPU force evaluation."""
import argparse
import sys
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from base.barnes_hut import calcular_todas_barnes_hut
from base.generador import generar_particulas
from base.octree import construir_octree


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=int, default=1000)
    args = parser.parse_args()
    tracemalloc.start()
    particulas = generar_particulas(args.particles, semilla=42)
    arbol = construir_octree(particulas)
    aceleraciones = calcular_todas_barnes_hut(particulas, arbol, theta=0.5)
    actual, pico = tracemalloc.get_traced_memory()
    print(f"particles={args.particles}")
    print(f"tree_mass={arbol.masa_total:.12g}")
    print(f"acceleration_array_bytes={aceleraciones.nbytes}")
    print(f"tracemalloc_current_bytes={actual}")
    print(f"tracemalloc_peak_bytes={pico}")
    print("scope=Python-traced allocations; not process RSS or a native heap proof")
    tracemalloc.stop()


if __name__ == "__main__":
    main()
