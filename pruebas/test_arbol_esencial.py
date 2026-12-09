import numpy as np
import pytest

from base.generador import generar_particulas
from base.octree import construir_octree
from base.barnes_hut import calcular_aceleracion_barnes_hut
from base.particula import Particula
from mpi.arbol_esencial import (
    construir_arbol_esencial,
    calcular_aceleraciones_esenciales,
)


@pytest.mark.parametrize("theta", [0.0, 0.5, 1.0])
def test_arbol_esencial_reproduce_arbol_global_para_objetivos_locales(theta):
    todas = generar_particulas(80, semilla=2026)
    objetivos = todas[::3]
    arbol_global = construir_octree(todas)
    esencial = construir_arbol_esencial(objetivos, arbol_global, theta)
    resultado = calcular_aceleraciones_esenciales(objetivos, esencial, theta)
    referencia = np.asarray([
        calcular_aceleracion_barnes_hut(p, arbol_global, theta)
        for p in objetivos
    ])
    np.testing.assert_allclose(resultado, referencia, rtol=1e-12, atol=1e-12)
    assert len(esencial["masas"]) <= _contar_nodos(arbol_global)


def _contar_nodos(raiz):
    total = 0
    pendientes = [raiz]
    while pendientes:
        nodo = pendientes.pop()
        total += 1
        pendientes.extend(h for h in nodo.hijos if h is not None)
    return total


def test_arbol_esencial_con_particulas_coincidentes_y_theta_cero():
    todas = [
        Particula(i, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1.0 / 6.0)
        for i in range(5)
    ]
    todas.append(Particula(5, [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1.0 / 6.0))
    objetivos = [todas[0], todas[-1]]
    arbol_global = construir_octree(todas)
    esencial = construir_arbol_esencial(objetivos, arbol_global, theta=0.0)
    resultado = calcular_aceleraciones_esenciales(objetivos, esencial, theta=0.0)
    referencia = np.asarray([
        calcular_aceleracion_barnes_hut(p, arbol_global, theta=0.0)
        for p in objetivos
    ])
    np.testing.assert_allclose(resultado, referencia, rtol=1e-12, atol=1e-12)


def test_arbol_esencial_rechaza_objetivos_vacios_y_theta_invalido():
    particulas = generar_particulas(4)
    arbol = construir_octree(particulas)
    with pytest.raises(ValueError):
        construir_arbol_esencial([], arbol, 0.5)
    with pytest.raises(ValueError):
        construir_arbol_esencial(particulas, arbol, -0.1)
