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


@pytest.mark.parametrize("theta", [0.0, 0.5, 1.0, 2.0])
def test_arbol_esencial_reproduce_recorrido_individual_barnes_hut(theta):
    todas = generar_particulas(120, semilla=2026)
    objetivos = todas[::3]
    arbol_global = construir_octree(todas)
    esencial = construir_arbol_esencial(objetivos, arbol_global, theta)
    resultado = calcular_aceleraciones_esenciales(objetivos, esencial, theta)
    referencia = np.asarray([
        calcular_aceleracion_barnes_hut(p, arbol_global, theta)
        for p in objetivos
    ])
    np.testing.assert_allclose(resultado, referencia, rtol=1e-12, atol=1e-12)
    assert len(esencial["offsets"]) == len(objetivos) + 1
    assert esencial["offsets"][0] == 0
    assert esencial["offsets"][-1] == len(esencial["masas"])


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


def test_payload_esencial_rechaza_cantidad_de_objetivos_incorrecta():
    particulas = generar_particulas(8, semilla=12)
    arbol = construir_octree(particulas)
    payload = construir_arbol_esencial(particulas[:2], arbol, 0.5)
    with pytest.raises(ValueError):
        calcular_aceleraciones_esenciales(particulas[:1], payload, 0.5)
