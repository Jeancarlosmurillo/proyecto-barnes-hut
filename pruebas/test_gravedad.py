import numpy as np
import pytest

from base.barnes_hut import calcular_todas_barnes_hut
from base.gravedad import calcular_aceleracion, calcular_todas_aceleraciones
from base.octree import construir_octree
from base.particula import Particula


def test_dos_particulas_tienen_aceleraciones_masa_ponderadas():
    a = Particula(0, [0, 0, 0], [0, 0, 0], 2.0)
    b = Particula(1, [1, 0, 0], [0, 0, 0], 3.0)

    aa = calcular_aceleracion(a, [a, b])
    ab = calcular_aceleracion(b, [a, b])

    assert np.allclose(2.0 * aa + 3.0 * ab, 0.0, atol=1e-12)
    assert aa[0] > 0 and ab[0] < 0


def test_una_particula_no_se_acelera_a_si_misma():
    p = Particula(0, [0, 0, 0], [0, 0, 0], 1.0)
    assert np.array_equal(calcular_aceleracion(p, [p]), np.zeros(3))


def test_barnes_hut_theta_cero_coincide_con_referencia_con_masas_distintas():
    particulas = [
        Particula(i, pos, [0, 0, 0], masa)
        for i, (pos, masa) in enumerate([
            ([0.1, 0.2, 0.3], 0.5),
            ([0.8, 0.4, 0.2], 2.0),
            ([0.3, 0.9, 0.7], 4.0),
        ])
    ]
    arbol = construir_octree(particulas)

    assert np.allclose(
        calcular_todas_barnes_hut(particulas, arbol, theta=0),
        calcular_todas_aceleraciones(particulas),
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("kwargs", [
    {"posicion": [np.nan, 0, 0]},
    {"velocidad": [0, np.inf, 0]},
    {"masa": np.nan},
    {"masa": np.inf},
])
def test_particula_rechaza_valores_no_finitos(kwargs):
    params = {"posicion": [0, 0, 0], "velocidad": [0, 0, 0], "masa": 1.0}
    params.update(kwargs)
    with pytest.raises(ValueError):
        Particula(0, params["posicion"], params["velocidad"], params["masa"])


@pytest.mark.parametrize("cantidad", [0, -1])
def test_generador_rechaza_cantidad_no_positiva(cantidad):
    from base.generador import generar_particulas

    with pytest.raises(ValueError):
        generar_particulas(cantidad)
