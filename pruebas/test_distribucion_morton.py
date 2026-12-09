import numpy as np
import pytest

from base.generador import generar_particulas
from mpi.distribucion_morton import empaquetar_particulas, reconstruir_particulas


def test_empaquetar_y_reconstruir_conserva_estado_e_identificadores():
    originales = generar_particulas(9, semilla=17)
    datos, ids = empaquetar_particulas(originales)
    reconstruidas = reconstruir_particulas(datos, ids)
    assert datos.shape == (9, 7)
    assert ids.dtype == np.int64
    assert [p.identificador for p in reconstruidas] == [
        p.identificador for p in originales
    ]
    for esperado, obtenido in zip(originales, reconstruidas):
        np.testing.assert_array_equal(obtenido.posicion, esperado.posicion)
        np.testing.assert_array_equal(obtenido.velocidad, esperado.velocidad)
        assert obtenido.masa == esperado.masa


def test_empaquetado_rechaza_identificadores_duplicados():
    particulas = generar_particulas(2, semilla=1)
    particulas[1].identificador = particulas[0].identificador
    with pytest.raises(ValueError, match="únicos"):
        empaquetar_particulas(particulas)


def test_reconstruccion_rechaza_formas_incorrectas():
    with pytest.raises(ValueError, match="forma"):
        reconstruir_particulas(np.zeros((2, 6)), np.array([0, 1]))
    with pytest.raises(ValueError, match="no coincide"):
        reconstruir_particulas(np.zeros((2, 7)), np.array([0]))
