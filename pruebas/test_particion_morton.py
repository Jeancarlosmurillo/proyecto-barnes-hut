import numpy as np
import pytest

from mpi.particion_morton import (
    calcular_claves_morton,
    calcular_particiones,
    ordenar_por_morton,
    particionar_por_morton,
)


def test_claves_morton_tienen_tipo_y_rango_correctos():
    posiciones = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [0.5, 0.5, 0.5],
    ])
    claves = calcular_claves_morton(posiciones)
    assert claves.dtype == np.uint64
    assert claves.shape == (3,)
    assert np.all(claves < np.uint64(1 << 63))


def test_claves_aceptan_eje_de_extension_cero():
    posiciones = np.array([
        [2.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [2.0, 0.5, 1.0],
    ])
    claves = calcular_claves_morton(posiciones)
    assert len(np.unique(claves)) == 3


def test_orden_morton_es_determinista_y_estable():
    posiciones = np.array([
        [0.5, 0.5, 0.5],
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.5],
        [1.0, 1.0, 1.0],
    ])
    indices_a, claves_a = ordenar_por_morton(posiciones)
    indices_b, claves_b = ordenar_por_morton(posiciones)
    assert np.array_equal(indices_a, indices_b)
    assert np.array_equal(claves_a, claves_b)
    assert np.all(claves_a[:-1] <= claves_a[1:])
    # Las posiciones duplicadas conservan el orden original.
    duplicados = np.flatnonzero(
        np.all(posiciones == [0.5, 0.5, 0.5], axis=1)
    )
    assert list(indices_a[np.isin(indices_a, duplicados)]) == list(duplicados)


@pytest.mark.parametrize(
    "cantidad,procesos",
    [(10, 3), (3, 8), (0, 4), (1, 1)],
)
def test_particiones_balanceadas(cantidad, procesos):
    conteos, desplazamientos = calcular_particiones(cantidad, procesos)
    assert int(conteos.sum()) == cantidad
    assert len(conteos) == procesos
    assert len(desplazamientos) == procesos
    assert int(conteos.max(initial=0) - conteos.min(initial=0)) <= 1
    if procesos > 1:
        assert np.array_equal(
            desplazamientos[1:],
            np.cumsum(conteos[:-1]),
        )


def test_particionar_por_morton_cubre_todas_las_particulas():
    posiciones = np.random.default_rng(42).random((17, 3))
    indices, conteos, desplazamientos = particionar_por_morton(
        posiciones, procesos=4
    )
    assert np.array_equal(np.sort(indices), np.arange(17))
    assert int(conteos.sum()) == 17
    assert np.array_equal(desplazamientos, [0, 5, 9, 13])


def test_entrada_invalida_se_rechaza():
    with pytest.raises(ValueError):
        calcular_claves_morton(np.zeros((3, 2)))
    with pytest.raises(ValueError):
        calcular_claves_morton(np.array([[np.nan, 0.0, 0.0]]))
    with pytest.raises(ValueError):
        calcular_particiones(5, 0)
