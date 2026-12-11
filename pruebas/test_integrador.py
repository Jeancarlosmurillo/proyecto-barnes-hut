import numpy as np
import pytest

from base.generador import generar_particulas
from base.integrador import paso_leapfrog
from base.particula import Particula


def test_leapfrog_deriva_particula_aislada_con_velocidad_constante():
    p = Particula(0, [1, 2, 3], [0.5, -1, 2], 1.0)
    paso_leapfrog([p], dt=0.2, theta=0.5)
    assert np.allclose(p.posicion, [1.1, 1.8, 3.4])
    assert np.allclose(p.velocidad, [0.5, -1, 2])


@pytest.mark.parametrize("dt", [0, -0.1, np.nan, np.inf])
def test_leapfrog_rechaza_paso_temporal_invalido(dt):
    particulas = generar_particulas(2)
    with pytest.raises(ValueError):
        paso_leapfrog(particulas, dt=dt)


def test_leapfrog_rechaza_lista_vacia():
    with pytest.raises(ValueError):
        paso_leapfrog([])


@pytest.mark.parametrize("theta", [np.nan, np.inf])
def test_leapfrog_rechaza_theta_no_finito(theta):
    particulas = generar_particulas(2)
    with pytest.raises(ValueError):
        paso_leapfrog(particulas, theta=theta)
