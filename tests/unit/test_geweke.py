import numpy as np
import pytest

from smcpy.utils.geweke import _spec_density, compute_geweke


@pytest.mark.parametrize("window", [0, -1, 50.1])
def test_compute_geweke_bad_window(window):
    with pytest.raises(ValueError):
        compute_geweke(None, window)


def test_compute_geweke(mocker):
    window_pct = 10
    window_step = 5
    n_params = 2
    n_samples = 100

    chain = np.ones((n_params, n_samples)) * 2
    chain[:, : int(n_samples / 2)] += 1
    last_x1 = chain[:, 40 : int(n_samples / 2)]

    spec_mock = mocker.patch(
        "smcpy.utils.geweke._spec_density", return_value=np.ones(n_params) * 50
    )

    expected_burnin = [0, 5, 10, 15, 20, 25, 30, 35, 40]
    expected_z = np.tile(1 / np.sqrt(6), (len(expected_burnin), n_params))

    burnin, z = compute_geweke(chain, window_pct=10, step_pct=5)

    np.testing.assert_array_equal(burnin, expected_burnin)
    np.testing.assert_array_almost_equal(z, expected_z)
    assert len(spec_mock.call_args_list) == (len(z) + 1)
    np.testing.assert_array_equal(spec_mock.call_args_list[-1][0][0], last_x1)


def _ar1_chains(rho, shape, seed=0):
    x = np.random.default_rng(seed).normal(size=shape)
    for i in range(1, shape[1]):
        x[:, i] += rho * x[:, i - 1]
    return x[:, 500:]


@pytest.mark.parametrize("rho", [0, 0.5, 0.9])
def test_spec_density_ar1(rho):
    x = _ar1_chains(rho, (200, 5500))
    # exact value for unit innovations
    np.testing.assert_allclose(_spec_density(x).mean(), 1 / (1 - rho) ** 2, rtol=0.05)


def test_spec_density_constant_chain():
    np.testing.assert_array_equal(_spec_density(np.ones((2, 100))), 0)


@pytest.mark.parametrize("rho", [0, 0.9])
def test_geweke_standard_normal_scores(rho):
    x = _ar1_chains(rho, (500, 5500))
    _, z = compute_geweke(x, step_pct=20)
    np.testing.assert_allclose(z.std(axis=1), 1, atol=0.2)

    # adding a constant to the chain does not change its convergence
    _, z_shifted = compute_geweke(x + 10, step_pct=20)
    np.testing.assert_allclose(z_shifted, z)
