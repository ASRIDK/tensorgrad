import numpy as np
import pytest

from tensorgrad import Tensor, nn


def test_leaky_relu_values_and_grad():
    x = Tensor([-2.0, 0.0, 3.0], requires_grad=True)
    y = x.leaky_relu(0.1)
    np.testing.assert_allclose(y.data, [-0.2, 0.0, 3.0])
    y.sum().backward()
    np.testing.assert_allclose(x.grad, [0.1, 0.1, 1.0])


def test_elu_values_and_grad():
    x = Tensor([-1.0, 0.0, 2.0], requires_grad=True)
    y = x.elu(2.0)
    np.testing.assert_allclose(y.data, [2.0 * (np.exp(-1.0) - 1.0), 0.0, 2.0])
    y.sum().backward()
    np.testing.assert_allclose(x.grad, [2.0 * np.exp(-1.0), 2.0, 1.0])


def test_elu_large_negative_is_stable():
    y = Tensor([-1000.0, 1000.0]).elu()
    np.testing.assert_allclose(y.data, [-1.0, 1000.0])


def test_gelu_known_values():
    y = Tensor([0.0, 1.0, -1.0, 10.0]).gelu()
    np.testing.assert_allclose(y.data, [0.0, 0.8411920, -0.1588080, 10.0], atol=1e-5)


def test_silu_values_and_grad():
    x = Tensor([-1.0, 0.0, 2.0], requires_grad=True)
    y = x.silu()
    sig = 1.0 / (1.0 + np.exp(-x.data))
    np.testing.assert_allclose(y.data, x.data * sig)
    y.sum().backward()
    np.testing.assert_allclose(x.grad, sig * (1.0 + x.data * (1.0 - sig)))


def test_silu_large_inputs_are_stable():
    y = Tensor([-1000.0, 1000.0]).silu()
    assert np.all(np.isfinite(y.data))
    np.testing.assert_allclose(y.data, [0.0, 1000.0], atol=1e-12)


def test_mish_values_and_grad():
    x = Tensor([-1.0, 0.0, 2.0], requires_grad=True)
    y = x.mish()
    expected = x.data * np.tanh(np.log1p(np.exp(x.data)))
    np.testing.assert_allclose(y.data, expected)
    y.sum().backward()
    eps = 1e-6
    f = lambda v: v * np.tanh(np.log1p(np.exp(v)))  # noqa: E731
    numeric = (f(x.data + eps) - f(x.data - eps)) / (2 * eps)
    np.testing.assert_allclose(x.grad, numeric, atol=1e-6)


def test_mish_large_inputs_are_stable():
    y = Tensor([-1000.0, 1000.0], requires_grad=True)
    out = y.mish()
    out.sum().backward()
    assert np.all(np.isfinite(out.data)) and np.all(np.isfinite(y.grad))
    np.testing.assert_allclose(out.data, [0.0, 1000.0], atol=1e-9)


def test_selu_values_and_grad():
    alpha, scale = 1.6732632423543772, 1.0507009873554805
    x = Tensor([-1.0, 0.0, 2.0], requires_grad=True)
    y = x.selu()
    np.testing.assert_allclose(y.data, [scale * alpha * (np.exp(-1.0) - 1.0), 0.0, 2.0 * scale])
    y.sum().backward()
    np.testing.assert_allclose(x.grad, [scale * alpha * np.exp(-1.0), scale * alpha, scale])


def test_selu_matches_numerical_gradient():
    from tensorgrad.gradcheck import gradcheck

    x = Tensor([-2.0, -0.3, 0.4, 1.7], requires_grad=True)
    assert gradcheck(lambda t: t.selu().sum(), [x])


def test_selu_large_negative_is_stable():
    alpha, scale = 1.6732632423543772, 1.0507009873554805
    y = Tensor([-1000.0, 1000.0]).selu()
    np.testing.assert_allclose(y.data, [-alpha * scale, 1000.0 * scale])


def test_relu6_values_and_grad():
    x = Tensor([-1.0, 0.0, 2.5, 6.0, 9.0], requires_grad=True)
    y = x.relu6()
    np.testing.assert_allclose(y.data, [0.0, 0.0, 2.5, 6.0, 6.0])
    y.sum().backward()
    np.testing.assert_allclose(x.grad, [0.0, 0.0, 1.0, 0.0, 0.0])


def test_relu6_matches_numerical_gradient():
    from tensorgrad.gradcheck import gradcheck

    x = Tensor([-2.0, 0.4, 3.3, 5.2, 7.5], requires_grad=True)
    assert gradcheck(lambda t: t.relu6().sum(), [x])


def test_hardtanh_values_and_grad():
    x = Tensor([-3.0, -1.0, 0.5, 1.0, 2.0], requires_grad=True)
    y = x.hardtanh()
    np.testing.assert_allclose(y.data, [-1.0, -1.0, 0.5, 1.0, 1.0])
    y.sum().backward()
    np.testing.assert_allclose(x.grad, [0.0, 0.0, 1.0, 0.0, 0.0])


def test_hardtanh_custom_bounds_and_gradcheck():
    from tensorgrad.gradcheck import gradcheck

    x = Tensor([-2.5, -0.3, 0.7, 1.9, 4.0], requires_grad=True)
    np.testing.assert_allclose(x.hardtanh(-0.5, 2.0).data, [-0.5, -0.3, 0.7, 1.9, 2.0])
    assert gradcheck(lambda t: t.hardtanh(-0.5, 2.0).sum(), [x])


def test_hardtanh_rejects_empty_interval():
    import pytest

    with pytest.raises(ValueError):
        Tensor([1.0]).hardtanh(1.0, 1.0)
    with pytest.raises(ValueError):
        nn.Hardtanh(2.0, -2.0)


def test_softsign_values_and_grad():
    x = Tensor([-3.0, 0.0, 1.0], requires_grad=True)
    y = x.softsign()
    np.testing.assert_allclose(y.data, [-0.75, 0.0, 0.5])
    y.sum().backward()
    np.testing.assert_allclose(x.grad, [1 / 16, 1.0, 1 / 4])


def test_softsign_matches_numerical_gradient():
    from tensorgrad.gradcheck import gradcheck

    x = Tensor([-2.0, -0.3, 0.4, 1.7], requires_grad=True)
    assert gradcheck(lambda t: t.softsign().sum(), [x])


def test_softsign_is_bounded_for_huge_inputs():
    y = Tensor([-1e12, 1e12]).softsign()
    np.testing.assert_allclose(y.data, [-1.0, 1.0], atol=1e-9)


def test_tanhshrink_values_and_grad():
    x = Tensor([-2.0, 0.0, 1.5], requires_grad=True)
    y = x.tanhshrink()
    np.testing.assert_allclose(y.data, x.data - np.tanh(x.data))
    y.sum().backward()
    np.testing.assert_allclose(x.grad, np.tanh(x.data) ** 2)


def test_tanhshrink_matches_numerical_gradient():
    from tensorgrad.gradcheck import gradcheck

    x = Tensor([-2.0, -0.3, 0.4, 1.7], requires_grad=True)
    assert gradcheck(lambda t: t.tanhshrink().sum(), [x])


def test_tanhshrink_is_linear_for_large_inputs():
    y = Tensor([-1e3, 1e3]).tanhshrink()
    np.testing.assert_allclose(y.data, [-999.0, 999.0])


def test_softshrink_values_and_grad():
    x = Tensor([-2.0, -0.5, 0.0, 0.3, 1.5], requires_grad=True)
    y = x.softshrink(0.5)
    np.testing.assert_allclose(y.data, [-1.5, 0.0, 0.0, 0.0, 1.0])
    y.sum().backward()
    np.testing.assert_allclose(x.grad, [1.0, 0.0, 0.0, 0.0, 1.0])


def test_softshrink_matches_numerical_gradient():
    from tensorgrad.gradcheck import gradcheck

    x = Tensor([-2.0, -0.8, 0.2, 1.7], requires_grad=True)
    assert gradcheck(lambda t: t.softshrink(0.5).sum(), [x])


def test_softshrink_rejects_negative_lambda():
    with pytest.raises(ValueError):
        Tensor([1.0]).softshrink(-0.1)


def test_hardshrink_values_and_grad():
    x = Tensor([-2.0, -0.5, 0.0, 0.3, 1.5], requires_grad=True)
    y = x.hardshrink(0.5)
    # values on the threshold are zeroed, values beyond it pass through unchanged
    np.testing.assert_allclose(y.data, [-2.0, 0.0, 0.0, 0.0, 1.5])
    y.sum().backward()
    np.testing.assert_allclose(x.grad, [1.0, 0.0, 0.0, 0.0, 1.0])


def test_hardshrink_matches_numerical_gradient():
    from tensorgrad.gradcheck import gradcheck

    x = Tensor([-2.0, -0.8, 0.2, 1.7], requires_grad=True)
    assert gradcheck(lambda t: (t.hardshrink(0.5) ** 2).sum(), [x])


def test_hardshrink_rejects_negative_lambda():
    with pytest.raises(ValueError):
        Tensor([1.0]).hardshrink(-0.1)


def test_hardswish_values_and_grad():
    x = Tensor([-4.0, -3.0, 0.0, 1.5, 3.0, 5.0], requires_grad=True)
    y = x.hardswish()
    np.testing.assert_allclose(y.data, [0.0, 0.0, 0.0, 1.5 * 4.5 / 6, 3.0, 5.0])
    y.sum().backward()
    np.testing.assert_allclose(x.grad, [0.0, 0.0, 0.5, 1.0, 1.0, 1.0])


def test_hardswish_matches_numerical_gradient():
    from tensorgrad.gradcheck import gradcheck

    x = Tensor([-5.0, -2.2, -0.4, 0.7, 2.6, 4.1], requires_grad=True)
    assert gradcheck(lambda t: t.hardswish().sum(), [x])


def test_hardsigmoid_values_and_grad():
    x = Tensor([-4.0, -3.0, 0.0, 1.5, 3.0, 5.0], requires_grad=True)
    y = x.hardsigmoid()
    np.testing.assert_allclose(y.data, [0.0, 0.0, 0.5, 0.75, 1.0, 1.0])
    y.sum().backward()
    np.testing.assert_allclose(x.grad, [0.0, 0.0, 1 / 6, 1 / 6, 0.0, 0.0])


def test_hardsigmoid_matches_numerical_gradient():
    from tensorgrad.gradcheck import gradcheck

    x = Tensor([-5.0, -2.2, -0.4, 0.7, 2.6, 4.1], requires_grad=True)
    assert gradcheck(lambda t: t.hardsigmoid().sum(), [x])


def test_activation_modules():
    x = Tensor([-1.0, 2.0])
    np.testing.assert_allclose(nn.LeakyReLU(0.5)(x).data, [-0.5, 2.0])
    np.testing.assert_allclose(nn.GELU()(x).data, x.gelu().data)
    np.testing.assert_allclose(nn.SiLU()(x).data, x.silu().data)
    np.testing.assert_allclose(nn.Mish()(x).data, x.mish().data)
    np.testing.assert_allclose(nn.SELU()(x).data, x.selu().data)
    np.testing.assert_allclose(nn.ReLU6()(x).data, x.relu6().data)
    np.testing.assert_allclose(nn.Hardtanh(-0.5, 0.5)(x).data, x.hardtanh(-0.5, 0.5).data)
    np.testing.assert_allclose(nn.Softsign()(x).data, x.softsign().data)
    np.testing.assert_allclose(nn.Tanhshrink()(x).data, x.tanhshrink().data)
    np.testing.assert_allclose(nn.Softshrink(0.3)(x).data, x.softshrink(0.3).data)
    np.testing.assert_allclose(nn.Hardshrink(0.3)(x).data, x.hardshrink(0.3).data)
    np.testing.assert_allclose(nn.Hardswish()(x).data, x.hardswish().data)
    np.testing.assert_allclose(nn.Hardsigmoid()(x).data, x.hardsigmoid().data)
    np.testing.assert_allclose(nn.ELU(0.5)(x).data, x.elu(0.5).data)
    with pytest.raises(ValueError):
        nn.ELU(0.0)
    with pytest.raises(ValueError):
        nn.LeakyReLU(-0.1)
