import numpy as np
import pytest

from tensorgrad import Tensor
from tensorgrad.gradcheck import gradcheck

rng = np.random.default_rng(0)


def param(*shape, positive=False):
    data = rng.standard_normal(shape)
    if positive:
        data = np.abs(data) + 0.5
    return Tensor(data, requires_grad=True)


UNARY_CASES = {
    "exp": (lambda x: x.exp(), False),
    "log": (lambda x: x.log(), True),
    "sqrt": (lambda x: x.sqrt(), True),
    "pow": (lambda x: x**3, False),
    "reciprocal": (lambda x: 1.0 / x, True),
    "tanh": (lambda x: x.tanh(), False),
    "sigmoid": (lambda x: x.sigmoid(), False),
    "softplus": (lambda x: x.softplus(), False),
    "leaky_relu": (lambda x: (x + 0.1).leaky_relu(0.2), False),
    "elu": (lambda x: (x + 0.1).elu(1.5), False),
    "gelu": (lambda x: x.gelu(), False),
    "silu": (lambda x: x.silu(), False),
    "mish": (lambda x: x.mish(), False),
    "relu": (lambda x: (x + 0.1).relu(), False),
    "abs": (lambda x: x.abs(), True),
    "sum_axis0": (lambda x: x.sum(axis=0), False),
    "sum_keepdims": (lambda x: x.sum(axis=1, keepdims=True), False),
    "mean": (lambda x: x.mean(), False),
    "mean_axis": (lambda x: x.mean(axis=1), False),
    "max_axis": (lambda x: x.max(axis=1), False),
    "min_axis": (lambda x: x.min(axis=1), False),
    "logsumexp": (lambda x: x.logsumexp(axis=1), False),
    "reshape": (lambda x: x.reshape(4, 3) * Tensor(np.arange(12.0).reshape(4, 3)), False),
    "transpose": (lambda x: x.T * Tensor(np.arange(12.0).reshape(4, 3)), False),
    "getitem": (lambda x: x[np.array([0, 2, 2]), 1:3], False),
}


@pytest.mark.parametrize("name", UNARY_CASES)
def test_unary_gradients(name):
    fn, positive = UNARY_CASES[name]
    assert gradcheck(fn, [param(3, 4, positive=positive)])


def test_matmul_gradient():
    assert gradcheck(lambda a, b: a @ b, [param(5, 3), param(3, 2)])


def test_batched_matmul_gradient():
    assert gradcheck(lambda a, b: a @ b, [param(2, 5, 3), param(3, 4)])


def test_broadcast_binary_gradient():
    assert gradcheck(lambda a, b: (a - b) * a / (b * b + 1.0), [param(4, 3), param(1, 3)])


def test_logsumexp_is_stable_for_large_inputs():
    x = Tensor(np.array([[1000.0, 1000.0], [-1000.0, -1000.0]]), requires_grad=True)
    out = x.logsumexp(axis=1)
    np.testing.assert_allclose(out.data, [1000.0 + np.log(2), -1000.0 + np.log(2)])
    out.sum().backward()
    np.testing.assert_allclose(x.grad, np.full((2, 2), 0.5))


def test_sigmoid_is_stable_for_large_inputs():
    x = Tensor(np.array([-1000.0, 0.0, 1000.0]))
    np.testing.assert_allclose(x.sigmoid().data, [0.0, 0.5, 1.0])


def test_max_splits_gradient_between_ties():
    x = Tensor(np.array([[1.0, 3.0, 3.0]]), requires_grad=True)
    x.max(axis=1).sum().backward()
    np.testing.assert_allclose(x.grad, [[0.0, 0.5, 0.5]])


def test_min_matches_numpy_and_splits_gradient_between_ties():
    data = np.array([[2.0, 1.0, 1.0], [4.0, 5.0, 6.0]])
    x = Tensor(data, requires_grad=True)
    np.testing.assert_allclose(x.min(axis=1).data, data.min(axis=1))
    np.testing.assert_allclose(x.min(axis=0, keepdims=True).data, data.min(axis=0, keepdims=True))
    assert x.min().item() == 1.0
    x.min(axis=1).sum().backward()
    np.testing.assert_allclose(x.grad, [[0.0, 0.5, 0.5], [1.0, 0.0, 0.0]])


def test_matmul_rejects_vectors():
    with pytest.raises(ValueError):
        Tensor(np.ones(3)) @ Tensor(np.ones(3))


def test_gradcheck_detects_wrong_gradients():
    x = param(3)
    broken = Tensor.__mul__

    def wrong(a):
        out = broken(a, a)
        out._backward = lambda: a._accumulate(out.grad)  # should be 2a
        return out

    with pytest.raises(AssertionError):
        gradcheck(wrong, [x])


def test_clip_values_and_grad():
    x = Tensor([-2.0, -1.0, 0.5, 1.0, 3.0], requires_grad=True)
    y = x.clip(-1.0, 1.0)
    np.testing.assert_allclose(y.data, [-1.0, -1.0, 0.5, 1.0, 1.0])
    y.sum().backward()
    np.testing.assert_allclose(x.grad, [0.0, 1.0, 1.0, 1.0, 0.0])


def test_clip_one_sided_and_gradcheck():
    from tensorgrad.gradcheck import gradcheck

    x = Tensor([-2.5, -0.3, 0.7, 1.9], requires_grad=True)
    np.testing.assert_allclose(x.clip(min=0.0).data, [0.0, 0.0, 0.7, 1.9])
    np.testing.assert_allclose(x.clip(max=0.5).data, [-2.5, -0.3, 0.5, 0.5])
    assert gradcheck(lambda t: t.clip(-1.0, 1.5).sum(), [x])


def test_clip_rejects_bad_bounds():
    import pytest

    with pytest.raises(ValueError):
        Tensor([1.0]).clip()
    with pytest.raises(ValueError):
        Tensor([1.0]).clip(2.0, 1.0)


def test_var_and_std_match_numpy():
    data = rng.standard_normal((3, 4))
    x = Tensor(data)
    np.testing.assert_allclose(x.var().data, data.var())
    np.testing.assert_allclose(x.var(axis=0).data, data.var(axis=0))
    np.testing.assert_allclose(x.var(axis=1, keepdims=True).data, data.var(axis=1, keepdims=True))
    np.testing.assert_allclose(x.var(axis=1, ddof=1).data, data.var(axis=1, ddof=1))
    np.testing.assert_allclose(x.std(axis=(0, 1)).data, data.std())
    np.testing.assert_allclose(x.std(axis=0, ddof=1).data, data.std(axis=0, ddof=1))
    assert x.var(axis=1, keepdims=True).shape == (3, 1)


def test_var_and_std_gradcheck():
    x = param(3, 4)
    assert gradcheck(lambda t: t.var(axis=1).sum(), [x])
    assert gradcheck(lambda t: t.var(ddof=1), [x])
    assert gradcheck(lambda t: t.std(axis=0).sum(), [x])


def test_var_rejects_ddof_without_degrees_of_freedom():
    with pytest.raises(ValueError):
        Tensor([1.0]).var(ddof=1)
    with pytest.raises(ValueError):
        Tensor([[1.0, 2.0]]).var(axis=0, ddof=1)
