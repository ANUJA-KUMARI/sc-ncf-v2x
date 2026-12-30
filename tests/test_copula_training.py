
import torch
import pytest

from src.copula.neural import SceneConditionedCopula
from src.copula.training import (
    student_t_copula_nll,
    student_t_quantile_approx
)


def test_student_t_quantile_is_finite():
    u = torch.tensor([0.1, 0.5, 0.9])
    nu = torch.tensor(5.0)

    result = student_t_quantile_approx(u, nu)

    assert torch.isfinite(result).all()


def test_copula_nll_is_finite():
    torch.manual_seed(42)

    model = SceneConditionedCopula()
    u = torch.rand(2, 32, 3) * 0.98 + 0.01

    R, nu = model(torch.randn(2, 3, 3),
                  torch.randn(2, 3, 3, 2))

    loss = student_t_copula_nll(u, R, nu)

    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_gradients_are_finite():
    torch.manual_seed(42)

    model = SceneConditionedCopula()
    u = torch.rand(2, 32, 3) * 0.98 + 0.01

    R, nu = model(torch.randn(2, 3, 3),
                  torch.randn(2, 3, 3, 2))

    loss = student_t_copula_nll(u, R, nu)
    loss.backward()

    gradients = [
        p.grad for p in model.parameters()
        if p.grad is not None
    ]

    assert gradients
    assert all(torch.isfinite(g).all() for g in gradients)


def test_invalid_nu_is_rejected():
    u = torch.rand(2, 32, 3)
    R = torch.eye(3).repeat(2, 1, 1)
    nu = torch.tensor([2.0, 5.0])

    with pytest.raises(ValueError):
        student_t_copula_nll(u, R, nu)
