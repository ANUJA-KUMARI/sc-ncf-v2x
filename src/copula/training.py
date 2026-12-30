
import torch


def student_t_quantile_approx(u, nu, eps=1e-6):
    u = u.clamp(eps, 1.0 - eps)
    z = torch.special.ndtri(u)
    nu = nu.clamp(min=2.1001)

    return (
        z
        + (z**3 + z) / (4 * nu)
        + (5*z**5 + 16*z**3 + 3*z) / (96 * nu**2)
        + (3*z**7 + 19*z**5 + 17*z**3 - 15*z)
          / (384 * nu**3)
    )


def student_t_copula_nll(u, R, nu, eps=1e-6):

    if u.ndim != 3:
        raise ValueError("u must have shape [B, S, N]")

    B, S, N = u.shape

    if R.shape != (B, N, N):
        raise ValueError("R must have shape [B, N, N]")

    if nu.shape != (B,):
        raise ValueError("nu must have shape [B]")

    if not torch.isfinite(u).all() or not torch.isfinite(R).all():
        raise ValueError("Inputs must be finite")

    if not torch.isfinite(nu).all() or torch.any(nu <= 2.1):
        raise ValueError("nu must be greater than 2.1")

    u = u.clamp(eps, 1.0 - eps)

    # Student-t quantile approximation.
    x = student_t_quantile_approx(u, nu[:, None, None])

    sign, logdet = torch.linalg.slogdet(R)

    if torch.any(sign <= 0):
        raise ValueError("R must be positive definite")

    solved = torch.linalg.solve(
        R[:, None, :, :],
        x.unsqueeze(-1)
    ).squeeze(-1)

    quadratic = (x * solved).sum(dim=-1)

    # Explicitly reshape batch-level parameters.
    nu_2d = nu[:, None]
    nu_3d = nu[:, None, None]

    joint = (
        torch.lgamma((nu + N) / 2)[:, None]
        - torch.lgamma(nu / 2)[:, None]
        - 0.5 * (
            N * torch.log(nu_2d * torch.pi)
            + logdet[:, None]
        )
        - ((nu + N) / 2)[:, None]
        * torch.log1p(quadratic / nu_2d)
    )

    marginal = (
        torch.lgamma((nu + 1) / 2)[:, None, None]
        - torch.lgamma(nu / 2)[:, None, None]
        - 0.5 * torch.log(nu_3d * torch.pi)
        - ((nu + 1) / 2)[:, None, None]
        * torch.log1p(x.square() / nu_3d)
    ).sum(dim=-1)

    return -(joint - marginal).mean()
