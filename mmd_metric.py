import jax.numpy as jnp


def gaussian_mmd_metric(samples, jacobians, ell):
    """Pull back the Gaussian RKHS metric using all ordered sample pairs."""
    n, d = samples.shape
    delta = (samples[:, None, :] - samples[None, :, :]) / ell
    kernel = jnp.exp(-0.5 * jnp.sum(delta**2, axis=-1))
    mixed = (jnp.eye(d, dtype=samples.dtype) - delta[..., :, None] * delta[..., None, :])
    mixed = mixed * (kernel / ell**2)[..., None, None]
    blocks = mixed.transpose(0, 2, 1, 3).reshape(n * d, n * d)
    jac = jacobians.reshape(n * d, -1)
    return (jac.T @ (blocks @ jac)) / n**2
