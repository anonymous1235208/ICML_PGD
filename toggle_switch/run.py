"""Replay the matched GD and normalized-Jacobian PGD toggle-switch experiment."""
import argparse
from functools import partial
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from jax.random import fold_in, split

import ts  # Also sets up the compatibility imports for composite_tests.
from .report import B, HORIZONS, METHODS, N_SEEDS, pvalues

N = 300
T = 15
STEPS = 1000
BLOCK = 10
MASTER_SEED = 1628041391
NULL = ts.small_toggle_switch(T)
FAMILIES = {T: NULL, 50: ts.small_toggle_switch(50)}
STAT = ts.MMDStatistic(ts.GaussianKernel(120.0), NULL)


@jax.jit
def pgd_step(key, theta, y, step):
    """Differentiate each scalar path separately, as in the GPU runs."""
    ell = ts.adaptive_lengthscale(step, 2000.0, 120.0, 0.96)

    def path(th, rng):
        return ts._small_model(rng, ts.free_vector_to_params(th), T)

    x, jac = jax.vmap(jax.value_and_grad(path), in_axes=(None, 0))(theta, split(key, N))
    jac = jac[:, None, :]
    jac = jac / (jnp.linalg.norm(jac, axis=(1, 2), keepdims=True) + 1e-8)
    grad_x = jax.grad(ts.mmd_v_stat_gaussian)(x[:, None], y, ell)
    grad = jnp.einsum("ndp,nd->p", jac, grad_x)
    gram = jnp.einsum("ndp,ndq->pq", jac, jac) / N
    theta = theta - 0.8 * jnp.linalg.solve(gram + 1e-3 * jnp.eye(theta.size), grad)
    x_next = ts.simulate_toggle_from_theta_fast(key, theta, T=T, n=N)
    return theta, ts.mmd_v_stat_gaussian(x_next, y, ell)


@partial(jax.jit, static_argnames=("steps",))
def fit_pgd(key, theta, y, steps):
    def update(state, step):
        th, rng = state
        rng, objective = split(rng)
        th, loss = pgd_step(objective, th, y, step)
        return (th, rng), loss

    (theta, _), losses = jax.lax.scan(update, (theta, split(key)[1]), jnp.arange(steps))
    return theta, losses[-1]


def fit(key, theta, y, pgd, steps):
    if pgd:
        return fit_pgd(key, theta, y, steps)
    return ts.fit_one_initialization_sgd(
        key, theta, y, T=T, n_sim=N, iterations=steps, learning_rate=0.2, ell_final=120.0
    )


def statistic(key, theta, y):
    return STAT(key, ts.free_vector_to_params(theta), y)


score_many = jax.vmap(statistic)


@jax.jit
@jax.vmap
def starts(key, y):
    key, init = split(key)
    theta = ts.initial_theta_batch_fast(init, n_initial_locations=BLOCK)

    def screen(k, th):
        x = ts.simulate_toggle_from_theta_fast(k, th, T=T, n=N)
        return ts.mmd_v_stat_gaussian(x, y, 120.0)

    losses = jax.vmap(screen)(split(split(key)[1], BLOCK), theta)
    return theta[jnp.argsort(losses)]  # All ten are optimized, in screen order.


def optimize_block(key, y, initial, pgd, steps):
    for _ in range(2):
        key = split(key)[0]
    keys = split(split(key)[1], BLOCK)
    return jax.vmap(lambda k, th: fit(k, th, y, pgd, steps))(keys, initial)


@partial(jax.jit, static_argnames=("pgd", "steps"))
def optimize_batch(keys, ys, initial, pgd, steps):
    return jax.vmap(lambda k, y, th: optimize_block(k, y, th, pgd, steps))(keys, ys, initial)


@partial(jax.jit, static_argnames=("pgd", "steps"))
def warm_fit(keys, ys, gen, pgd, steps):
    def one(k, y):
        init_key, fit_key = split(fold_in(k, 0x5741524D))
        if pgd:
            # Preserve the historical paired diagnostic. Only column 0 competes.
            other = ts.params_to_free_vector(ts.sample_initial_params(init_key))
            return jax.vmap(lambda th: fit(fit_key, th, y, True, steps))(jnp.stack([gen, other]))
        return fit(fit_key, gen, y, False, steps)

    return jax.vmap(one)(keys, ys)


@jax.vmap
def validation_keys(key):
    for _ in range(3):
        key = split(key)[0]
    return split(split(key)[0], 20)


@jax.jit
def validate(keys, candidates, ys):
    # Use the same 20 fresh simulations for every candidate within a fit.
    shared = jax.vmap(statistic, in_axes=(None, 0, None))
    values = jax.lax.map(lambda k: jax.vmap(shared)(k, candidates, ys), keys.swapaxes(0, 1))
    return values.transpose(1, 2, 0)


def select(theta, loss, validation):
    mean = np.asarray(validation).mean(-1, dtype=np.float64)
    valid = np.isfinite(theta).all(-1) & np.isfinite(loss) & np.isfinite(mean)
    if not valid.any(-1).all():
        raise ValueError("A fit has no finite candidates")
    return np.where(valid, mean, np.inf).argmin(-1)


def fit_random(keys, ys, validation, pgd, blocks, steps, *, observed=False):
    def block(i):
        ks = keys if i == 0 else jax.vmap(lambda k: fold_in(k, 0x50474431 + i))(keys)
        initial = starts(ks, ys)
        if observed:
            theta, loss = optimize_block(ks[0], ys[0], initial[0], pgd, steps)
            theta, loss = theta[None], loss[None]
        else:
            theta, loss = optimize_batch(ks, ys, initial, pgd, steps)
        return theta, loss, validate(validation, theta, ys)

    return tuple(jnp.concatenate(items, axis=1) for items in zip(*(block(i) for i in range(blocks))))


def trial(method, seed, horizon, key, *, steps=STEPS, draws=B):
    name, count = METHODS[method]
    pgd, blocks = name == "PGD", count // BLOCK
    rng, data_key = split(key)
    y = FAMILIES[horizon].sample_with_params(data_key, ts.small_model_default_params, N)
    _, test = split(rng)
    test, fit_key = split(test)
    test, gen_key = split(test)
    test, bootstrap_key = split(test)
    _, score_key = split(test)
    pairs = jax.vmap(split)(split(bootstrap_key, draws))
    bf, bs = pairs[:, 0], pairs[:, 1]
    vk, bv = validation_keys(fit_key[None]), validation_keys(bf)
    jax.block_until_ready((y, fit_key, gen_key, score_key, bf, bs, vk, bv))
    start = perf_counter()
    theta, loss, val = fit_random(fit_key[None], y[None], vk, pgd, blocks, steps, observed=True)
    gen = theta[0, int(select(theta[0], loss[0], val[0]))]
    observed = float(statistic(score_key, gen, y))
    by = NULL.sample_with_params(gen_key, ts.free_vector_to_params(gen), N * draws)
    by = by.reshape(draws, N, 1)

    # The original GPU jobs used two padded batches of 100 for 199 replicates.
    batches = []
    for offset in range(0, draws, 100):
        ix = jnp.minimum(jnp.arange(offset, offset + min(draws, 100)), draws - 1)
        batches.append(fit_random(bf[ix], by[ix], bv[ix], pgd, blocks, steps))
    bt, bl, values = (jnp.concatenate(parts)[:draws] for parts in zip(*batches))
    values = np.asarray(values)
    idx = select(bt, bl, values)
    j = np.arange(draws)
    random = np.asarray(score_many(bs, bt[j, idx], by))
    wt, wl = warm_fit(bf, by, gen, pgd, steps)
    if pgd:
        wv = np.asarray(validate(bv, wt, by))[:, 0]
        wt, wl = wt[:, 0], wl[:, 0]
    else:
        wv = np.asarray(validate(bv, wt[:, None], by))[:, 0]
    warm = np.asarray(score_many(bs, wt, by))
    wins = ((wv.mean(-1, dtype=float) < values[j, idx].mean(-1, dtype=float))
            & np.isfinite(wl) & np.isfinite(wt).all(-1))
    seconds = perf_counter() - start
    if draws == B:
        pvalues(observed, np.where(wins, warm, random))
    return dict(method=method, seed=seed, horizon=horizon, key=np.asarray(key),
                data_hash=sha256(np.asarray(y).tobytes()).hexdigest(), observed=observed,
                random=random, warm=warm, wins=wins, seconds=seconds, reused=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--seeds", type=int, choices=range(1, N_SEEDS + 1), metavar="1..140", default=N_SEEDS)
    parser.add_argument("--output", type=Path, default=Path("runs/toggle_switch"))
    parser.add_argument("--smoke", action="store_true", help="Two updates and two draws, no files saved")
    args = parser.parse_args()
    if jax.config.jax_enable_x64 or not jax.config.jax_threefry_partitionable:
        parser.error("Set JAX_ENABLE_X64=false and JAX_THREEFRY_PARTITIONABLE=true")
    rng = jax.random.PRNGKey(MASTER_SEED)
    for seed in range(1 if args.smoke else args.seeds):
        rng, key = split(rng)
        for h in HORIZONS:
            for method in args.methods:
                path = args.output / method / f"T{h}_{seed:03d}.npz"
                if args.smoke:
                    row = trial(method, seed, h, key, steps=2, draws=2)
                    if not np.isfinite([row["observed"], *row["random"], *row["warm"]]).all():
                        raise ValueError("Smoke test produced nonfinite scores")
                    print("Smoke test passed", method, h, flush=True)
                    continue
                if path.exists():
                    with np.load(path, allow_pickle=False) as row:
                        if (row["method"] != method or row["seed"] != seed or row["horizon"] != h
                                or not np.array_equal(row["key"], key)):
                            raise ValueError(f"Unexpected trial in {path}")
                        pvalues(row["observed"], np.where(row["wins"], row["warm"], row["random"]))
                    continue
                row = trial(method, seed, h, key)
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.savez_compressed(f, **row)
                tmp.replace(path)
                print(path, round(row["seconds"], 2), "s", flush=True)


if __name__ == "__main__":
    main()
