"""Two-dimensional surrogate and proposal models for the CPU pilot."""

# %% setup
import os

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np

FIRST, BATCH, ROUNDS, SCOUTS = 64, 32, 4, 8
RECT_H, RECT_W = 11, 12
KEEP = RECT_H * RECT_W
EPOCHS = 160
N = 51
axis = np.linspace(-1, 1, N)
grid = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
sigma = np.array([0.19, 0.06])


def mean_response(x, task):
    a, b = x.T
    if task == "curved":
        return np.c_[0.32 * a, b - 0.8 * a**2]
    if task == "wave":
        return np.c_[a * a, (1 - 0.12 * a) * b - 0.55 * np.sin(4 * a)]
    # b interacts with a, which challenges a simple additive model.
    return np.c_[a * a, (1 + 0.38 * a) * b - 0.8 * a * a]


def setup(task, seed):
    rng = np.random.default_rng(23000 + seed)
    a = rng.uniform(-0.82, -0.56)
    b = (0.8 * a * a + rng.uniform(-0.08, 0.08)) / (
        1 if task == "curved" else 1 + 0.38 * a
    )
    if task == "wave":
        b = (0.55 * np.sin(4 * a) + rng.uniform(-0.08, 0.08)) / (1 - 0.12 * a)
    # The reference parameter is drawn on the discrete grid.
    t = grid[np.argmin(((grid - [a, b]) ** 2).sum(1))]
    obs = mean_response(t[None], task)[0] + sigma * rng.normal(size=2)
    yy = mean_response(grid, task)
    d2 = (((yy - obs) / sigma) ** 2).sum(1)
    p = np.exp(-0.5 * (d2 - d2.min()))
    p /= p.sum()
    return obs, yy, p, d2


# %% models
# Piecewise-linear spline KAN. Each edge is a linear term plus seven hinge
# functions. Slopes can change at each fixed knot. One bias per output node.
knots = np.linspace(-0.9, 0.9, 7)


def basis(x):
    return np.concatenate(
        [x] + [np.maximum(x - k, 0) - max(-k, 0) for k in knots], axis=1
    )


def init(kind, seed):
    rng = np.random.default_rng(58000 + seed)
    if kind == "KAN":
        W = np.zeros((16, 6))
        W[:2] = rng.normal(0, 0.32, (2, 6))
        V = np.zeros((48, 2))
        V[:6] = rng.normal(0, 0.32, (6, 2))
        return [W, np.zeros(6), V, np.zeros(2)]
    return [
        rng.normal(0, 0.7, (2, 40)),
        rng.normal(0, 0.2, 40),
        rng.normal(0, 0.15, (40, 2)),
        np.zeros(2),
    ]


def forward(kind, params, X, cache=False):
    W, b, V, c = params
    H = X @ W + b
    Y = basis(H) if kind == "KAN" else np.tanh(H)
    result = Y @ V + c
    return (result, H, Y) if cache else result


def gradient(kind, params, X, y):
    out, H, Y = forward(kind, params, X, True)
    G = (out - y) / len(y)
    J = G @ params[2].T
    if kind == "KAN":
        blocks = np.split(J, 8, axis=1)
        DH = blocks[0].copy()
        for k, block in zip(knots, blocks[1:]):
            DH += block * (H > k)
    else:
        DH = J * (1 - Y * Y)
    return [X.T @ DH, DH.sum(0), Y.T @ G, G.sum(0)]


def quadratic(x):
    a, b = x.T
    return np.c_[np.ones(len(x)), a, b, a * a, a * b, b * b]


def fit(kind, x, y, seed):
    if kind == "Quadratic":
        return np.linalg.lstsq(quadratic(x), y, rcond=None)[0]
    X = basis(x) if kind == "KAN" else x
    params = init(kind, seed)
    m = [np.zeros_like(w) for w in params]
    v = [np.zeros_like(w) for w in params]
    for step in range(1, EPOCHS + 1):
        grads = gradient(kind, params, X, y)
        lr = (0.008 if kind == "KAN" else 0.02) * (0.2 if step > 0.8 * EPOCHS else 1)
        for i, (w, g) in enumerate(zip(params, grads)):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            w -= (
                lr * m[i] / (1 - 0.9**step) / (np.sqrt(v[i] / (1 - 0.999**step)) + 1e-8)
            )
    return params


def predict(kind, params, x):
    if kind == "Quadratic":
        return quadratic(x) @ params
    return forward(kind, params, basis(x) if kind == "KAN" else x)


# %% check
def check_gradients():
    rng = np.random.default_rng(8)
    for kind in ["KAN", "MLP"]:
        x = rng.normal(size=(12, 2))
        X = basis(x) if kind == "KAN" else x
        y = rng.normal(size=(12, 2))
        params = init(kind, 7)
        for w in params:
            w += rng.normal(0, 0.04, w.shape)

        def loss():
            return 0.5 * np.sum((forward(kind, params, X) - y) ** 2) / len(y)

        for w, g in zip(params, gradient(kind, params, X, y)):
            for j in range(w.size):
                old = w.flat[j]
                w.flat[j] = old + 1e-6
                plus = loss()
                w.flat[j] = old - 1e-6
                minus = loss()
                w.flat[j] = old
                assert abs((plus - minus) / 2e-6 - g.flat[j]) < 1e-6
        print(kind, sum(w.size for w in params), "parameters, gradients verified")


# %% adaptive sampling
methods = [
    "Fixed",
    "Uniform",
    "Quadratic",
    "MLP",
    "KAN",
    "KAN box",
    "KAN equal",
    "KAN solo",
]


def focus(pred, obs, method):
    # Lowest predicted residual occupies about 5% of the full grid.
    score = (((pred - obs) / sigma) ** 2).sum(1)
    idx = np.argsort(score)[:KEEP]
    if method == "KAN equal":
        # Maximise predicted mass among axis-aligned 11 x 12 rectangles.
        mass = np.exp(-0.5 * (score - score.min())).reshape(N, N)
        ii = np.pad(mass.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        h, w = RECT_H, RECT_W
        summed = ii[h:, w:] - ii[:-h, w:] - ii[h:, :-w] + ii[:-h, :-w]
        i, j = np.unravel_index(np.argmax(summed), summed.shape)
        return np.arange(N * N).reshape(N, N)[i : i + h, j : j + w].ravel()
    if method == "KAN box":
        z = grid[idx]
        idx = np.flatnonzero(((grid >= z.min(0)) & (grid <= z.max(0))).all(1))
    return idx


def run(task, window, method, seed, details=False):
    obs, oracle, p, d2 = setup(task, seed)
    # Oracle lookup is the toy simulator. The fit sees only queried noisy rows.
    broad = np.arange(len(grid))
    initial = np.flatnonzero(grid[:, 0] >= 0) if window == "half" else broad
    n = FIRST + BATCH * ROUNDS
    rng = np.random.default_rng(12900 + seed)
    noise = rng.normal(size=(n, 2)) * sigma
    start = rng.choice(initial, FIRST, replace=False)
    explore = rng.choice(broad, (ROUNDS, SCOUTS))
    uniforms = rng.random((ROUNDS, BATCH))
    queried = start.copy()
    trace = []
    for r in range(ROUNDS):
        if method in ["Uniform", "Fixed"]:
            region = initial if method == "Fixed" else broad
        else:
            kind = method.split()[0]
            y = oracle[queried] + noise[: len(queried)]
            params = fit(kind, grid[queried], y, seed + 100 * r)
            region = focus(predict(kind, params, grid), obs, method)

        def draw(m):
            return region[(uniforms[r, :m] * len(region)).astype(int)]

        if method in ["Fixed", "KAN solo"]:
            picks = draw(BATCH)
        else:
            picks = np.r_[explore[r], draw(BATCH - SCOUTS)]
        if details:
            trace.append((region.copy(), picks.copy()))
        queried = np.r_[queried, picks]
    assert len(queried) == n
    if method == "Fixed" and window == "half":
        assert (grid[queried, 0] >= 0).all()
    z = grid[queried, 0]
    hit = d2[queried] <= 4
    target = grid[:, 0] < 0
    left = hit & (z < 0)
    right = hit & (z > 0)
    # Fraction of negative-side posterior mass reached within one grid step
    # per axis of a queried negative-side point. Repeated hits count once.
    visited = np.zeros((N + 2, N + 2), dtype=bool)
    iy, ix = np.divmod(queried[z < 0], N)
    for i in range(3):
        for j in range(3):
            visited[iy + i, ix + j] = True
    near = visited[1:-1, 1:-1].ravel()
    reached = p[near & target].sum() / p[target].sum()
    result = dict(
        task=task,
        window=window,
        method=method,
        seed=seed,
        left_hit=int(left.any()),
        both_hit=int(left.any() and right.any()),
        left_count=int(left[FIRST:].sum()),
        useful_fraction=hit[FIRST:].mean(),
        reached=reached,
        left_mass=p[target].sum(),
        region_fraction=len(region) / len(grid),
        region_mass=p[region].sum(),
        left_recall=p[region][target[region]].sum() / p[target].sum(),
    )
    return (result, p, trace, start, d2) if details else result
