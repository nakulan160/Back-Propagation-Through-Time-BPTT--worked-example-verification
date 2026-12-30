"""Second check: a general recurrent network, randomly initialised, three time steps.

Nothing here is tuned to the two-step example in the paper. It exists to show that
the analytic BPTT in verify_bptt.py is not accidentally right on one configuration:
the same algebra, written generically, is checked against finite differences.

Run:  python3 verify_general.py
"""
import numpy as np

rng = np.random.default_rng(20261224)


def relu(v):
    return np.maximum(v, 0.0)


def sigmoid(v):
    return 1.0 / (1.0 + np.exp(-v))


def build(T=3, n_in=1, n_hid=3, seed=None):
    r = np.random.default_rng(seed) if seed is not None else rng
    return dict(
        W_hx1=r.normal(size=(n_hid, n_in)), W_hh1=r.normal(size=(n_hid, n_hid)),
        b1=r.normal(size=(n_hid, 1)),
        W_hx2=r.normal(size=(n_hid, n_hid)), W_hh2=r.normal(size=(n_hid, n_hid)),
        b2=r.normal(size=(n_hid, 1)),
        W_hy=r.normal(size=(n_hid, 1)), q=r.normal(size=(1, 1)),
        X=r.normal(size=(T, n_in)), y=float(r.integers(0, 2)),
    )


def forward(p):
    h1 = np.zeros_like(p["b1"])
    h2 = np.zeros_like(p["b2"])
    hs1, hs2, cs1, cs2 = [], [], [], []
    for t in range(p["X"].shape[0]):
        xt = p["X"][t].reshape(-1, 1)
        c1 = p["W_hx1"] @ xt + p["W_hh1"] @ h1 + p["b1"]
        h1 = relu(c1)
        c2 = p["W_hx2"] @ h1 + p["W_hh2"] @ h2 + p["b2"]
        h2 = relu(c2)
        hs1.append(h1); hs2.append(h2); cs1.append(c1); cs2.append(c2)
    o = p["W_hy"].T @ h2
    z = o + p["q"]
    yhat = sigmoid(z)
    loss = -(p["y"] * np.log(yhat) + (1 - p["y"]) * np.log(1 - yhat))
    return float(np.squeeze(loss)), dict(hs1=hs1, hs2=hs2, cs1=cs1, cs2=cs2, yhat=yhat)


def backward(p, cache):
    """BPTT for the general network. Nothing is assumed about T or the hidden size."""
    T = p["X"].shape[0]
    n = p["b1"].shape[0]
    zero_h = np.zeros((n, 1))
    g = {k: np.zeros_like(p[k]) for k in
         ("W_hx1", "W_hh1", "b1", "W_hx2", "W_hh2", "b2", "W_hy", "q")}

    dL_dz = cache["yhat"] - p["y"]
    g["q"] = dL_dz.copy()
    g["W_hy"] = cache["hs2"][-1] @ dL_dz.T

    dc2_next = None
    dc1_next = None
    for t in reversed(range(T)):
        # gradient arriving at h2_t: from the output, plus from step t+1 through W_hh2
        dh2 = p["W_hy"] @ dL_dz if t == T - 1 else np.zeros_like(zero_h)
        if dc2_next is not None:
            dh2 = dh2 + p["W_hh2"].T @ dc2_next
        dc2 = dh2 * (cache["cs2"][t] > 0)
        g["W_hx2"] += dc2 @ cache["hs1"][t].T
        g["W_hh2"] += dc2 @ (cache["hs2"][t - 1].T if t else zero_h.T)
        g["b2"] += dc2

        # gradient arriving at h1_t: from c2_t, plus from step t+1 through W_hh1
        dh1 = p["W_hx2"].T @ dc2
        if dc1_next is not None:
            dh1 = dh1 + p["W_hh1"].T @ dc1_next
        dc1 = dh1 * (cache["cs1"][t] > 0)
        xt = p["X"][t].reshape(-1, 1)
        g["W_hx1"] += dc1 @ xt.T
        g["W_hh1"] += dc1 @ (cache["hs1"][t - 1].T if t else zero_h.T)
        g["b1"] += dc1

        dc2_next, dc1_next = dc2, dc1
    return g


def numeric(p, name, eps=1e-6):
    base = p[name]
    out = np.zeros_like(base)
    for i in np.ndindex(base.shape):
        q = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in p.items()}
        q[name][i] += eps
        lp, _ = forward(q)
        q[name][i] -= 2 * eps
        lm, _ = forward(q)
        out[i] = (lp - lm) / (2 * eps)
    return out


def main():
    worst = 0.0
    for trial, seed in enumerate((11, 22, 33), start=1):
        p = build(T=3, n_hid=3, seed=seed)
        loss, cache = forward(p)
        ana = backward(p, cache)
        print(f"trial {trial}: 3 time steps, 3 hidden units, loss = {loss:.9f}")
        for name in ("W_hx1", "W_hh1", "b1", "W_hx2", "W_hh2", "b2", "W_hy", "q"):
            num = numeric(p, name)
            d = float(np.max(np.abs(ana[name] - num)))
            worst = max(worst, d)
            print(f"   {name:6s} max |analytic - finite difference| = {d:.3e}")
    print(f"\nworst difference over all trials and parameters: {worst:.3e}")
    print("verdict:", "PASS" if worst < 1e-5 else "FAIL")


if __name__ == "__main__":
    main()
