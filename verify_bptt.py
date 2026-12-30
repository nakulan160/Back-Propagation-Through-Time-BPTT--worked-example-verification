"""Independent verification of the hand-computed BPTT gradients in the paper.

Three routes to the same numbers, then a comparison table:

  1. PRINTED   - the values as they appear in the 15-page worked example.
  2. BPTT      - this file's analytic backpropagation, written from scratch here.
  3. FINITE    - central differences on the loss, i.e. no chain rule at all.

If BPTT and FINITE agree with PRINTED, the hand derivation in the paper is correct.

Run:  python3 verify_bptt.py
Writes: verification_table.md, verification_table.csv
"""
import csv
from pathlib import Path

import numpy as np

np.set_printoptions(precision=9, suppress=True)

# ---------------------------------------------------------------- the network
# exactly the parameters printed in the paper
W_hx1 = np.array([[0.25], [1.00]])          # 2 x 1
W_hh1 = np.array([[0.75, 0.50], [0.50, 1.00]])
W_hx2 = np.array([[0.25, 0.75], [0.25, 0.25]])
W_hh2 = np.array([[0.75, 1.00], [0.75, 1.00]])
W_hy = np.array([[0.50], [0.50]])           # 2 x 1 column
beta1 = np.zeros((2, 1))
beta2 = np.zeros((2, 1))
q = 0.0

x = [np.array([[0.20]]), np.array([[0.30]])]   # one abundance per time step
y = 1.0                                        # true label


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def forward(x1, x2, p=None):
    """Two layers, two time steps. p lets finite differences poke the weights."""
    P = dict(W_hx1=W_hx1, W_hh1=W_hh1, W_hx2=W_hx2, W_hh2=W_hh2, W_hy=W_hy,
             beta1=beta1, beta2=beta2, q=np.array([[q]]))
    if p:
        P.update(p)

    h0 = np.zeros((2, 1))
    # layer 1
    a1_1 = P["W_hx1"] * x1
    b1_1 = P["W_hh1"] @ h0
    c1_1 = a1_1 + b1_1 + P["beta1"]
    h1_1 = np.maximum(c1_1, 0.0)

    a2_1 = P["W_hx1"] * x2
    b2_1 = P["W_hh1"] @ h1_1
    c2_1 = a2_1 + b2_1 + P["beta1"]
    h2_1 = np.maximum(c2_1, 0.0)

    # layer 2
    a1_2 = P["W_hx2"] @ h1_1
    b1_2 = P["W_hh2"] @ h0
    c1_2 = a1_2 + b1_2 + P["beta2"]
    h1_2 = np.maximum(c1_2, 0.0)

    a2_2 = P["W_hx2"] @ h2_1
    b2_2 = P["W_hh2"] @ h1_2
    c2_2 = a2_2 + b2_2 + P["beta2"]
    h2_2 = np.maximum(c2_2, 0.0)

    # output
    o = P["W_hy"].T @ h2_2
    z = o + P["q"]
    yhat = sigmoid(z)
    loss = -(y * np.log(yhat) + (1 - y) * np.log(1 - yhat))

    cache = dict(a1_1=a1_1, c1_1=c1_1, h1_1=h1_1, c2_1=c2_1, h2_1=h2_1,
                 c1_2=c1_2, h1_2=h1_2, c2_2=c2_2, h2_2=h2_2,
                 o=o, z=z, yhat=yhat)
    return float(np.squeeze(loss)), cache


def backward(cache, p=None):
    """Analytic BPTT, written independently of the paper's algebra."""
    P = dict(W_hx1=W_hx1, W_hh1=W_hh1, W_hx2=W_hx2, W_hh2=W_hh2, W_hy=W_hy,
             beta1=beta1, beta2=beta2, q=np.array([[q]]))
    if p:
        P.update(p)

    yhat = cache["yhat"]
    g = {}

    # loss -> yhat -> z -> o, q
    dL_dyhat = -y / yhat + (1 - y) / (1 - yhat)
    dyhat_dz = yhat * (1 - yhat)
    dL_dz = dL_dyhat * dyhat_dz                     # = yhat - y
    g["q"] = dL_dz.copy()
    dL_do = dL_dz.copy()                            # z = o + q
    g["W_hy"] = cache["h2_2"] @ dL_do.T

    dL_dh2_2 = P["W_hy"] @ dL_do                    # o = W_hy^T h2_2
    dL_dc2_2 = dL_dh2_2 * (cache["c2_2"] > 0)

    # c2_2 = W_hx2 h2_1 + W_hh2 h1_2 + beta2
    g["W_hx2"] = dL_dc2_2 @ cache["h2_1"].T
    dL_dh2_1 = P["W_hx2"].T @ dL_dc2_2
    g["W_hh2"] = dL_dc2_2 @ cache["h1_2"].T
    dL_dh1_2 = P["W_hh2"].T @ dL_dc2_2
    g["beta2"] = dL_dc2_2.copy()

    dL_dc1_2 = dL_dh1_2 * (cache["c1_2"] > 0)
    # c1_2 = W_hx2 h1_1 + W_hh2 h0 + beta2
    g["W_hx2"] = g["W_hx2"] + dL_dc1_2 @ cache["h1_1"].T
    dL_dh1_1 = P["W_hx2"].T @ dL_dc1_2
    # h0 = 0, so the W_hh2 h0 term contributes nothing
    g["beta2"] = g["beta2"] + dL_dc1_2

    # layer 1, step 2: c2_1 = W_hx1 x2 + W_hh1 h1_1 + beta1
    dL_dc2_1 = dL_dh2_1 * (cache["c2_1"] > 0)
    g["W_hx1"] = dL_dc2_1 * x[1]
    g["W_hh1"] = dL_dc2_1 @ cache["h1_1"].T
    dL_dh1_1 = dL_dh1_1 + P["W_hh1"].T @ dL_dc2_1
    g["beta1"] = dL_dc2_1.copy()

    # layer 1, step 1: c1_1 = W_hx1 x1 + W_hh1 h0 + beta1
    dL_dc1_1 = dL_dh1_1 * (cache["c1_1"] > 0)
    g["W_hx1"] = g["W_hx1"] + dL_dc1_1 * x[0]
    # h0 = 0 again, so no W_hh1 term from step 1
    g["beta1"] = g["beta1"] + dL_dc1_1
    return g


def finite_difference(param_name, shape, idx, eps=1e-6):
    """Central difference on the loss: no chain rule used at all."""
    base = {"W_hx1": W_hx1, "W_hh1": W_hh1, "W_hx2": W_hx2, "W_hh2": W_hh2,
            "W_hy": W_hy, "beta1": beta1, "beta2": beta2, "q": np.array([[q]])}
    out = np.zeros(len(idx))
    for k, i in enumerate(idx):
        plus = {param_name: base[param_name].astype(float).copy()}
        minus = {param_name: base[param_name].astype(float).copy()}
        plus[param_name][i] += eps
        minus[param_name][i] -= eps
        lp, _ = forward(x[0], x[1], plus)
        lm, _ = forward(x[0], x[1], minus)
        out[k] = (lp - lm) / (2 * eps)
    return out


# ------------------------------------------------------- what the paper prints
PRINTED = {
    "dL/dW_hh^[1]": np.array([[-0.004719258, -0.018877033],
                              [-0.009438517, -0.037754067]]),
    "dL/dW_hh^[2]": np.array([[-0.030675179, -0.011798146],
                              [-0.030675179, -0.011798146]]),
    "dL/dW_hx^[1]": np.array([[-0.094385167], [-0.165174043]]),
    "dL/dW_hx^[2]": np.array([[-0.054271471, -0.155735526],
                              [-0.058990729, -0.174612559]]),
    "dL/dW_hy": np.array([[-0.238322547], [-0.139218122]]),
    "dL/dbeta^[1]": np.array([[-0.424733252], [-0.731485046]]),
    "dL/dbeta^[2]": np.array([[-0.471925836], [-0.566311003]]),
    "dL/dq": np.array([[-0.377540669]]),
}
FORWARD = {
    "h_1^[1]": np.array([[0.05], [0.20]]),
    "c_1^[2]": np.array([[0.1625], [0.0625]]),
    "c_2^[2]": np.array([[0.63125], [0.36875]]),
    "yhat": np.array([[0.622459331]]),
    "loss L": np.array([[0.474076984]]),
}
KEY = {"dL/dW_hh^[1]": "W_hh1", "dL/dW_hh^[2]": "W_hh2",
       "dL/dW_hx^[1]": "W_hx1", "dL/dW_hx^[2]": "W_hx2",
       "dL/dW_hy": "W_hy", "dL/dbeta^[1]": "beta1", "dL/dbeta^[2]": "beta2",
       "dL/dq": "q"}


def main():
    loss, cache = forward(x[0], x[1])
    grads = backward(cache)

    print("forward pass")
    print(f"  loss          {loss:.9f}   (paper: 0.474076984)")
    print(f"  yhat          {cache['yhat'].item():.9f}   (paper: 0.622459331)")
    print(f"  c_2^[2]       {cache['c2_2'].ravel()}   (paper: [0.63125 0.36875])")

    rows, worst = [], 0.0
    print("\ngradients: printed vs independent BPTT vs finite differences")
    for name, printed in PRINTED.items():
        mine = np.asarray(grads[KEY[name]]).reshape(printed.shape)
        pname = KEY[name]
        flat_idx = [(i, j) for i in range(printed.shape[0]) for j in range(printed.shape[1])]
        fd = finite_difference(pname, printed.shape, flat_idx).reshape(printed.shape)
        d_bptt = np.max(np.abs(mine - printed))
        d_fd = np.max(np.abs(fd - printed))
        worst = max(worst, d_bptt)
        rows.append((name, printed.ravel()[0], mine.ravel()[0], fd.ravel()[0],
                     d_bptt, d_fd))
        print(f"  {name:16s} max|BPTT-printed| = {d_bptt:.3e}   "
              f"max|FD-printed| = {d_fd:.3e}")

    print(f"\nworst absolute difference (printed vs BPTT): {worst:.3e}")

    out = Path(__file__).parent
    with open(out / "verification_table.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["quantity", "printed (first entry)", "this BPTT",
                    "finite difference", "max abs diff BPTT", "max abs diff FD"])
        for r in rows:
            w.writerow([r[0], f"{r[1]:.9f}", f"{r[2]:.9f}", f"{r[3]:.9f}",
                        f"{r[4]:.1e}", f"{r[5]:.1e}"])

    lines = ["| Quantity | Printed in the worked example | Independent BPTT | "
             "Finite differences | Max abs. difference |",
             "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r[0]} | {r[1]:.9f} | {r[2]:.9f} | {r[3]:.9f} | {r[4]:.1e} |")
    (out / "verification_table.md").write_text("\n".join(lines) + "\n")
    print("\nwrote verification_table.md and verification_table.csv")


if __name__ == "__main__":
    main()
