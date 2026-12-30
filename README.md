# Verification pack for the BPTT worked example

Three files, one purpose: show that the numbers printed in the 15-page worked example
are correct, by reproducing them a second and a third way.

| File | What it does |
|---|---|
| `verify_bptt.py` | Rebuilds the exact two-layer, two-step network from the paper, re-derives every gradient from scratch, and compares against the printed values and against finite differences. |
| `verify_general.py` | A general recurrent network (3 time steps, 3 hidden units, random weights, three trials) where finite differences verify the analytic BPTT. Proves the check is not tuned to one configuration. |
| `verification_table.md` / `.csv` | The result, ready to paste into a paper. |

## Result

- Forward pass matches: loss `0.474076984`, `ŷ` `0.622459331`, `c_2^[2]` `[0.63125, 0.36875]`.
- All eight printed gradient blocks reproduced.
- Largest absolute difference between the printed value and the independent analytic
  BPTT: **5.0 × 10⁻¹⁰**, i.e. agreement in every printed digit.
- Largest difference between the printed value and the chain-rule-free finite
  difference estimate: **5.0 × 10⁻¹⁰**.
- General network, all parameters, three trials: worst difference **2.9 × 10⁻¹⁰**.

Run both with:

```
python3 verify_bptt.py
python3 verify_general.py
```

## Paragraph you can paste into the paper

> **Verification.** The gradients printed in Section 4 were reproduced independently.
> A NumPy implementation of the same two-layer, two-step network was written from the
> forward and backward equations alone, and every parameter gradient was compared with
> the printed value and with a central finite-difference estimate of the same
> derivative (step 1 × 10⁻⁶), which uses no chain rule at all. All eight gradient
> blocks agree with the printed values to within 5 × 10⁻¹⁰, meaning the two agree in
> every digit shown. To confirm that the check is not specific to this configuration,
> the same analytic backpropagation was applied to a general network with three time
> steps, three hidden units and randomly initialised weights over three trials; there,
> analytic and finite-difference gradients agree to within 2.9 × 10⁻¹⁰ for every
> parameter. Code and outputs are archived at [DOI].

## What it does and does not show

It shows the arithmetic in the paper is right, which is the claim a reviewer can check.
It does **not** show the example teaches better than any other, or that the illustrative
data mean anything — say so in the limitations section.

## To finish it off

1. Put `verification/` in a public GitHub repository.
2. Upload a release of that repository to Zenodo — you get a **software DOI**, separate
   from the paper DOI.
3. Cite both in the paper and in the cover letter.

That combination — a preprint, a reproduction script with a DOI, and a table of
agreements to ten decimal places — is what makes this a reproducibility contribution
rather than a blog post with pictures.
