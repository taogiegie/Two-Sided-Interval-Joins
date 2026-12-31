# Numerical companion

[Read the six-page derivation](numerical_bounds.pdf) · [LaTeX source](numerical_bounds.tex) · [Check the constants](check_bounds.py)

| Section | Numerical question | Check |
|---|---|---|
| 1–2 | Which prefix errors are covered by the 0.006 distance margin, and when is the stride a permutation? | `quick()`, [traversal cases](../stride/) |
| 3–4 | How do the integer proxy, Fourier table and scale 2,048 affect the packet bound? | `packet()`, `table()` |
| 5 | Which centered-sum errors do the sliding guards cover? | `verifier()`, [CPU windows](../transfer/evidence/) |
| 6 | How are sign, equality, interval endpoints and weakest scores checked? | [Independent integer oracle](../correctness/) |
| 7 | Which assumptions make a cutoff of 0.9499 sufficient at a threshold of 0.95? | `external()`, [external diagonal cases](../evidence/external-boundary.csv) |

From this directory run `python -B check_bounds.py` with Python 3.10+.
The largest certified excess for the tested widths through 800 is below
0.000846. The verifier checks the centered-sum error against 4.1 × 10⁻¹⁰
through 400 and 9.4 × 10⁻¹⁰ through 800. External retrieval bounds are
conditional on the normalization and rounding assumptions in §7.
To check recorded GPU decisions against exact labels from the repository root,
run `python -B evidence/boundary.py` with NumPy.

The PDF and source are the standalone numerical appendix. To rebuild locally
with pdfLaTeX, run `pdflatex -no-shell-escape numerical_bounds.tex` twice
in a scratch directory containing a copy of the source. The root manifest
covers the distributed PDF byte for byte, including its compilation metadata.
