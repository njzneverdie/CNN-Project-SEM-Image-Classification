# SEM-06 supplemental study · Can emphasizing high-scoring films help?

Fixed after the literature review and before computing any SEM-06 test scores. This is a separate source-only training experiment. The [primary comparison](PROTOCOL.md) remains unchanged. The reference bank, test set, day roles, native frozen unit-length texture vectors and labels are the same as before. The deployed operating point stays at strict positive median anchor margin. No cutoff selected by observing later images.

[Zhu et al.](https://proceedings.mlr.press/v162/zhu22g.html) study partial AUC with distributionally robust losses. [Narasimhan and Agarwal](https://proceedings.mlr.press/v28/narasimhan13.html) focus ranking on an FPR interval. Here we use a small deterministic linear comparison on existing vectors. It is a project implementation inspired by those ideas. There is no training of a new encoder and no claim of reproducing their solvers.

## One change and its control

Fit a linear direction on the film **reference** parents and porous reference parents only. No held-out calibration film is a training example. Compare two objectives with identical optimization and normalization.

- **All films.** Average pairwise logistic loss over every film, giving each film equal weight.
- **Upper tail.** At each iteration retain the highest-scoring 5% of training films by mass. Weight the last film fractionally as needed. Split the weight of a tie at the boundary evenly. For 60 films the total weight before normalization is 3, and for 65 it is 3.25. This emphasizes hard negatives without choosing a later cutoff.

Each positive day gets equal weight and images within a day get equal weight. For a positive vector p and a film f, the term is log(1 + exp(w · (f − p))). Add 0.01 times squared norm of w divided by two. Start at zero, use exactly 512 full subgradient steps with learning rate 1 / sqrt(step) counting from one. Average the last 256 post-update directions. This finite budget is not an assertion of convergence. Record training losses at the initial, final and averaged directions, plus film weights for the averaged solution. Check that no reference group crosses roles.

For a fitted direction, calculate projections relative to the midpoint of the day-balanced film and porous centers and divide by the direction norm. Generate the two positive source anchor medians by holding out each positive day and fitting a new direction and centers on the remaining bank. Then apply precisely the source cutoff, three rotations, summary metrics, and film-day exclusions of [the primary comparison](PROTOCOL.md). The earlier texture anchor remains the baseline for individual gains and losses. Report all variants, including failures and non-estimable cells. Analyze which days supply the top-scoring films. Evaluate whether low-FPR area, the hindsight ceiling and the actual fixed operating point move together. The additional trial is exploratory, not a replacement for the locked primary.
