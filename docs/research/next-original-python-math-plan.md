# Next mathematical work on the original Python SLAM

Prepared October 16, 2026. Baseline: merged main `91a8a25`, with the retained
owned-observation optimization. Planning only: no estimator change, benchmark,
data acquisition or new model delegation. Real-time is outside the requirement.

**Recommendation: investigate why the existing robust image objective can
provide weak pose constraints on sequence01 before attempting another solver
rewrite or broader GPU port. Start with a passive saved-data diagnostic.**

This extends the earlier bounded Math Research assessment
`own-python-math-research32.md`; it does not claim a new specialist/model run.
The existing research already identified the rank-versus-curvature gap. The
additional work here connects it to a concrete next-step decision, checks local
algebra, and constrains later performance work to its possible benefit.

## What the current results establish

- The merged observation optimization preserves the previous mapper's outputs
  and accuracy while reducing observed runtime. It is a performance change.
- Full01 seed0 has only about0.444% lower aligned ATE than the tested stereo VO,
  worse raw ATE, and substantially greater runtime. That is a weak tradeoff.
- Other sequences have larger accuracy gains; one difficult sequence cannot be
  used to conclude that mapping or BA is universally unhelpful.
- The VO column excludes offline loop verification and pose-graph optimization.
  It does not compare the current system with the complete older offline SLAM.
- Earlier frontend diagnostics found larger rotation errors around map-only
  fallback intervals, but those are source-specific, coupled observations.
  They do not prove the same cause dominates the merged source or license a fix.
- Old runtime profiles identify possible costs, not the merged source's current
  end-to-end proportions. Overlapping times must not be added.

## 1. First mathematical target: useful robust pose constraints

The current image residual in `src/local_bundle.py` uses componentwise Huber
loss with delta2 pixels. `src/pose_observability.py` explicitly measures
structural rank of the raw image Jacobian, not covariance or robust curvature.
This is a limitation of the inference one can draw from rank, not a demonstrated
bug in the module's stated contract.

At a fixed state away from loss, clipping and projection boundaries, write the
scaled affine residual model as

\[
r(q,w)=r_0+Aq+Bw,\qquad M(q,w)=\sum_i h_\delta(r_i),
\]

where q denotes camera increments, w point increments, and

\[
h_\delta(r)=\begin{cases}r^2/2,&|r|\le\delta,\\
\delta(|r|-\delta/2),&|r|>\delta.\end{cases}
\]

Let I be the scalar rows with \(|r_{0i}|<\delta\). For any camera direction v,

\[
\min_w \frac{d^2}{dt^2}M(tv,tw)\big|_{t=0}
=\min_w\|A_Iv+B_Iw\|^2
=\|(I-B_IB_I^+)A_Iv\|^2.
\]

**Mechanism and proof.** On a fixed Huber branch, each inlier scalar row has
second derivative one and each outlier row zero. The affine chain rule gives
the first equality. Orthogonal projection onto the complement of the column
space of B_I gives the second; the Moore-Penrose inverse includes singular
point blocks. Fixed-point observations supply camera-only rows. Retain the
engine's fixed cameras, world gauge and variable scales.

Raw rank can be misleading: on -1<x<1, with delta2,
\(h_2(x-3)+h_2(x+3)=8\), although the raw Jacobian [1,1]^T has rank1.
Thus full raw rank does not establish positive robust curvature.

This result is for an **affine residual model**. The nonlinear objective also
has \(\sum_i h'_\delta(r_i)\nabla^2r_i\). Zero affine curvature is not proof of
a physical gauge, nonlinear failure or a safe reason to skip BA. Positive IRLS
weights and damping provide different surrogate/algorithmic curvature; neither
should be reported as independent sensor information.

### Smallest useful next task

1. Inventory the three existing saved BA problems/captures, verifying their
   source, objective, masks, charts and payload hashes. No new trajectory replay.
   If required residual/measurement data are missing, record that exact gap.
2. Predeclare those three cases and inspect every available prepared/solved
   state in that fixed set. Do not select snapshots or thresholds using GT.
3. Record raw reduced rank, inlier-row reduced curvature rank and scaled
   spectra, directional gradients, boundary flags and actual solver/acceptance
   outcome. Preserve all rows, including failures and missing states.
4. Validate the projection identity on manufactured singular and nonsingular
   blocks and local directional derivatives. Finite numerical checks support
   the encoded cases, not a universal SLAM correctness claim.
5. Stop if derivatives disagree, data are absent, or no relevant discrepancy
   appears. Three saved problems cannot establish trajectory-wide causation.

**Decision after that task:** determine whether there is evidence for an
accuracy investigation of weak geometric support. Do not add a live rank
threshold, disable BA, or relax geometry merely because this diagnostic exists.
Any live acceptance rule needs a separate mechanism and later validation.

## 2. Accuracy route if the diagnostic supports it: stereo uncertainty

Depth from effective disparity d is \(Z=f_xb/d\), so first-order propagation
gives

\[
\operatorname{Var}(Z)\approx(f_xb/d^2)^2\operatorname{Var}(d).
\]

Small disparities can therefore make fixed-depth pose constraints overconfident.
For independent target detections and an uncertain source point, a local model is

\[
\Sigma_e=\Sigma_{\rm target}+J_\pi R^T\Sigma_XRJ_\pi^T.
\]

This is a candidate mechanism, not a justification for arbitrary inverse-depth
weights. Calibration, disparity bias/outliers, shared endpoint measurements and
point/pose correlations are unresolved. Reusing a measurement in several
factors does not create independent information. A covariance model cannot fix
a wrong association or absent static support.

**Prerequisite:** evidence for a calibrated noise/correlation model. Without
it, defer this route rather than revive the already rejected two-view variants.

## 3. Bounded speed route: analytic Jacobians, only if cost justifies them

The live BA currently passes a sparse pattern but no analytic `jac` to
`least_squares`. The observability module already contains projection
derivatives. Reusing verified derivatives could remove finite-difference
residual work, while preserving the residual objective and robust-loss policy.
This is a distinct hypothesis from the rejected native LSMR recurrence.

For camera-to-world pose (R,c), world point X, and p=R^T(X-c), the existing
additive absolute Rodrigues chart gives

\[
\frac{\partial p}{\partial\phi}=[p]_\times J_r(\phi),\quad
\frac{\partial p}{\partial c}=-R^T,\quad
\frac{\partial p}{\partial X}=R^T.
\]

This follows from R(phi+dphi)=R(phi) Exp([J_r(phi)dphi]_x) to first order and
-[a]_x p=[p]_x a. It is not an interchangeable local SE(3) update chart.

For ordinary rectified calibration, positive unclamped Z and unclipped left
residuals, the projection derivative for (uL,vL,uR) is

\[
D=\begin{bmatrix}
f_x/Z&0&-f_xp_x/Z^2\\
0&f_y/Z&-f_yp_y/Z^2\\
f_x/Z&0&f_x(b-p_x)/Z^2
\end{bmatrix}.
\]

Then Jpose=D[[p]_x J_r,-R^T], Jpoint=DR^T. The actual implementation also
supports complete K, denominator clamps, cheirality penalties, component masks
and clipping. Its analytic path must match those branches or fail closed.
Loss/clipping kinks require explicit treatment. Return raw residual Jacobians
to SciPy; do not apply Huber weights twice. Experimental extra factor charts
need their own derivative coverage or the unchanged numerical fallback.

**First obstruction:** whole-pipeline value is unknown. Older saved-solver
profiles already put most solver time in LSMR, so eliminating finite differences
may have limited benefit. For affected fraction f and local acceleration s,

\[
T_{new}/T_{old}=1-f+f/s.
\]

Even infinite local acceleration can remove only fraction f of runtime.
Use source-matched existing attribution where available; otherwise defer the
performance claim. Do not extrapolate old profile percentages to current runs.
An analytic Jacobian can change floating-point steps and trajectories even
with the same mathematical objective; exact-output equivalence is not promised.

## Execution boundary and priorities

| Order | Deliverable | Confidence and limit |
|---|---|---|
| 1 | Passive robust-curvature analysis on the fixed saved problems | High confidence in the affine identity; unproven relevance to trajectory error |
| 2 | Source-matched explanation of full01 geometry/fallback weakness | Cause remains unknown; no new gating threshold or GT-fed decision |
| 3 | Stereo noise/correlation model, if prerequisites exist | Mathematically motivated; calibration currently missing |
| 4 | Analytic-Jacobian feasibility and cost ceiling | Derivatives are tractable; end-to-end speed benefit uncertain |
| Separate reporting | Compare saved complete old offline-SLAM records with current records only where inputs, stages and metrics align | No claim that VO timing includes graph optimization; missing comparability stays explicit |

The first task can use saved evidence without another benchmark. This request
does not authorize implementation or future benchmark runs. Main and all43
engine modules remain unchanged. Later algorithm changes would need separate
validation authorization; the completed benchmarks cannot certify new code.

No new ORB-SLAM3 replacement, GPU kernel sweep, native visitor/LSMR retry,
threshold sweep, BA-off route or favorable-seed selection is proposed.

## What was checked for this plan

Math Research and SymPy were used directly. SymPy1.14.0 checked the scalar-Huber
counterexample, one exact rational affine-elimination instance, the smooth
rectified projection derivative and the cross-product sign identity. The
general projection argument is given above; a finite instance is not its proof.
No nonlinear accuracy, convergence or runtime gain was demonstrated.

Local replayable check:
`results/recovery-campaign/20261006T003837Z/incremental-prior-prototype/check_next_math_plan.py`.
Its record is `next-original-python-math-checks.json` in the same campaign.
All43 engine file hashes were equal before and after. No estimator or benchmark
was invoked. The existing Lane assessment was reused; no additional model call
or usage reservation was made.
