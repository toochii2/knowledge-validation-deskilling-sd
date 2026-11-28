# Protocol E7 and E8: concealment regime map and AI-as-tutor variant (exploratory)

Fixed on 28 November 2026, before either analysis was run. Exploratory: these analyses were not part of the protocols for E1 to E4a. Deviations are logged at the end of this file.

Common to both analyses:
- Scenario D (adaptive governance) and the 5,000 Latin hypercube vectors (seed 20261009); horizon 96 months; RK4, dt = 0.125.
- Paired matched test in every cell or arm: the same vectors run with expertise decay (μ as sampled) and without it (μ = 0).

Definitions:
- **ΔQ**: (Q_decay − Q_nodecay)/Q0 at month 96. **ΔE**: (E_decay − E_nodecay)/E0 at month 96.
- **Material loss**: ΔE ≤ −0.10.
- **Concealed loss**: a material loss with |ΔQ| < 0.01; also reported at < 0.05. Concealment share = concealed losses / material losses.
- **Divergence (as in E1)**: Q/Q0 ≥ 0.95 and E/E0 < 0.90 in the decay arm.
- **Analytic prediction**: the two-channel formula in `simulations/e5_concealment.py`, ΔQ ≈ −τ_eff·ΔI_e/K, computed per run.

## Part A: regime map

- **Map 1: AI error prevalence × detection elasticity.**
  - ε0 ∈ {0.02, 0.05, 0.10, 0.15, 0.25, 0.35} (the prior range is 0.02 to 0.35).
  - β_E ∈ {0, 0.5, 1, 2, 3}. The prior range is 0 to 1, so 2 and 3 are reported as extrapolation.
  - Each cell fixes those two values on all 5,000 vectors and leaves the rest as sampled.
- **Map 2: AI error prevalence × capacity stress.** Same ε0 grid; ρ ∈ {0.5, 1.5, 3.0}, which covers the prior range from well resourced to overstretched; β_E as sampled.
- Outcomes per cell:
  - median ΔE;
  - share of material losses;
  - median ΔQ among material losses;
  - concealment share at the 0.01 and 0.05 tolerances;
  - divergence share;
  - median of the analytic prediction among material losses, and the Spearman correlation between predicted and actual ΔQ.
- **Boundary**: the cells where median ΔQ among material losses reaches −0.05 or beyond, meaning quality would reveal a typical material loss.
- **Interpretation fixed in advance:**
  - Concealment is called **structural within the prior** if the concealment share at the 0.01 tolerance is at least 0.5 in every Map 1 cell with β_E ≤ 1 and in every Map 2 cell.
  - The **reliable-AI paradox** (more reliable AI hides deskilling better) is supported if, for β_E ≤ 1, the concealment share falls monotonically as ε0 rises while the median ΔE does not become less negative.

## Part B: AI-as-tutor variant (competing mechanism for link L20)

A new structural option, `tutor_gamma` (γ), is added. It is off by default, so base results are unchanged. AI-assisted (relied-upon) work contributes to practice at a fraction γ of unaided work:

  practice = x + (1 − x)·[(1 − R) + γR]

Two forms:
- **credit**: the learning credit only; decay under reliance is unchanged.
- **credit + slower decay**: the learning credit plus decay reduced to μ(1 − γ).

γ ∈ {0.25, 0.5, 1.0}.

Outcomes, against the base model (γ = 0):
- median E/E0 at month 96;
- 10th percentile of E/E0;
- share of runs with E/E0 < 0.90;
- divergence share;
- share of material losses, and the concealment share at the 0.01 tolerance among them;
- Spearman correlation of Q/Q0 with E/E0 across runs.

Interpretation fixed in advance:
- **The capability-loss finding is robust to tutoring** if, at γ = 0.5 in the credit form, the share of runs with E/E0 < 0.90 is at least half its base value.
- **The concealment finding is robust** if the concealment share among material losses is at least 0.5 in every arm that has 100 or more material losses.

## Deviation log

- 28 November 2026, after the run (interpretation note; no analysis changed): the second condition of the reliable-AI paradox criterion was mis-specified.
  - **Intent:** to rule out that concealment falls with ε0 merely because losses change.
  - **Problem:** a less negative median ΔE (smaller losses) works *against* a fall in concealment, so the condition tests the wrong direction.
  - **Treatment:** the criterion is reported by its letter (not met) together with this note.

File paths and the title line were updated when the code was placed in this repository; the rules and the deviation log are unchanged.
