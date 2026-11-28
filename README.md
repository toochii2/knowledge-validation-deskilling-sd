# Knowledge validation and deskilling under generative AI: simulation model and evidence records

Code, inputs, reference outputs and evidence records for

> Alsayegh, A. *When knowledge quality conceals deskilling: Validation capability in generative AI-enabled knowledge management.* Manuscript submitted to *Knowledge Management Research & Practice*.

The model is a system dynamics model of an organisational knowledge base in which generative AI drafts content and experienced staff validate it. It links user trust, reliance on AI, unaided practice, validator expertise, error detection and repository quality under a shared budget of expert hours.

## Contents

| Folder | Contents |
|---|---|
| `model/` | Model structure, parameters, governance levers, scenarios and integrator |
| `simulations/` | One script per experiment, plus the comparison script |
| `data/` | Parameter register (`parameters.csv`) and calibration inputs |
| `results/`, `results_additional/` | Retained reference outputs used to check a rerun |
| `protocols/` | Protocols for experiments E6 to E8, fixed before each was run, with deviation logs |
| `evidence/` | Coded causal claims, causal-link decisions and the author's verification of 150 claims (Supplementary Data S1) |

Full texts of cited publications are not included.

## Running

Python 3.12 or later is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_all.py
python -m simulations.compare
```

`run_all.py` runs every experiment and writes to `output/`. `simulations.compare` checks the regenerated values against the reference outputs with a scaled tolerance of 1e-9. Every Monte Carlo sample uses a fixed seed (20261009).

To run selected steps, name them, for example:

```bash
python run_all.py e5_concealment e6_detection_delay e7_e8_regime_tutor
python -m simulations.compare --allow-missing
```

The full suite took about 20 minutes on a recent laptop.

## Experiments and outputs

| In the article | Script | Output in `output/` |
|---|---|---|
| Baseline behaviour (Fig. 2) | `baseline` | `mc_summary`, `trajectories` |
| E1 divergence, Fig. 3 | `e1_divergence` | `E1_divergence.json` |
| E2 practice dose, Fig. 6 | `e2_practice_dose` | `E2_practice_dose.json` |
| E3 AI-quality shock | `e3_shock` | `E3_shock.json` |
| E4 and E4a mechanisms and admission threshold | `e4_mechanisms`, `e4a_threshold`, `knockouts`, `threshold_sweep` | `E4_*`, `E4a_*` |
| Robustness of the policy comparison | `robustness_priors`, `robustness_objectives` | `ensembles`, `multiobjective` |
| Sensitivity, capacity and calibration analyses | `additional_sensitivity`, `practical_contribution`, `component_calibration` | `additional_sensitivity/`, `practical/`, `calibration/` |
| E5 concealment condition, Table 4 | `e5_concealment` | `kmrp/e5_concealment.json` |
| E6 detection delay, Fig. 5 | `e6_detection_delay` | `kmrp/e6_detection_delay.json` |
| E7 regime map and E8 tutor variant, Fig. 4 | `e7_e8_regime_tutor` | `kmrp/e7_e8_regime_tutor.json` |

The model option `tutor_gamma` (experiment E8) is off by default and does not affect any other result.

## Reproducibility notes

- A complete rerun from this repository (Python 3.12.10, NumPy 2.5.3, SciPy 1.18.1, pandas 2.3.3, the versions in `requirements.txt`) matched all 23 reference files within tolerance.
- An earlier rerun with other library versions differed in ten values of `results/ensembles.csv`, because one of 2,000 runs changed its best scenario at a near-tie. No value reported in the article changes.
- Equations, parameter sources and experimental designs are documented in the article's Supplementary Material (Sections S1 to S7).
- Floating-point results can differ slightly across platforms and library versions.

## Licence

Code: MIT licence (see `LICENSE`). Data, reference outputs and evidence records: Creative Commons Attribution 4.0 International (CC BY 4.0). Quotations in the evidence records are short extracts (at most 40 words) from the cited sources.

## Citation

See `CITATION.cff`.
