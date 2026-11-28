import subprocess
import sys

STEPS = [
    "simulations.baseline",
    "simulations.knockouts",
    "simulations.threshold_sweep",
    "simulations.e1_divergence",
    "simulations.e2_practice_dose",
    "simulations.e3_shock",
    "simulations.e4_mechanisms",
    "simulations.e4a_threshold",
    "simulations.robustness_priors",
    "simulations.robustness_objectives",
    "simulations.to_csv",
    "simulations.additional_sensitivity",
    "simulations.practical_contribution",
    "simulations.component_calibration",
    "simulations.e5_concealment",
    "simulations.e6_detection_delay",
    "simulations.e7_e8_regime_tutor",
]

if __name__ == "__main__":
    only = sys.argv[1:]
    for step in STEPS:
        if only and step.split(".")[-1] not in only:
            continue
        print(step, flush=True)
        subprocess.run([sys.executable, "-m", step], check=True)
