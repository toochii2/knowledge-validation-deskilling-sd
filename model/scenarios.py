from .levers import Levers

SCENARIOS = {
    "A_weak": Levers(coverage=None, depth="light", routing=False, provenance=False,
                     feedback=0.5, update="base", preserve=0.0),
    "B_strict": Levers(coverage=1.0, depth="deep", routing=False, provenance=False,
                       feedback=0.5, update="base", preserve=0.0),
    "C_risk": Levers(coverage=1.0, depth="deep", routing=True, provenance=False,
                     feedback=0.5, update="base", preserve=0.0),
    "D_adaptive": Levers(coverage=1.0, depth="deep", routing=True, provenance=True,
                         feedback=1.0, update="monitored", preserve=0.0),
    "E_adaptive_expertise": Levers(coverage=1.0, depth="deep", routing=True, provenance=True,
                                   feedback=1.0, update="monitored", preserve=None),
}
LABEL = {"A_weak": "A Weak", "B_strict": "B Strict", "C_risk": "C Risk-based",
         "D_adaptive": "D Adaptive", "E_adaptive_expertise": "E Adaptive + practice"}

FACTORS = {
    "routing": ("routing", False, True),
    "provenance": ("provenance", False, True),
    "feedback": ("feedback", 0.5, 1.0),
    "update": ("update", "base", "monitored"),
    "preserve": ("preserve", 0.0, None),
}
