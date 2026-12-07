"""The unchanged main-experiment continuous score."""


def compute_hallucination_score(nohall_probs, hall_probs):
    binary = float(nohall_probs.get("Hallucination", 0.0))
    non_nohall = 1.0 - float(hall_probs.get("NoHall", 0.0))
    return max(0.0, min(1.0, binary * non_nohall))
