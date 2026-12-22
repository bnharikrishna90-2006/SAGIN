"""Three-term and four-term risk fusion with hard security rejection bypass (Eq. 17-19)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from cisha_sagin.models import ResponseZone


def _validate_nonneg_unit_sum(weights: Dict[str, float]) -> None:
    if any(w < 0.0 for w in weights.values()):
        raise ValueError(f"Risk weights must be non-negative: {weights}")
    total = sum(weights.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Risk weights must sum to 1.0, got {total:.6f}")


def three_term_risk(
    p: float,
    a: float,
    b: float,
    wp: float = 0.5,
    wa: float = 0.3,
    wb: float = 0.2,
) -> float:
    """Eq. 17: R_i(t) = w_p * p_i + w_a * a_i + w_b * b_i."""
    _validate_nonneg_unit_sum({"wp": wp, "wa": wa, "wb": wb})
    return float(wp * p + wa * a + wb * b)


def four_term_risk(
    p: float,
    s: float,
    e: float,
    f: float,
    wc: float = 0.4,
    wa: float = 0.3,
    we: float = 0.2,
    wf: float = 0.1,
) -> float:
    """Eq. 18: R_i = clip_[0,1](w_c * p_i + w_a * s_i + w_e * e_i + w_f * f_i)."""
    _validate_nonneg_unit_sum({"wc": wc, "wa": wa, "we": we, "wf": wf})
    raw = wc * p + wa * s + we * e + wf * f
    return float(min(1.0, max(0.0, raw)))


def classify_response_zone(
    risk: float,
    tau_low: float = 0.35,
    tau_high: float = 0.65,
    mac_verified: bool = True,
) -> ResponseZone:
    """Eq. 19 response policy with deterministic hard-reject bypass for failed MAC/auth."""
    if not mac_verified:
        return ResponseZone.HARD_REJECT
    if risk >= tau_high:
        return ResponseZone.CONTAINMENT_ASSESSMENT
    if risk >= tau_low:
        return ResponseZone.ENHANCED_MONITORING
    return ResponseZone.NORMAL_MONITORING


@dataclass
class RiskAssessment:
    """Explainable risk score breakdown and response zone."""

    score: float
    zone: ResponseZone
    mode: str
    components: Dict[str, float]
    hard_reject: bool
    explanation: str


class RiskFusionEngine:
    """Combines ML predictions, anomaly score, security evidence, and telemetry freshness."""

    def __init__(
        self,
        mode: str = "four_term",
        tau_low: float = 0.35,
        tau_high: float = 0.65,
        three_weights: Dict[str, float] | None = None,
        four_weights: Dict[str, float] | None = None,
    ) -> None:
        if mode not in ("three_term", "four_term"):
            raise ValueError(f"Unsupported risk mode: {mode}")
        if not (0.0 <= tau_low < tau_high <= 1.0):
            raise ValueError("Thresholds must satisfy 0 <= tau_low < tau_high <= 1.")
        self.mode = mode
        self.tau_low = tau_low
        self.tau_high = tau_high
        self.three_weights = three_weights or {"wp": 0.5, "wa": 0.3, "wb": 0.2}
        self.four_weights = four_weights or {"wc": 0.4, "wa": 0.3, "we": 0.2, "wf": 0.1}
        _validate_nonneg_unit_sum(self.three_weights)
        _validate_nonneg_unit_sum(self.four_weights)

    def assess(
        self,
        prob_attack: float,
        anomaly_score: float,
        behavioral_or_security_risk: float = 0.0,
        staleness_risk: float = 0.0,
        mac_verified: bool = True,
    ) -> RiskAssessment:
        """Compute risk score; failed MAC verification ALWAYS bypasses R (Section V-F)."""
        if not mac_verified:
            return RiskAssessment(
                score=1.0,
                zone=ResponseZone.HARD_REJECT,
                mode=self.mode,
                components={"hard_security_failure": 1.0},
                hard_reject=True,
                explanation="MAC/authentication failed: deterministic hard rejection bypasses R.",
            )

        if self.mode == "three_term":
            w = self.three_weights
            c_p = w["wp"] * prob_attack
            c_a = w["wa"] * anomaly_score
            c_b = w["wb"] * behavioral_or_security_risk
            r = float(c_p + c_a + c_b)
            comps = {"wp_p": round(c_p, 6), "wa_a": round(c_a, 6), "wb_b": round(c_b, 6)}
        else:
            w = self.four_weights
            c_p = w["wc"] * prob_attack
            c_a = w["wa"] * anomaly_score
            c_e = w["we"] * behavioral_or_security_risk
            c_f = w["wf"] * staleness_risk
            r = float(min(1.0, max(0.0, c_p + c_a + c_e + c_f)))
            comps = {
                "wc_p": round(c_p, 6),
                "wa_s": round(c_a, 6),
                "we_e": round(c_e, 6),
                "wf_f": round(c_f, 6),
            }

        zone = classify_response_zone(r, self.tau_low, self.tau_high, mac_verified=True)
        return RiskAssessment(
            score=r,
            zone=zone,
            mode=self.mode,
            components=comps,
            hard_reject=False,
            explanation=f"R={r:.4f} -> {zone.value} (tau_L={self.tau_low}, tau_H={self.tau_high})",
        )
