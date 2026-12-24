"""Exact toy model of contact preservation in loco-manipulation.

Inspired only by the abstract of arXiv:2612.37691 (Keep-In-Touch).
This module does NOT reproduce the authors' system or numbers.  It defines
a small finite model in which every quantity is a fractions.Fraction:

* A hand's placement error ``e`` (integer grid cells) relative to the
  demonstrated grasp point is ``bias + noise``.  Bias is the systematic
  shift left by 3D reconstruction / retargeting; noise is per-episode.
* **Delivery** succeeds when every hand lands within the capture radius
  ``DELIVERY_RADIUS`` (the object can still be scooped up).
* **Grasp fidelity** requires every hand on the exact demonstrated cell
  (``e == 0``).  Delivery is therefore a strictly weaker metric, and the
  gap between the two is the concealment this lab measures.
* Frame-level proximity criteria (``|e| <= 1``) are marginals over
  hand-frames; a grasp is a joint event over the critical hand-frames.

Standard library only.
"""

from fractions import Fraction
from math import comb

F = Fraction

DELIVERY_RADIUS = 2
PROXIMITY_RADIUS = 1


# --------------------------------------------------------------------------
# Error distribution
# --------------------------------------------------------------------------

def noise_dist(q=F(1, 8), r=F(0)):
    """Symmetric placement noise on {-2..2}: P(+-1)=q each, P(+-2)=r each."""
    if q < 0 or r < 0 or 2 * q + 2 * r > 1:
        raise ValueError("invalid noise masses")
    d = {0: 1 - 2 * q - 2 * r, 1: q, -1: q, 2: r, -2: r}
    return {e: p for e, p in d.items() if p > 0}


def error_dist(bias=F(0), q=F(1, 8), r=F(0)):
    """Error distribution for a (possibly fractional) systematic bias.

    A fractional bias is the mixture of its neighbouring integer biases,
    i.e. the bias itself is uncertain between the two adjacent cells.
    """
    bias = F(bias)
    lo = bias.numerator // bias.denominator  # floor
    frac = bias - lo
    out = {}
    for b, w in ((lo, 1 - frac), (lo + 1, frac)):
        if w == 0:
            continue
        for e, p in noise_dist(q, r).items():
            out[e + b] = out.get(e + b, F(0)) + w * p
    return out


def prob(dist, pred):
    return sum((p for e, p in dist.items() if pred(e)), F(0))


def hand_probs(bias=F(0), q=F(1, 8), r=F(0)):
    """Per-hand (proximity pass, delivery, exact grasp) probabilities."""
    d = error_dist(bias, q, r)
    return (
        prob(d, lambda e: abs(e) <= PROXIMITY_RADIUS),
        prob(d, lambda e: abs(e) <= DELIVERY_RADIUS),
        prob(d, lambda e: e == 0),
    )


def episode_probs(bias=F(0), q=F(1, 8), r=F(0), hands=2):
    """(proximity per hand-frame, delivery, grasp, grasp | delivery).

    Hands are independent given the bias.
    """
    prox, dele, grasp = hand_probs(bias, q, r)
    delivery = dele ** hands
    grasp_all = grasp ** hands
    cond = grasp_all / delivery if delivery else F(0)
    return prox, delivery, grasp_all, cond


# --------------------------------------------------------------------------
# Frame criteria vs joint grasp (dilution + conjunction)
# --------------------------------------------------------------------------

def critical_pass_from_overall(overall, critical_fraction, noncritical_pass=F(1)):
    """Invert overall = (1-f)*noncritical + f*critical for the critical rate."""
    f = F(critical_fraction)
    if not 0 < f <= 1:
        raise ValueError("critical fraction in (0, 1]")
    return (F(overall) - (1 - f) * F(noncritical_pass)) / f


def joint_pass(per_frame, critical_frames):
    """Probability every critical hand-frame passes (independent frames)."""
    return F(per_frame) ** critical_frames


# --------------------------------------------------------------------------
# Contact timing shift
# --------------------------------------------------------------------------

def contact_overlap(window, shift):
    """Overlap fraction of a contact window of length ``window`` shifted
    by ``shift`` frames against the reference window."""
    if window <= 0:
        raise ValueError("window > 0")
    return F(max(0, window - abs(shift)), window)


def timing_outcome(window, shift, fidelity_threshold=F(3, 4)):
    """(delivery, fidelity) for a shifted contact schedule.

    Delivery only needs the shifted contact to still touch the object
    window at all (overlap >= 1 frame); fidelity needs the overlap
    fraction to reach ``fidelity_threshold``.
    """
    ov = contact_overlap(window, shift)
    return ov > 0, ov >= fidelity_threshold


# --------------------------------------------------------------------------
# Rediscovery search: when x where
# --------------------------------------------------------------------------

def expected_search(candidates):
    """Expected episodes to hit one target cell searching uniformly with
    replacement among ``candidates`` cells (geometric mean)."""
    if candidates <= 0:
        raise ValueError("candidates > 0")
    return F(candidates)


def found_within(candidates, budget):
    """P(target found within ``budget`` uniform guesses with replacement)."""
    if candidates <= 0 or budget < 0:
        raise ValueError("candidates > 0, budget >= 0")
    return 1 - F(candidates - 1, candidates) ** budget


def search_spaces(when_slots, where_cells):
    """Candidate counts under no / partial / full contact supervision.

    Contact supervision factorises: knowing *when* contact happens leaves
    the *where* search, knowing *where* leaves the *when* search, knowing
    both leaves a single cell.
    """
    return {
        "none": when_slots * where_cells,
        "when_only": where_cells,
        "where_only": when_slots,
        "both": 1,
    }


# --------------------------------------------------------------------------
# Error composition across pipeline stages
# --------------------------------------------------------------------------

def composed_grasp(bias_recon, bias_retarget, q=F(1, 8), r=F(0), hands=2,
                   correct_recon=False, correct_retarget=False):
    """Grasp probability when stage biases add; contact-guided correction
    can remove a stage's bias but never the per-episode noise floor."""
    b = (0 if correct_recon else bias_recon) + \
        (0 if correct_retarget else bias_retarget)
    return episode_probs(F(b), q, r, hands)[2]


# --------------------------------------------------------------------------
# Two objects: shared vs independent reconstruction bias
# --------------------------------------------------------------------------

def two_object_probs(bias_dist, q=F(1, 8), r=F(0), shared=True):
    """(delivery both, grasp both, grasp both | delivery both,
    neither grasped) for two one-hand objects.

    ``bias_dist`` maps integer bias -> probability.  Shared: one
    reconstruction bias drives both objects.  Independent: each object
    draws its own.  Marginals are identical either way.
    """
    def pd(b):
        return hand_probs(F(b), q, r)[1]

    def pg(b):
        return hand_probs(F(b), q, r)[2]

    if shared:
        delivery = sum((p * pd(b) ** 2 for b, p in bias_dist.items()), F(0))
        grasp = sum((p * pg(b) ** 2 for b, p in bias_dist.items()), F(0))
        neither = sum((p * (1 - pg(b)) ** 2 for b, p in bias_dist.items()), F(0))
    else:
        md = sum((p * pd(b) for b, p in bias_dist.items()), F(0))
        mg = sum((p * pg(b) for b, p in bias_dist.items()), F(0))
        delivery, grasp, neither = md ** 2, mg ** 2, (1 - mg) ** 2
    cond = grasp / delivery if delivery else F(0)
    return delivery, grasp, cond, neither


# --------------------------------------------------------------------------
# Closed-loop correction during approach (exact DP)
# --------------------------------------------------------------------------

def approach_dp(steps, feedback=F(1), q=F(1, 4), start_range=3, clamp=4):
    """Distribution of final offset after ``steps`` approach steps.

    Start offset is uniform on [-start_range, start_range].  Each step the
    hand drifts by -1/0/+1 with probabilities q, 1-2q, q.  With contact
    feedback the controller knows the sign of the offset and steps one
    cell toward zero; ``feedback`` is the probability that sign signal is
    available/correct on a given step (otherwise it holds position).
    feedback=0 is the open-loop (blind) policy.
    """
    feedback = F(feedback)
    states = {e: F(1, 2 * start_range + 1)
              for e in range(-start_range, start_range + 1)}
    drift = ((-1, q), (0, 1 - 2 * q), (1, q))
    for _ in range(steps):
        new = {}
        for e, p in states.items():
            toward = -1 if e > 0 else (1 if e < 0 else 0)
            for action, pa in ((toward, feedback), (0, 1 - feedback)):
                if pa == 0:
                    continue
                for dn, qn in drift:
                    ne = max(-clamp, min(clamp, e + action + dn))
                    new[ne] = new.get(ne, F(0)) + p * pa * qn
        states = new
    return states


def approach_probs(steps, feedback=F(1), **kw):
    """(proximity, delivery, grasp) after the approach DP."""
    s = approach_dp(steps, feedback, **kw)
    return (
        prob(s, lambda e: abs(e) <= PROXIMITY_RADIUS),
        prob(s, lambda e: abs(e) <= DELIVERY_RADIUS),
        prob(s, lambda e: e == 0),
    )


# --------------------------------------------------------------------------
# Proximity-criterion threshold (ROC) and evaluation power
# --------------------------------------------------------------------------

def criterion_stats(bias, tol, q=F(1, 8), r=F(0)):
    """For a pass criterion |e| <= tol on one hand:
    (pass rate, P(exact grasp | pass), P(pass | not exact grasp))."""
    d = error_dist(bias, q, r)
    passed = prob(d, lambda e: abs(e) <= tol)
    exact = prob(d, lambda e: e == 0)
    precision = exact / passed if passed else F(0)
    false_accept = (passed - exact) / (1 - exact) if exact < 1 else F(0)
    return passed, precision, false_accept


def binomial_pmf(n, p):
    p = F(p)
    return [F(comb(n, k)) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)]


def estimate_within(n, p, eps):
    """Exact P(|phat - p| <= eps) for n Bernoulli(p) trials."""
    p, eps = F(p), F(eps)
    return sum((pmf for k, pmf in enumerate(binomial_pmf(n, p))
                if abs(F(k, n) - p) <= eps), F(0))


def distinguish_power(n, p_alt, threshold):
    """Exact P(phat > threshold) under p_alt: power of a one-sided test
    that rejects when the observed rate exceeds ``threshold``.  When the
    two systems share the same rate (delivery), power equals size."""
    return sum((pmf for k, pmf in enumerate(binomial_pmf(n, p_alt))
                if F(k, n) > F(threshold)), F(0))
