import unittest
from fractions import Fraction as F
from itertools import product

from keepintouch.core import (
    approach_dp, approach_probs, binomial_pmf, composed_grasp, contact_overlap,
    critical_pass_from_overall, criterion_stats, episode_probs, error_dist,
    estimate_within, expected_search, found_within, hand_probs, joint_pass,
    noise_dist, prob, search_spaces, timing_outcome, two_object_probs,
    distinguish_power,
)


class TestDistributions(unittest.TestCase):
    def test_noise_sums_to_one(self):
        for q, r in [(F(1, 8), F(0)), (F(1, 4), F(1, 16)), (F(0), F(0))]:
            self.assertEqual(sum(noise_dist(q, r).values()), 1)

    def test_fractional_bias_is_mixture(self):
        d = error_dist(F(1, 2))
        lo, hi = error_dist(F(0)), error_dist(F(1))
        for e in set(d) | set(lo) | set(hi):
            self.assertEqual(d.get(e, F(0)),
                             (lo.get(e, F(0)) + hi.get(e, F(0))) / 2)

    def test_episode_bruteforce(self):
        # Enumerate both hands' errors directly.
        d = error_dist(F(1))
        dele = grasp = F(0)
        for (e1, p1), (e2, p2) in product(d.items(), repeat=2):
            if abs(e1) <= 2 and abs(e2) <= 2:
                dele += p1 * p2
            if e1 == 0 and e2 == 0:
                grasp += p1 * p2
        prox, delivery, grasp_all, cond = episode_probs(F(1))
        self.assertEqual((delivery, grasp_all), (dele, grasp))
        self.assertEqual(cond, grasp / dele)
        self.assertEqual(prox, F(7, 8))

    def test_concealment_headline(self):
        # bias 1: delivery still certain, grasp collapses.
        _, dele, grasp, _ = episode_probs(F(1))
        self.assertEqual(dele, 1)
        self.assertEqual(grasp, F(1, 64))
        _, dele0, grasp0, _ = episode_probs(F(0))
        self.assertEqual((dele0, grasp0), (1, F(9, 16)))

    def test_grasp_never_exceeds_delivery(self):
        for b in [F(i, 2) for i in range(-6, 7)]:
            _, dele, grasp, cond = episode_probs(b, q=F(1, 4), r=F(1, 16))
            self.assertLessEqual(grasp, dele)
            self.assertLessEqual(cond, 1)


class TestFrameCriteria(unittest.TestCase):
    def test_joint_pass(self):
        self.assertEqual(joint_pass(F(99, 100), 64), F(99, 100) ** 64)
        self.assertLess(joint_pass(F(99, 100), 64), F(53, 100))

    def test_dilution_inversion(self):
        crit = critical_pass_from_overall(F(99, 100), F(1, 10))
        self.assertEqual(crit, F(9, 10))
        # round trip
        self.assertEqual(F(9, 10) * F(1, 10) + F(9, 10), F(99, 100))

    def test_dilution_can_go_negative(self):
        # overall 99% with 1% critical frames is compatible with 0% critical.
        self.assertEqual(critical_pass_from_overall(F(99, 100), F(1, 100)), 0)


class TestTiming(unittest.TestCase):
    def test_overlap(self):
        self.assertEqual(contact_overlap(6, 0), 1)
        self.assertEqual(contact_overlap(6, 3), F(1, 2))
        self.assertEqual(contact_overlap(6, -3), F(1, 2))
        self.assertEqual(contact_overlap(6, 9), 0)

    def test_delivery_outlives_fidelity(self):
        for L in (4, 6, 8):
            fid_shifts = [s for s in range(12) if timing_outcome(L, s)[1]]
            del_shifts = [s for s in range(12) if timing_outcome(L, s)[0]]
            self.assertEqual(max(fid_shifts), L // 4)
            self.assertEqual(max(del_shifts), L - 1)


class TestSearch(unittest.TestCase):
    def test_factorisation(self):
        sp = search_spaces(16, 25)
        self.assertEqual(sp, {"none": 400, "when_only": 25,
                              "where_only": 16, "both": 1})
        self.assertEqual(sp["none"], sp["when_only"] * sp["where_only"])

    def test_found_within_bruteforce_small(self):
        # 3 cells, 2 guesses: enumerate guess pairs.
        hits = sum(1 for g in product(range(3), repeat=2) if 0 in g)
        self.assertEqual(found_within(3, 2), F(hits, 9))

    def test_expected_search(self):
        self.assertEqual(expected_search(400), 400)
        self.assertGreater(found_within(25, 50), found_within(400, 50))


class TestComposition(unittest.TestCase):
    def test_biases_cancel_or_compound(self):
        self.assertEqual(composed_grasp(1, -1), composed_grasp(0, 0))
        self.assertEqual(composed_grasp(1, 1), 0)
        self.assertEqual(composed_grasp(1, 0), F(1, 64))

    def test_correction_floor_is_noise(self):
        floor = composed_grasp(0, 0)
        self.assertEqual(
            composed_grasp(1, 1, correct_recon=True, correct_retarget=True),
            floor)
        self.assertLess(composed_grasp(1, 1, correct_recon=True), floor)
        self.assertLess(composed_grasp(0, 0, q=F(1, 4), r=F(1, 16)), floor)


class TestTwoObjects(unittest.TestCase):
    def test_shared_vs_independent_bruteforce(self):
        bias_dist = {-1: F(1, 4), 0: F(1, 2), 1: F(1, 4)}
        # brute force shared: one bias, two noises
        grasp = F(0)
        for b, pb in bias_dist.items():
            d = error_dist(F(b))
            for (e1, p1), (e2, p2) in product(d.items(), repeat=2):
                if e1 == 0 and e2 == 0:
                    grasp += pb * p1 * p2
        dele_s, grasp_s, cond_s, neither_s = two_object_probs(bias_dist, shared=True)
        self.assertEqual(grasp_s, grasp)
        dele_i, grasp_i, cond_i, neither_i = two_object_probs(bias_dist, shared=False)
        # same marginals, delivery concealed in both, correlation polarises
        self.assertEqual(dele_s, dele_i)
        self.assertEqual(dele_s, 1)
        self.assertGreater(grasp_s, grasp_i)
        self.assertGreater(neither_s, neither_i)


class TestApproachDP(unittest.TestCase):
    def test_mass_conserved(self):
        for fb in (F(0), F(1, 2), F(1)):
            self.assertEqual(sum(approach_dp(6, fb).values()), 1)

    def test_feedback_helps_grasp_more_than_delivery(self):
        blind = approach_probs(5, F(0))
        fed = approach_probs(5, F(1))
        self.assertGreater(fed[2], 3 * blind[2])       # grasp >3x
        self.assertGreater(fed[1], blind[1])            # delivery also up
        self.assertLess(blind[1] - blind[2], 1)         # gap exists blind
        self.assertLess(fed[1] - fed[2], blind[1] - blind[2])

    def test_blind_grasp_flat_delivery_decays(self):
        g1 = approach_probs(1, F(0))[2]
        g8 = approach_probs(8, F(0))[2]
        d1 = approach_probs(1, F(0))[1]
        d8 = approach_probs(8, F(0))[1]
        self.assertLess(abs(g8 - g1), F(1, 50))
        self.assertLess(d8, d1)

    def test_feedback_saturates_below_one(self):
        # drift noise caps exact-cell grasp at 1/2 in this DP
        self.assertLessEqual(approach_probs(12, F(1))[2], F(1, 2))
        self.assertGreater(approach_probs(12, F(1))[2], F(49, 100))


class TestCriterionAndPower(unittest.TestCase):
    def test_criterion_precision(self):
        passed, precision, fa = criterion_stats(F(1), 1)
        self.assertEqual(passed, F(7, 8))
        self.assertEqual(precision, F(1, 7))
        self.assertEqual(fa, F(6, 7))
        passed0, precision0, fa0 = criterion_stats(F(1), 0)
        self.assertEqual((precision0, fa0), (1, 0))

    def test_binomial_sums_to_one(self):
        self.assertEqual(sum(binomial_pmf(30, F(2, 5))), 1)

    def test_estimate_within_grows_with_n(self):
        vals = [estimate_within(n, F(1, 2), F(1, 20))
                for n in (20, 100, 400)]
        self.assertEqual(vals, sorted(vals))
        self.assertGreater(vals[-1], F(19, 20))

    def test_identical_delivery_power_is_size(self):
        # Same rate under both systems: rejection prob is whatever the
        # threshold gives; grasp contrast at n=10 already near-certain.
        self.assertGreater(distinguish_power(10, F(9, 10), F(11, 20)),
                           F(99, 100))
        self.assertLess(distinguish_power(10, F(1, 5), F(11, 20)), F(1, 100))


if __name__ == "__main__":
    unittest.main()
