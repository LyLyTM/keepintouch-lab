"""Benchmark tables for keepintouch-lab.  Run: python3 -m benchmarks.bench"""

from fractions import Fraction as F

from keepintouch.core import (
    approach_probs, composed_grasp, contact_overlap, critical_pass_from_overall,
    criterion_stats, episode_probs, estimate_within, expected_search,
    found_within, joint_pass, search_spaces, timing_outcome, two_object_probs,
    distinguish_power,
)


def pct(x):
    return f"{float(x) * 100:6.2f}%"


def table1():
    print("== 1. Concealment census: bias sweep (2 hands, noise q=1/8) ==")
    print(" bias  prox/frame  delivery   grasp   grasp|delivery   gap")
    for b in [F(0), F(1, 2), F(1), F(3, 2), F(2), F(5, 2)]:
        prox, dele, grasp, cond = episode_probs(b)
        print(f" {float(b):4.1f}  {pct(prox)}  {pct(dele)}  {pct(grasp)}"
              f"      {pct(cond)}     {pct(dele - grasp)}")
    print(" wider noise q=1/4, r=1/16:")
    for b in [F(0), F(1), F(2)]:
        prox, dele, grasp, cond = episode_probs(b, q=F(1, 4), r=F(1, 16))
        print(f" {float(b):4.1f}  {pct(prox)}  {pct(dele)}  {pct(grasp)}"
              f"      {pct(cond)}     {pct(dele - grasp)}")


def table2():
    print("\n== 2. Frame criteria are marginals; grasp is a conjunction ==")
    for K in [1, 2, 4, 8, 16, 32, 64]:
        print(f" per-frame 99%  K={K:2d} critical hand-frames"
              f"  joint {pct(joint_pass(F(99, 100), K))}")
    print(" dilution: overall frame pass 99%, non-critical frames always pass")
    for f in [F(1, 2), F(1, 4), F(1, 10), F(1, 20)]:
        crit = critical_pass_from_overall(F(99, 100), f)
        print(f" critical fraction {str(f):>5}  implied critical pass"
              f" {pct(crit)}  joint K=16 {pct(joint_pass(crit, 16))}"
              f"  K=8 {pct(joint_pass(crit, 8))}")


def table3():
    print("\n== 3. Contact timing shift (window L, fidelity needs overlap>=3/4) ==")
    for L in [4, 6, 8]:
        row = []
        for s in range(0, 9):
            dele, fid = timing_outcome(L, s)
            row.append(f"s={s}:ov={float(contact_overlap(L, s)):.2f}"
                       f"{'D' if dele else '-'}{'F' if fid else '-'}")
        print(f" L={L}  " + "  ".join(row))


def table4():
    print("\n== 4. Rediscovery search: when x where factorisation ==")
    for when, where in [(8, 25), (16, 25), (16, 81)]:
        sp = search_spaces(when, where)
        print(f" when={when} where={where}: " + ", ".join(
            f"{k}={v} cells E={expected_search(v)}"
            f" P(found<=50)={pct(found_within(v, 50))}"
            for k, v in sp.items()))
    print(" budget to reach 90% found, no supervision vs when-only (16x25):")
    for name, cells in [("none", 400), ("when_only", 25), ("where_only", 16)]:
        budget = next(b for b in range(1, 5000)
                      if found_within(cells, b) >= F(9, 10))
        print(f" {name}: {budget} episodes")
    print(" two objects searched sequentially (16x25 each):"
          f" E={2 * expected_search(400)} vs supervised E=2")


def table5():
    print("\n== 5. Stage biases add; correction removes bias, not noise ==")
    print(" grasp (2 hands), rows bias_recon, cols bias_retarget")
    for br in [-1, 0, 1]:
        print(f" recon={br:+d}  " + "  ".join(
            f"retarget={bt:+d}:{pct(composed_grasp(br, bt))}"
            for bt in [-1, 0, 1]))
    print(f" correct recon only (1,1): {pct(composed_grasp(1, 1, correct_recon=True))}"
          f"  correct both: {pct(composed_grasp(1, 1, correct_recon=True, correct_retarget=True))}"
          f"  noise floor at zero bias: {pct(composed_grasp(0, 0))}")
    print(f" wider noise q=1/4 r=1/16 zero-bias floor:"
          f" {pct(composed_grasp(0, 0, q=F(1, 4), r=F(1, 16)))}")


def table6():
    print("\n== 6. Two objects: shared vs independent reconstruction bias ==")
    bias_dist = {-1: F(1, 4), 0: F(1, 2), 1: F(1, 4)}
    for shared in [True, False]:
        dele, grasp, cond, neither = two_object_probs(bias_dist, shared=shared)
        print(f" {'shared     ' if shared else 'independent'}"
              f" delivery-both {pct(dele)}  grasp-both {pct(grasp)}"
              f"  grasp|delivery {pct(cond)}  neither-grasped {pct(neither)}")
    bias_dist2 = {-2: F(1, 4), 0: F(1, 2), 2: F(1, 4)}
    for shared in [True, False]:
        dele, grasp, cond, neither = two_object_probs(bias_dist2, shared=shared)
        print(f" bias+-2 {'shared     ' if shared else 'independent'}"
              f" delivery-both {pct(dele)}  grasp-both {pct(grasp)}"
              f"  grasp|delivery {pct(cond)}  neither-grasped {pct(neither)}")


def table7():
    print("\n== 7. Approach DP: contact feedback vs blind (drift q=1/4) ==")
    for steps in [1, 2, 3, 5, 8, 12]:
        cells = []
        for fb in [F(0), F(1, 2), F(9, 10), F(1)]:
            prox, dele, grasp = approach_probs(steps, fb)
            cells.append(f"fb={float(fb):.1f}: grasp {pct(grasp)}"
                         f" delivery {pct(dele)}")
        print(f" steps={steps:2d}  " + " | ".join(cells))


def table8():
    print("\n== 8. Criterion threshold ROC + evaluation power ==")
    for bias in [F(0), F(1)]:
        for tol in [0, 1, 2, 3]:
            passed, precision, fa = criterion_stats(bias, tol)
            print(f" bias={float(bias):.0f} tol={tol}  pass {pct(passed)}"
                  f"  P(exact|pass) {pct(precision)}"
                  f"  P(pass|not exact) {pct(fa)}")
    print(" exact binomial: P(|phat-p|<=5pts) for grasp rate p=1/2")
    for n in [20, 50, 100, 200, 400]:
        print(f" n={n:3d}  {pct(estimate_within(n, F(1, 2), F(1, 20)))}")
    print(" distinguish grasp 9/10 vs 1/5 (threshold 11/20) vs delivery"
          " identical 49/50 both (threshold 49/50): power = size")
    for n in [10, 20, 50]:
        print(f" n={n:2d}  grasp power {pct(distinguish_power(n, F(9, 10), F(11, 20)))}"
              f"  delivery power {pct(distinguish_power(n, F(49, 50), F(49, 50)))}")


if __name__ == "__main__":
    table1(); table2(); table3(); table4()
    table5(); table6(); table7(); table8()
