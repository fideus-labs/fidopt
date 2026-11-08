"""The statistics a decision rests on, on simulated cases: `python tests/test_stats.py` or pytest."""
import numpy as np

from fidopt import stats


def cases(values: np.ndarray) -> dict[str, float]:
    return {f"c{i}": float(v) for i, v in enumerate(values)}


def label(dice: np.ndarray, sdlogj: np.ndarray | None = None, dataset: str = "d") -> dict:
    return {dataset: {"dice": cases(dice), **({"sdlogj": cases(sdlogj)} if sdlogj is not None else {})}}


MAIN = {"d": "dice"}
UNITS = {"d": {"dice": 0.005}}


def rng() -> np.random.Generator:
    return np.random.default_rng(7)


def test_a_run_against_itself_wins_nothing():
    noise = np.random.default_rng(1)
    wins = 0
    for _ in range(200):
        base = noise.normal(0.75, 0.05, 20)
        a, b = base + noise.normal(0, 0.002, 20), base + noise.normal(0, 0.002, 20)
        wins += stats.compared(label(a), label(b), MAIN, UNITS, rng())["main"]["p_better"] >= 0.95
    assert wins <= 2, wins


def test_a_true_gain_beyond_the_threshold_wins_and_a_gain_within_it_does_not():
    noise = np.random.default_rng(2)
    base = noise.normal(0.75, 0.05, 20)
    moved = base + noise.normal(0, 0.002, 20)
    better = stats.compared(label(moved + 0.02), label(base), MAIN, UNITS, rng())["main"]
    within = stats.compared(label(moved + 0.002), label(base), MAIN, UNITS, rng())["main"]
    assert better["p_better"] >= 0.95 and better["p_worse"] < 0.05 and better["gain"] > 1
    assert within["p_better"] < 0.95


def test_one_catastrophic_case_blocks_a_win():
    noise = np.random.default_rng(3)
    base = noise.normal(0.75, 0.05, 10)
    candidate = base + 0.02
    candidate[3] = 0.1
    assert stats.compared(label(candidate), label(base), MAIN, UNITS, rng())["main"]["p_better"] < 0.95


def test_a_secondary_measure_is_read_against_its_own_margin_and_its_sense():
    noise = np.random.default_rng(4)
    dice, sdlogj = noise.normal(0.75, 0.05, 20), noise.normal(0.08, 0.005, 20)
    units = {"d": {"dice": 0.005, "sdlogj": 0.008}}
    worse = stats.compared(label(dice + 0.02, sdlogj + 0.03), label(dice, sdlogj), MAIN, units, rng())
    assert worse["main"]["p_better"] >= 0.95 and worse["secondary"]["sdlogj"]["p_inferior"] >= 0.95  # lower is better
    smoother = stats.compared(label(dice + 0.02, sdlogj - 0.01), label(dice, sdlogj), MAIN, units, rng())
    assert smoother["secondary"]["sdlogj"]["p_inferior"] < 0.05


def test_datasets_weigh_the_same_and_too_few_cases_take_no_part():
    noise = np.random.default_rng(5)
    a = {"d": label(noise.normal(0.8, 0.01, 30), dataset="d")["d"], "e": label(noise.normal(0.7, 0.01, 2), dataset="e")["e"]}
    b = {"d": label(np.array(list(a["d"]["dice"].values())) - 0.02, dataset="d")["d"],
         "e": label(np.array(list(a["e"]["dice"].values())) + 0.3, dataset="e")["e"]}
    out = stats.compared(a, b, {"d": "dice", "e": "dice"}, {"d": {"dice": 0.005}, "e": {"dice": 0.005}}, rng())
    assert out["skipped"] == ["e"] and list(out["datasets"]) == ["d"] and out["main"]["p_better"] >= 0.95


def test_the_best_of_many_noisy_labels_is_corrected_down():
    noise = np.random.default_rng(6)
    base = noise.normal(0.75, 0.05, 20)
    by_label = {"base": label(base), **{f"l{i}": label(base + noise.normal(0, 0.01, 20)) for i in range(12)}}
    bbc = stats.optimism(by_label, "base", MAIN, {"d": 0.005}, rng())
    assert bbc["observed"] > 0 and bbc["corrected"] < bbc["observed"] and bbc["optimism"] > 0


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name, flush=True)
