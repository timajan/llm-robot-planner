import numpy as np
import pandas as pd

from analyze import cluster_bootstrap_ci, holm, paired_task_tests


def test_holm_matches_manual_example():
    # p = [0.01, 0.04, 0.03] -> sorted 0.01*3, 0.03*2, 0.04*1 with monotonicity
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]


def test_bootstrap_ci_contains_mean_and_is_degenerate_for_constant():
    x = np.array([0.0, 1.0] * 50)
    lo, hi = cluster_bootstrap_ci(x)
    assert lo < 0.5 < hi
    assert cluster_bootstrap_ci(np.ones(10)) == (1.0, 1.0)


def test_paired_task_tests_counts_tasks_not_episodes():
    rows = []
    for t in range(10):
        for c in range(3):  # three phrasings of one task form one cluster
            rows.append({"model": "m", "agent": "A", "task_id": t, "success": False})
            rows.append({"model": "m", "agent": "B", "task_id": t, "success": t < 8})
    res = paired_task_tests(pd.DataFrame(rows), [("A", "B")]).iloc[0]
    assert res["tasks"] == 10 and res["tasks_b_better"] == 8 and res["tasks_a_better"] == 0
    assert abs(res["mean_diff"] - 0.8) < 1e-9
