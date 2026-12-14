import numpy as np
import pytest



def test_cluster_bootstrap_resamples_whole_clusters():
    from cbb_predictor.evaluate.paired_bootstrap import cluster_bootstrap
    clusters = np.repeat(np.arange(10), 50)
    base = np.full(500, 0.5)
    better = cluster_bootstrap(base, base - 0.01, clusters, n_resamples=500)
    assert better["diff"] == pytest.approx(0.01) and better["lo"] > 0
    # one cluster carries the whole gain: the interval must reach zero, unlike a per-row bootstrap
    lucky = base.copy(); lucky[clusters == 3] -= 0.1
    r = cluster_bootstrap(base, lucky, clusters, n_resamples=2000)
    assert r["diff"] == pytest.approx(0.01) and r["lo"] <= 1e-12
