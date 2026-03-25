"""Tests for evaluation metrics."""


from incoder.metrics import (
    archxbench_score,
    average_speedup,
    fast_p,
    fix_rate,
    pass_at_k,
    syn_at_k,
    veriscope_score,
    volumetric_iou,
)


class TestVeriScope:
    def test_compile_fail(self):
        assert veriscope_score(False, False) == 0

    def test_test_fail(self):
        assert veriscope_score(True, False) == 50

    def test_pass(self):
        assert veriscope_score(True, True) == 100


class TestSynAtK:
    def test_all_correct(self):
        assert syn_at_k([True, True, True]) == 1.0

    def test_none_correct(self):
        assert syn_at_k([False, False]) == 0.0

    def test_partial(self):
        assert syn_at_k([True, False, True]) == 2 / 3

    def test_with_k(self):
        assert syn_at_k([True, False, True, True], k=2) == 0.5

    def test_empty(self):
        assert syn_at_k([]) == 0.0


class TestPassAtK:
    def test_all_correct(self):
        assert pass_at_k(5, 5, 1) == 1.0

    def test_none_correct(self):
        assert pass_at_k(5, 0, 1) == 0.0

    def test_known_value(self):
        # pass@1 with 10 samples, 3 correct
        result = pass_at_k(10, 3, 1)
        assert 0.0 < result < 1.0


class TestFastP:
    def test_all_fast(self):
        assert fast_p([True, True], [2.0, 1.5], p=1.0) == 1.0

    def test_none_correct(self):
        assert fast_p([False, False], [2.0, 1.5]) == 0.0

    def test_mixed(self):
        assert fast_p([True, True, False], [0.5, 1.5, 2.0], p=1.0) == 1 / 3

    def test_empty(self):
        assert fast_p([], []) == 0.0


class TestFixRate:
    def test_all_fixed(self):
        assert fix_rate([True, True]) == 1.0

    def test_none_fixed(self):
        assert fix_rate([False, False]) == 0.0


class TestIoU:
    def test_perfect(self):
        assert volumetric_iou(10, 10, 10) == 1.0

    def test_no_overlap(self):
        assert volumetric_iou(10, 10, 0) == 0.0

    def test_partial(self):
        iou = volumetric_iou(10, 10, 5)
        assert abs(iou - 5 / 15) < 1e-6


class TestSpeedup:
    def test_basic(self):
        assert average_speedup([2.0, 3.0]) == 2.5

    def test_empty(self):
        assert average_speedup([]) == 0.0


class TestArchXBench:
    def test_format(self):
        n, t = archxbench_score(3, 5, 75.0)
        assert n == 3
        assert t == 75.0
