from collections import Counter

from veritas.metrics import count_prf, counting_accuracy, evaluate_scene, mape


def test_counting_accuracy_perfect_and_floored():
    assert counting_accuracy(50, 50) == 1.0
    assert counting_accuracy(45, 50) == 0.9
    # a 3x over-count must not report a negative accuracy in a results table
    assert counting_accuracy(150, 50) == 0.0


def test_counting_accuracy_empty_scene():
    assert counting_accuracy(0, 0) == 1.0
    assert counting_accuracy(3, 0) == 0.0


def test_mape():
    assert mape(45, 50) == 10.0
    assert mape(0, 0) == 0.0


def test_count_prf_under_and_over_counting():
    pred = Counter({"car": 8, "truck": 5})
    truth = Counter({"car": 10, "truck": 4})
    out = count_prf(pred, truth)
    # under-count: perfect precision, lossy recall
    assert out["car"]["precision"] == 1.0
    assert out["car"]["recall"] == 0.8
    # over-count: perfect recall, lossy precision
    assert out["truck"]["recall"] == 1.0
    assert out["truck"]["precision"] == 0.8


def test_count_prf_covers_classes_missing_from_one_side():
    out = count_prf(Counter({"bus": 2}), Counter({"car": 1}))
    assert out["bus"]["recall"] == 0.0
    assert out["car"]["precision"] == 0.0


def test_evaluate_scene_shape():
    report = evaluate_scene(
        {"total": 18, "per_class": {"car": 15, "truck": 3}}, 20, {"car": 17, "truck": 3}
    )
    assert report["abs_error"] == 2
    assert report["counting_accuracy"] == 0.9
    assert report["per_class"]["truck"]["f1"] == 1.0
