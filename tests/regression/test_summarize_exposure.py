import pytest

from scripts.benchmarks.summarize_exposure import parse_exposure


def test_canonical_exposure_weighted_by_raw_counts():
    text = "\n".join(
        [
            "[ElasticKV][QualityExposure] "
            "global_base_visible_pairs=10 global_total_visible_pairs=20 "
            "global_base_visible_pair_ratio=0.5",
            "[ElasticKV][QualityExposure] "
            "global_base_visible_pairs=10 global_total_visible_pairs=80 "
            "global_base_visible_pair_ratio=0.125",
        ]
    )
    exposure = parse_exposure(text)
    assert exposure["canonical_base_exposure_pct"] == 20
    assert exposure["base_ratio"] == 0.2
    assert exposure["base_visible_pairs"] == 20
    assert exposure["total_visible_pairs"] == 100
    for invalid in (
        "base_ratio=0.2",
        "[ElasticKV][QualityExposure] base_visible_pairs=10 total_visible_pairs=100",
        "[ElasticKV][QualityExposure] "
        "global_base_visible_pairs=1 global_total_visible_pairs=0",
        "[ElasticKV][QualityExposure] "
        "global_base_visible_pairs=0 global_total_visible_pairs=0",
    ):
        with pytest.raises(ValueError):
            parse_exposure(invalid)


def test_zero_exposure_is_distinct_from_missing_measurement():
    line = (
        "[ElasticKV][QualityExposure] "
        "global_base_visible_pairs=0 global_total_visible_pairs=100"
    )
    assert parse_exposure(line)["base_ratio"] == 0
    with pytest.raises(ValueError):
        parse_exposure(line + ".5")


def test_zero_tail_does_not_hide_earlier_base_exposure():
    log = (
        "[ElasticKV][QualityExposure] global_base_visible_pairs=1 "
        "global_total_visible_pairs=3000000 global_base_visible_pair_ratio=0.000000\n"
        "[ElasticKV][QualityExposure] global_base_visible_pairs=0 "
        "global_total_visible_pairs=2 global_base_visible_pair_ratio=0.000000"
    )
    exposure = parse_exposure(log)
    assert exposure["summary_count"] == 2
    assert exposure["base_visible_pairs"] == 1
    assert exposure["base_ratio"] == 1 / 3000002
