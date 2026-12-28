import pytest

from hmmcma import (
    BCPA,
    BCPAHMM,
    HMM,
    CriterionAnnotator,
    CriterionConfig,
    SegmentationBuilder,
    SegmentationRule,
)


def test_segmentation_builder_selects_data_driven_methods_and_states():
    hmm = SegmentationBuilder().hmm(states=2, features=("speed",)).build()
    bcpa = SegmentationBuilder().bcpa(states=4, penalty=8).build()
    hybrid = SegmentationBuilder().bcpahmm(states=5, penalty=7).build()

    assert isinstance(hmm.create(), HMM)
    assert hmm.num_states == 2
    assert isinstance(bcpa.create(), BCPA)
    assert bcpa.create().num_clusters == 4
    assert isinstance(hybrid.create(), BCPAHMM)
    assert hybrid.num_states == 5
    assert SegmentationBuilder().build().num_states == 3


def test_segmentation_builder_supports_criteria_rules():
    rule = SegmentationRule("episode", CriterionConfig.minimum_hops(1))

    config = SegmentationBuilder().criteria(rule, observation_variance=12).build()
    annotator = config.create()

    assert isinstance(annotator, CriterionAnnotator)
    assert annotator.rules == (rule,)
    assert annotator.observation_variance == 12
    assert config.num_states is None
    assert config.to_dict()["parameters"]["rules"] == ["episode"]


def test_criteria_state_count_is_rejected():
    with pytest.raises(ValueError, match="derives states"):
        SegmentationBuilder("criteria").states(3)
