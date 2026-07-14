import numpy as np

from te_msi.audit.compact_teacher_store import CHANNEL_INDEX, iter_teacher_shards
from tests.compact_teacher_test_helpers import write_fixture


def test_deterministic_observation_has_no_fabricated_scores_or_model_call(tmp_path):
    write_fixture(tmp_path, deterministic=True)
    scores = next(iter_teacher_shards(tmp_path))["scores"]
    observation = CHANNEL_INDEX["full_observation"]
    assert scores["deterministic_observation_flags"].tolist() == [True]
    assert not scores["model_called_flags"][0, observation]
    assert not scores["valid_score_masks"][0, observation].any()
    assert np.isnan(scores["score_mean_logprob"][0, observation]).all()
    assert scores["model_called_flags"][0, :2].all()
