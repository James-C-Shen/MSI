import numpy as np

from te_msi.audit.compact_teacher_store import CHANNELS, iter_teacher_shards
from tests.compact_teacher_test_helpers import write_fixture


def test_score_shape_dtype_channel_order_mask_and_correct_index(tmp_path):
    write_fixture(tmp_path)
    shard = next(iter_teacher_shards(tmp_path))
    scores = shard["scores"]
    assert tuple(scores["channel_names"]) == CHANNELS
    assert scores["score_mean_logprob"].shape == (1, 3, 16)
    assert scores["score_mean_logprob"].dtype == np.float32
    assert scores["token_counts"].dtype == np.int16
    assert scores["actual_candidate_counts"].tolist() == [4]
    assert scores["correct_candidate_indices"].tolist() == [[1, 1, 1]]
    assert scores["valid_score_masks"].sum() == 12
    assert np.isnan(scores["score_mean_logprob"][~scores["valid_score_masks"]]).all()
    assert "score_total_logprob" not in scores
