import math
import torch
from embedlab.train import loss_fn


def test_known_positive_is_masked_and_loss_matches_hand_value():
    e = torch.eye(4)
    q, p, n = e[:2], e[:2], e[2:]
    ids = dict(qids=["1", "2"], pids=["a", "b"], nids=["c", "d"], tau=1.0)
    plain = loss_fn(q, p, n, known={"1": {"a"}, "2": {"b"}}, **ids)
    assert math.isclose(plain.item(), math.log(math.e + 3) - 1, rel_tol=1e-5)
    masked = loss_fn(q, p, n, known={"1": {"a", "b"}, "2": {"b", "a"}}, **ids)
    assert math.isclose(masked.item(), math.log(math.e + 2) - 1, rel_tol=1e-5)
