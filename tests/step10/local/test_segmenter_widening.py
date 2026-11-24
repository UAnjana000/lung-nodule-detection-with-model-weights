import torch

from lungscope.models.segmenter import build_segmenter
from scripts.widen_segmenter import widen_state_dict


def test_segmenter_widening_preserves_logits_until_noise():
    torch.manual_seed(123)
    current = build_segmenter().eval()
    wider = build_segmenter({"init_filters": 16}).eval()
    current_state, target_state = current.state_dict(), wider.state_dict()
    widened = widen_state_dict(current_state, target_state)
    wider.load_state_dict(widened, strict=True)
    crop = torch.rand(1, 1, 16, 16, 16)
    with torch.no_grad():
        torch.testing.assert_close(current(crop), wider(crop), atol=3e-5, rtol=3e-5)

    perturbed = widen_state_dict(current_state, target_state, noise=0.002, seed=107)
    wider.load_state_dict(perturbed, strict=True)
    assert not torch.equal(perturbed["convInit.conv.weight"][0], perturbed["convInit.conv.weight"][1])
    output = wider.train()(crop)
    assert torch.isfinite(output).all()
    output.square().mean().backward()
    actual = wider.convInit.conv.weight
    assert torch.isfinite(actual.grad).all() and torch.count_nonzero(actual.grad) > 0
    before = actual.detach().clone()
    torch.optim.AdamW(wider.parameters(), lr=0.001).step()
    assert not torch.equal(actual, before)
