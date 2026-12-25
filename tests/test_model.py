import itertools

import pytest
import torch

from tinylm.model import GPT, GPTConfig

SMALL = dict(vocab_size=101, block_size=32, n_layer=2, n_head=4, d_model=32)


def make(**kw):
    torch.manual_seed(0)
    return GPT(GPTConfig(**{**SMALL, **kw})).eval()


@pytest.mark.parametrize("pos,norm,mlp,qk,attn,tie", list(itertools.product(
    ["learned", "rope"], ["layernorm", "rmsnorm"], ["gelu", "swiglu"], [False, True], ["manual", "sdpa"],
    [True, False])))
def test_every_combination_trains(pos, norm, mlp, qk, attn, tie):
    m = make(pos=pos, norm=norm, mlp=mlp, qk_norm=qk, attn=attn, tie_embeddings=tie).train()
    x = torch.randint(0, 101, (2, 16))
    _, loss = m(x, x)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None for p in m.parameters())


@pytest.mark.parametrize("attn", ["manual", "sdpa"])
@pytest.mark.parametrize("pos", ["learned", "rope"])
def test_no_future_leakage(attn, pos):
    m = make(attn=attn, pos=pos)
    x = torch.randint(0, 101, (1, 20))
    y = x.clone()
    y[0, 12:] = (y[0, 12:] + 7) % 101
    a, _ = m(x)
    b, _ = m(y)
    assert torch.allclose(a[0, :12], b[0, :12], atol=1e-6)
    assert not torch.allclose(a[0, 12:], b[0, 12:])


@pytest.mark.parametrize("pos", ["learned", "rope"])
def test_manual_equals_sdpa(pos):
    a = make(attn="manual", pos=pos)
    b = make(attn="sdpa", pos=pos)
    b.load_state_dict(a.state_dict())
    x = torch.randint(0, 101, (3, 32))
    assert (a(x)[0] - b(x)[0]).abs().max() < 1e-5


def expected_params(c, h=None):
    d, L, V, T = c["d_model"], c["n_layer"], c["vocab_size"], c["block_size"]
    mlp = 3 * d * h if h else 8 * d * d
    hd = d // c["n_head"]
    n = V * d + 4 * d * d * L + mlp * L + 2 * d * L + d
    n += T * d if c.get("pos", "learned") == "learned" else 0
    n += 2 * hd * L if c.get("qk_norm") else 0
    n += V * d if c.get("tie_embeddings") is False else 0
    return n


@pytest.mark.parametrize("kw", [{}, {"pos": "rope"}, {"mlp": "swiglu"}, {"qk_norm": True},
                                {"tie_embeddings": False}, {"pos": "rope", "mlp": "swiglu", "qk_norm": True}])
def test_parameter_count(kw):
    m = make(**kw)
    c = {**SMALL, **kw}
    h = m.cfg.swiglu_hidden if kw.get("mlp") == "swiglu" else None
    assert m.num_params() == expected_params(c, h)
    emb = c["vocab_size"] * c["d_model"] * (1 if c.get("tie_embeddings", True) else 2)
    emb += c["block_size"] * c["d_model"] if c.get("pos", "learned") == "learned" else 0
    assert m.num_nonembedding() == m.num_params() - emb


def test_base_config_size():
    m = GPT(GPTConfig(vocab_size=4097))
    assert 4.6e6 < m.num_nonembedding() < 4.8e6


@pytest.mark.parametrize("pos", ["learned", "rope"])
@pytest.mark.parametrize("attn", ["manual", "sdpa"])
def test_kv_cache_matches_recompute(pos, attn):
    m = make(pos=pos, attn=attn)
    x = torch.randint(0, 101, (1, 5))
    a = m.generate(x, 60, temperature=0, use_cache=True)   # passes block_size, so the cache restarts
    b = m.generate(x, 60, temperature=0, use_cache=False)
    assert torch.equal(a, b)


def test_seeded_sampling_repeats():
    m = make()
    x = torch.randint(0, 101, (1, 4))
    assert torch.equal(m.generate(x, 20, seed=3), m.generate(x, 20, seed=3))
    assert not torch.equal(m.generate(x, 20, seed=3), m.generate(x, 20, seed=4))


def test_block_size_enforced():
    m = make()
    with pytest.raises(ValueError):
        m(torch.zeros(1, 33, dtype=torch.long))


@pytest.mark.parametrize("cfg", [dict(pos="rope", norm="rmsnorm", qk_norm=True, mlp="swiglu", attn="sdpa"),
                                 dict(pos="rope", norm="layernorm"), dict(pos="learned", norm="rmsnorm")])
def test_fast_kernels_give_same_output(cfg):
    a = make(**cfg, kernels="simple")
    b = make(**cfg, kernels="fast")
    b.load_state_dict(a.state_dict())
    x = torch.randint(0, 101, (3, 32))
    assert (a(x)[0] - b(x)[0]).abs().max() < 1e-5
    ga = torch.autograd.grad(a(x, x)[1], a.tok.weight)[0]
    gb = torch.autograd.grad(b(x, x)[1], b.tok.weight)[0]
    assert (ga - gb).abs().max() < 1e-5


def test_fast_kernels_kv_cache():
    m = make(pos="rope", norm="rmsnorm", qk_norm=True, kernels="fast")
    x = torch.randint(0, 101, (1, 5))
    assert torch.equal(m.generate(x, 40, temperature=0, use_cache=True),
                       m.generate(x, 40, temperature=0, use_cache=False))


@pytest.mark.parametrize("pos", ["learned", "rope"])
@pytest.mark.parametrize("attn", ["manual", "sdpa"])
def test_cache_matches_recompute_well_past_the_window(pos, attn):
    torch.manual_seed(1)
    m = GPT(GPTConfig(vocab_size=101, block_size=8, n_layer=2, n_head=2, d_model=16, pos=pos, attn=attn)).eval()
    x = torch.randint(0, 101, (1, 3))
    assert torch.equal(m.generate(x, 40, temperature=0, use_cache=True), m.generate(x, 40, temperature=0, use_cache=False))


def test_fast_rmsnorm_fused_under_bf16():
    import warnings
    from tinylm.model import RMSNorm
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        RMSNorm(32, fast=True)(torch.randn(4, 32, dtype=torch.bfloat16))
