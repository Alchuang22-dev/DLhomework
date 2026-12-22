"""Run small CPU checks for the Part Two implementations."""

import io
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from . import model


def close(actual, expected, *, atol=3e-6, rtol=3e-5):
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


def framework_attention(q, k, v):
    # Framework routines are used only as independent check references.
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)


def check_attention(implementations):
    for length in (1, 7):
        q, k, v = [torch.randn(2, 3, length, 4, requires_grad=True) for _ in range(3)]
        actual = implementations.causal_attention(q, k, v)
        expected = framework_attention(q, k, v)
        close(actual, expected)
        upstream = torch.randn_like(actual)
        actual_grads = torch.autograd.grad((actual * upstream).sum(), (q, k, v), retain_graph=True)
        expected_grads = torch.autograd.grad((expected * upstream).sum(), (q, k, v))
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            close(actual_grad, expected_grad)
    q, k, v = [torch.randn(2, 2, 6, 4) for _ in range(3)]
    prefix = implementations.causal_attention(q, k, v)[..., :3, :]
    close(prefix, implementations.causal_attention(q[..., :3, :], k[..., :3, :], v[..., :3, :]))
    k[..., 3:, :] += 50
    v[..., 3:, :] -= 50
    close(prefix, implementations.causal_attention(q, k, v)[..., :3, :])


def fixtures(group):
    path = Path(__file__).with_name("check_fixtures.pt")
    return torch.load(path, map_location="cpu", weights_only=True)[group]


def compare_fixture(module, record, tolerances=None, **kwargs):
    tolerances = tolerances or {}
    module.load_state_dict(record["state"])
    x = record["input"].clone().requires_grad_()
    output = module(x, **kwargs)
    close(output, record["output"], **tolerances)
    (output * record["upstream"]).sum().backward()
    close(x.grad, record["input_gradient"], **tolerances)
    for name, parameter in module.named_parameters():
        close(parameter.grad, record["parameter_gradients"][name], **tolerances)


def check_mha(implementations):
    for record in fixtures("mha"):
        calls = []
        def observe(module, x, position_offset=0):
            calls.append((tuple(x.shape), position_offset))
            assert position_offset == record["offset"], "Pass the position offset to RoPE"
            return torch.einsum("...td,tdf->...tf", x, record["rope_operator"])
        isolated = SimpleNamespace(mha_forward=implementations.mha_forward,
                                   causal_attention=framework_attention, rope_forward=observe)
        module = model.CausalSelfAttention(model.ModelConfig(**record["config"]), record["mixer"],
                                          implementations=isolated)
        compare_fixture(module, record, position_offset=record["offset"])
        expected_shape = (record["input"].shape[0], module.n_heads,
                          record["input"].shape[1], module.head_dim)
        assert calls == [(expected_shape, record["offset"])] * 2, "Call RoPE on Q and K"


def check_rope(implementations):
    for record in fixtures("rope"):
        module = model.RotaryEmbedding(**record["config"], implementations=implementations)
        x = record["input"].clone()
        tolerances = {"atol": 3e-3, "rtol": 3e-3} if x.dtype == torch.float16 else {}
        compare_fixture(module, record, tolerances, position_offset=record["offset"])
        snapshot = x.clone()
        rotated = module(x, record["offset"])
        assert rotated.shape == x.shape and rotated.dtype == x.dtype
        close(x, snapshot, atol=0, rtol=0)
        close(rotated.square().sum(-1), x.square().sum(-1), **tolerances)
        if record["offset"] == 0:
            close(rotated[..., 0, :], x[..., 0, :], atol=0, rtol=0)
        split = x.shape[-2] // 2
        if split:
            first = module(x[..., :split, :], record["offset"])
            second = module(x[..., split:, :], record["offset"] + split)
            close(rotated, torch.cat((first, second), dim=-2), **tolerances)


def check_swiglu(implementations):
    for record in fixtures("swiglu"):
        compare_fixture(model.SwiGLU(record["dim"], record["ff_dim"], implementations=implementations), record)


def check_loss(implementations):
    for shape in ((2, 3, 7), (1, 1, 2), (3, 1, 11)):
        targets = torch.randint(shape[-1], shape[:-1])
        for scale in (1.0, 1000.0):
            logits = (torch.randn(shape) * scale).requires_grad_()
            actual = implementations.cross_entropy(logits, targets)
            expected = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
            assert actual.ndim == 0, "Return one mean loss scalar"
            assert torch.isfinite(actual), "The loss must stay finite for finite logits"
            close(actual, expected, atol=1e-4, rtol=3e-5)
            actual_grad, = torch.autograd.grad(actual, logits, retain_graph=True)
            expected_grad, = torch.autograd.grad(expected, logits)
            close(actual_grad, expected_grad)
        logits = torch.randn(shape, requires_grad=True)
        shifted = (logits.detach() + torch.randn(*shape[:-1], 1) * 20).requires_grad_()
        original = implementations.cross_entropy(logits, targets)
        translated = implementations.cross_entropy(shifted, targets)
        close(original, translated, atol=5e-6)
        close(torch.autograd.grad(original, logits)[0], torch.autograd.grad(translated, shifted)[0])


def linear_inputs(length):
    return [(torch.rand(2, 3, length, 4) + 0.1).requires_grad_(),
            (torch.rand(2, 3, length, 4) + 0.1).requires_grad_(),
            torch.randn(2, 3, length, 5, requires_grad=True)]


def check_recurrent(implementations):
    for length in (1, 7):
        q, k, v = linear_inputs(length)
        initial = (torch.randn(2, 3, 4, 5, requires_grad=True),
                   (torch.rand(2, 3, 4) + 1).requires_grad_())
        for state in (None, initial):
            actual, actual_state = implementations.recurrent_linear_attention(q, k, v, state)
            expected, expected_state = model.parallel_linear_attention(q, k, v, state)
            close(actual, expected)
            for a, e in zip(actual_state, expected_state):
                close(a, e)
            upstream = torch.randn_like(actual)
            actual_loss = (actual * upstream).sum() + sum(t.square().sum() * 0.1 for t in actual_state)
            expected_loss = (expected * upstream).sum() + sum(t.square().sum() * 0.1 for t in expected_state)
            variables = (q, k, v) + (() if state is None else state)
            actual_grads = torch.autograd.grad(actual_loss, variables, retain_graph=True)
            expected_grads = torch.autograd.grad(expected_loss, variables, retain_graph=True)
            for a, e in zip(actual_grads, expected_grads):
                close(a, e, atol=1e-5)

    q, k, v = linear_inputs(9)
    initial = (torch.randn(2, 3, 4, 5), torch.rand(2, 3, 4) + 1)
    snapshots = tuple(t.clone() for t in initial)
    full, final = implementations.recurrent_linear_attention(q, k, v, initial)
    first, state = implementations.recurrent_linear_attention(q[..., :4, :], k[..., :4, :], v[..., :4, :], initial)
    second, chunk_state = implementations.recurrent_linear_attention(q[..., 4:, :], k[..., 4:, :], v[..., 4:, :], state)
    chunked = torch.cat((first, second), dim=-2)
    close(full, chunked)
    for a, e in zip(chunk_state, final):
        close(a, e)
    full_grads = torch.autograd.grad(full.square().sum(), (q, k, v), retain_graph=True)
    chunk_grads = torch.autograd.grad(chunked.square().sum(), (q, k, v), retain_graph=True)
    for a, e in zip(full_grads, chunk_grads):
        close(a, e)
    for a, e in zip(initial, snapshots):
        close(a, e, atol=0, rtol=0)
    for batch in range(2):
        for head in range(3):
            section = (slice(batch, batch + 1), slice(head, head + 1))
            isolated, _ = implementations.recurrent_linear_attention(q[section], k[section], v[section],
                                                           tuple(t[section] for t in initial))
            close(isolated, full[section])
    changed = [t.detach().clone() for t in (q, k, v)]
    for t in changed:
        t[..., 4:, :] *= 10
    close(full[..., :4, :], implementations.recurrent_linear_attention(*changed, initial)[0][..., :4, :])
    for state in (None, initial):
        empty, final = implementations.recurrent_linear_attention(q[..., :0, :], k[..., :0, :], v[..., :0, :], state)
        assert empty.shape == (2, 3, 0, 5)
        expected_state = model._initial_state(k, v, state)
        for a, e in zip(final, expected_state):
            close(a, e, atol=0, rtol=0)


def check_model(implementations, *, transformer_only=False):
    config = model.ModelConfig(vocab_size=23, dim=16, n_layers=2, n_heads=2,
                               ff_dim=24, max_seq_len=16)
    torch.manual_seed(42)
    transformer = model.LanguageModel(config, "transformer", implementations=implementations)
    networks = [transformer]
    if not transformer_only:
        torch.manual_seed(42)
        linear = model.LanguageModel(config, "linear", implementations=implementations)
        assert transformer.state_dict().keys() == linear.state_dict().keys()
        for name, value in transformer.state_dict().items():
            close(value, linear.state_dict()[name], atol=0, rtol=0)
        networks.append(linear)
    assert transformer.embedding.weight.data_ptr() != transformer.lm_head.weight.data_ptr()
    tokens = torch.randint(config.vocab_size, (2, 7))
    changed = tokens.clone()
    changed[:, 4:] = (changed[:, 4:] + 1) % config.vocab_size
    targets = torch.randint(config.vocab_size, tokens.shape)
    for module in networks:
        output = module(tokens)
        assert output.shape == (2, 7, config.vocab_size)
        close(output[:, :4], module(changed)[:, :4])
        close(output[:, :4], module(tokens[:, :4]))
        implementations.cross_entropy(output, targets).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())
        buffer = io.BytesIO()
        torch.save(module.state_dict(), buffer)
        buffer.seek(0)
        reloaded = model.LanguageModel(config, module.mixer, implementations=implementations)
        reloaded.load_state_dict(torch.load(buffer, weights_only=True))
        close(module(tokens), reloaded(tokens), atol=0, rtol=0)
    if not transformer_only:
        close(linear(tokens), linear(tokens, linear_backend="recurrent"))


COMPONENTS = {
    "attention": ("causal_attention", check_attention),
    "rope": ("rope_forward", check_rope),
    "mha": ("mha_forward", check_mha),
    "swiglu": ("swiglu_forward", check_swiglu),
    "loss": ("cross_entropy", check_loss),
    "recurrent": ("recurrent_linear_attention", check_recurrent),
}
CHECKS = {name: check for name, (_, check) in COMPONENTS.items()}
CHECKS["model"] = check_model


def check_function(name, function):
    """Check one student function on CPU without loading other student functions."""
    if name not in COMPONENTS:
        raise ValueError(f"Choose a function check from {list(COMPONENTS)}")
    field, _ = COMPONENTS[name]
    check_components(SimpleNamespace(**{field: function}), only=name)


def check_components(implementations, only=None, *, transformer_only=False, verbose=True):
    """Check student implementations on CPU.
    
    Parameters
    ----------
    implementations : PretrainImplementations
        Current six functions returned by the notebook's make_implementations.
    only : str or sequence of str or None, optional
        Check groups to run. None runs all seven groups, or the five
        Transformer components and its model check when transformer_only is True.
    transformer_only : bool, optional
        Check only the Transformer within the model check and omit the
        recurrent function from the default group selection.
    verbose : bool, optional
        Print check results. Failures raise an exception in either mode.
    
    Returns
    -------
    passed : list of str
        Names of groups that passed, in execution order.
    
    Raises
    ------
    AssertionError
        If any group fails; the message identifies the group and error.
    ValueError
        If a group name is unknown or the selection is empty.
    """
    names = list(CHECKS) if only is None else ([only] if isinstance(only, str) else list(only))
    if only is None and transformer_only:
        names.remove("recurrent")
    if not names or any(name not in CHECKS for name in names):
        raise ValueError(f"Choose checks from {list(CHECKS)}")
    previous_threads = torch.get_num_threads()
    failures, passed = [], []
    try:
        torch.set_num_threads(2)
        with torch.random.fork_rng(devices=[]):
            for name in names:
                torch.manual_seed(2026)
                try:
                    if name == "model":
                        check_model(implementations, transformer_only=transformer_only)
                    else:
                        CHECKS[name](implementations)
                except Exception as error:
                    failures.append(f"{name}: {type(error).__name__}: {error}")
                    if verbose:
                        print(f"FAIL {failures[-1]}")
                else:
                    passed.append(name)
                    if verbose:
                        print(f"PASS {name}")
    finally:
        torch.set_num_threads(previous_threads)
    if verbose and len(names) > 1:
        print(f"{len(passed)}/{len(names)} groups passed.")
    if failures:
        raise AssertionError("Fix the corresponding Part Two implementation cells before training.\n" + "\n".join(failures))
    return passed
