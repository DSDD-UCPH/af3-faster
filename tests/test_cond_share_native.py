"""COND_SHARE: the installed sampler's own source edited so the step's conditioning is traced once per step, not per sample.

Runs on the installed alphafold3, whichever tree it is: 3.0.x (``sample(denoising_step, batch, key, config)``, ``unroll=4``) and the
3.1.x fork whose ``sample`` also takes ``global_config``. Skipped only where the installed sampler does not take the edits.
"""
import os
import types

import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")
DH = pytest.importorskip("alphafold3.model.network.diffusion_head")
from af3_faster import compat  # noqa: E402
from af3_faster.extra import cond_share_native as CN  # noqa: E402

pytestmark = [
    # a sampler the edits no longer fit (alphafold3-colabfold >= 3.1.18 rewrote it): the lever steps aside by name
    pytest.mark.skipif(not CN.native_supported()[0], reason=f"the installed native sample does not take the edits: {CN.native_supported()[1]}"),
]


def _run(sample_fn, shapes):
    import haiku as hk
    import jax
    import jax.numpy as jnp
    import numpy as np

    batch = types.SimpleNamespace(predicted_structure_info=types.SimpleNamespace(atom_mask=jnp.ones((6, 4), jnp.float32)))
    cfg = DH.SampleConfig(steps=9, num_samples=3)

    def f(key):
        def step(pos, t):
            c = jnp.sin(t) * jnp.ones((16,))                  # derived from t_hat alone: the step's 'conditioning'
            return pos * (1.0 / (1.0 + t)) + 0.01 * c[:3].sum()
        extra = {"global_config": None} if compat.native_has_param(DH.sample, "global_config") else {}   # the 3.1.x argument
        return sample_fn(denoising_step=step, batch=batch, key=key, config=cfg, **extra)

    tf = hk.transform(f)
    key = jax.random.PRNGKey(0)
    params = tf.init(key, key)
    out = np.asarray(jax.jit(tf.apply)(params, key, key)["atom_positions"])

    def walk(jp):
        for e in jp.eqns:
            if e.primitive.name == "sin":
                shapes.add(tuple(e.invars[0].aval.shape))
            for v in e.params.values():
                for j in (v if isinstance(v, (list, tuple)) else [v]):
                    walk(j.jaxpr) if hasattr(j, "jaxpr") else walk(j) if hasattr(j, "eqns") else None

    walk(jax.make_jaxpr(tf.apply)(params, key, key).jaxpr)
    return out


def test_native_source_edits_apply_and_report_a_missing_anchor():
    assert CN.native_supported() == (True, None)
    src, why = CN.edited_source(DH.sample, edits=CN.EDITS + (("this text is not in the sampler", "x"),))
    assert src is None and why.startswith("anchor_missing:")


def test_edited_sampler_matches_native_and_traces_t_hat_unbatched():
    native = DH.sample
    state = {"traced": 0}
    edited = CN.make(DH, native, state)
    s_native, s_edit = set(), set()
    o_native, o_edit = _run(native, s_native), _run(edited, s_edit)
    assert s_native == {(3,)}                                  # stock: the conditioning is traced per sample (batch 3)
    assert s_edit == {()}                                      # lever: once per step
    assert state["traced"] >= 1
    assert compat.native_has_param(edited, "global_config") == compat.native_has_param(native, "global_config")   # the tree's own signature
    src, _ = CN.edited_source(native)
    assert ("unroll=4" in src) == ("unroll=4" in __import__("inspect").getsource(native))                         # ... and its own unroll
    assert abs(o_native - o_edit).max() < 1e-4
