"""COND_SHARE on alphafold3-colabfold 3.1.7: the native sampler source edited so the step's conditioning is traced once per step, not per sample.

Runs only where the installed alphafold3 is the 3.1.x fork whose ``diffusion_head.sample`` takes ``global_config`` (skipped on 3.0.x).
"""
import os
import types

import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")
DH = pytest.importorskip("alphafold3.model.network.diffusion_head")
from af3_faster import compat  # noqa: E402
from af3_faster.extra import cond_share_native as CN  # noqa: E402

pytestmark = pytest.mark.skipif(not compat.native_sample_has_param("global_config"), reason="needs the 3.1.x native sample (global_config)")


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
        return sample_fn(denoising_step=step, batch=batch, key=key, config=cfg, global_config=None)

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
    assert state["traced"] >= 1 and compat.native_has_param(edited, "global_config")
    assert abs(o_native - o_edit).max() < 1e-4
