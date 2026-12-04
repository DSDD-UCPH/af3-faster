"""tools/build_vendor.py regenerates the tree as it is: every local patch is in the tree, and every binary built here is one the tool re-registers."""
import importlib.util
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "build_vendor.py"
PKG = ROOT / "af3_faster"


def _tool():
    if not TOOL.exists():
        pytest.skip("not a source tree")
    spec = importlib.util.spec_from_file_location("build_vendor", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_every_local_patch_is_in_the_tree():
    V = _tool()
    assert len(V.LOCAL_PATCHES) >= 12
    for rel, old, new in V.LOCAL_PATCHES:
        text = (PKG / rel).read_text()
        assert new in text, (rel, new[:80])
        assert old != new


def test_the_edits_a_regeneration_would_lose_silently_are_patches():
    """The ptxas index barrier, the machine filter, the capabilities of the CUDA row, the per-arch geometry, COND_SHARE on 3.1.7."""
    V = _tool()
    news = "".join(new for _, _, new in V.LOCAL_PATCHES)
    for needle in ("optimization_barrier", "def machine() -> str:", '("8.0", "8.6", "8.9", "10.0", "12.0", "12.1")', "GEOMETRY_BY_ARCH", "cond_share_native"):
        assert needle in news, needle


def test_own_binaries_are_registered_and_complete():
    V = _tool()
    pkg = PKG / "_core" / "kernels" / "triattn_xla"
    man = json.loads((pkg / "manifest.json").read_text())
    sums = (pkg / "SHA256SUMS").read_text()
    own = {r.split("/bin/")[1] for r in V.OWN_BINARIES}
    for brel in own:
        assert any(b.get("file") == "bin/" + brel for b in man["binaries"]), brel
        assert "bin/" + brel in sums, brel
    built_here = {b["file"][len("bin/"):] for b in man["binaries"] if b.get("machine") == "aarch64" or b.get("arch") in ("sm_100", "sm_120", "sm_120_2x128", "sm_80_2x128")}
    assert built_here == own
    for brel in own:                                           # kept across a regeneration
        assert any(("_core/kernels/triattn_xla/bin/" + brel).startswith(h + "/") for h in V.HANDWRITTEN), brel


def _show(repo, ref, path):
    import subprocess
    r = subprocess.run(["git", "-C", str(repo), "show", f"{ref}:{path}"], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def _patched(V, rel, base):
    """``base`` with the tool's patches of ``rel`` applied in order; a patch whose anchor is absent must already be in the text."""
    for prel, old, new in V.LOCAL_PATCHES:
        if prel != rel:
            continue
        if old in base:
            base = base.replace(old, new, 1)
        else:
            assert new in base, (rel, old[:60])
    return base


def test_wrapper_patches_reproduce_the_tree_from_main():
    """The kit's af3_fast sources are not in any checkout here: the wrapper files on ``main`` are the unpatched generated ones."""
    import shutil
    V = _tool()
    if not (ROOT / ".git").exists() or not shutil.which("git"):
        pytest.skip("not a git checkout")
    rels = sorted({rel for rel, _, _ in V.LOCAL_PATCHES if not rel.startswith("_core/")})
    assert rels
    for rel in rels:
        base = _show(ROOT, "main", "af3_faster/" + rel)
        if base is None:
            pytest.skip("no main ref")
        assert _patched(V, rel, base) == (PKG / rel).read_text(), rel


def test_core_patches_reproduce_the_tree_from_the_kit_commit():
    """Needs the kit checkout (AF3_FASTER_KIT_REPO) with the vendored commit."""
    import os
    V = _tool()
    kit = os.environ.get("AF3_FASTER_KIT_REPO")
    if not kit or not pathlib.Path(kit, ".git").exists():
        pytest.skip("AF3_FASTER_KIT_REPO not set")
    sha = json.loads((PKG / "_core" / "VENDORED.json").read_text())["git_sha"]
    rels = sorted({rel for rel, _, _ in V.LOCAL_PATCHES if rel.startswith("_core/")})
    assert rels
    for rel in rels:
        src = _show(kit, sha, "common/opt_core/opt_core/" + rel[len("_core/"):])
        if src is None:
            pytest.skip("kit checkout lacks the vendored commit")
        assert _patched(V, rel, V.rewrite_opt_core(src)) == (PKG / rel).read_text(), rel
