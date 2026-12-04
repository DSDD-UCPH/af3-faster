"""The kit's pre-compiled kernels vendored in af3_faster._core (triattn_xla bin/, trimul_xla pkg/v1/build): present, unmodified, and selected."""
import hashlib
import json
import pathlib

import pytest

CORE = pathlib.Path(__file__).resolve().parents[1] / "af3_faster" / "_core"
BINARY_PREFIXES = ("kernels/triattn_xla/bin/", "kernels/trimul_xla/pkg/v1/")


def test_binaries_are_present_and_match_vendored_json():
    doc = json.loads((CORE / "VENDORED.json").read_text())
    rels = [r for r in doc["files"] if r.startswith(BINARY_PREFIXES)]
    assert sum(r.endswith((".so", ".cubin")) for r in rels) == 15 and sum(r.endswith(".zip") for r in rels) == 2     # two archives hold the kit's 80 small kernels
    for rel in rels:
        assert hashlib.sha256((CORE / rel).read_bytes()).hexdigest() == doc["files"][rel], rel


def test_triattn_xla_selects_the_precompiled_rows_where_they_exist():
    T = pytest.importorskip("af3_faster._core.kernels.triattn_xla")
    assert T.select("9.0", "bfloat16", 32, 1024)[0] == "triattn_native"          # the Hopper CUDA kernel
    row = T.select("8.0", "bfloat16", 32, 1024)[0]
    assert row in ("cuda_80", "k2b_aot")                                           # an A100 row, not a refusal


def test_every_small_kernel_is_in_its_archive_with_its_own_digest():
    import zipfile
    from af3_faster._core.kernels.triattn_xla import _k2b
    root = CORE / "kernels" / "triattn_xla"
    for key, entry in _k2b.cubin_index().items():
        folder, name = entry["file"].rsplit("/", 1)
        with zipfile.ZipFile(root / (folder + ".zip")) as pack:
            assert hashlib.sha256(pack.read(name)).hexdigest() == entry["sha256"], key
        assert _k2b._load_cubin(*key.split("/"))["bytes_"]                              # the loader reads and verifies it
    assert len(_k2b.cubin_index()) == 80
