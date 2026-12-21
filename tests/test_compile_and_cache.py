"""Unit tests for XSoma v4 compile & caching ports from XOmnia:
  - cross-node JAX cache key patch
  - LPT ordering by lowered StableHLO text size
  - alpha-invariant Merkle StableHLO digest
  - AOT cache FFI `.so` sha256/mtime invalidation
  - runtime_defaults compile recipe & safe autotune cache (never kernel_cache_file or force_compilation_parallelism=1)
  - AWL dual-learner dedup logic
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def _install_fake_jax():
    """Allow pure-Python unit tests to run even on CPU-only machines without jax installed."""
    try:
        import jax  # noqa: F401
        return
    except ImportError:
        pass
    jax_mod = types.ModuleType("jax")
    jax_mod.__version__ = "0.7.2"
    jax_mod.process_count = lambda: 1
    jax_mod.default_backend = lambda: "cpu"
    jax_mod.config = types.SimpleNamespace(update=lambda *a, **k: None)
    jax_mod.numpy = types.ModuleType("jax.numpy")
    jax_mod.numpy.float32 = "float32"
    jax_mod.numpy.bfloat16 = "bfloat16"
    jax_mod.tree = types.SimpleNamespace(flatten=lambda x: ([], "tree"), leaves=lambda x: [])
    jax_mod.core = types.SimpleNamespace(get_aval=lambda x: types.SimpleNamespace(shape=(), dtype="float32", weak_type=False))
    jax_src = types.ModuleType("jax._src")
    ck = types.ModuleType("jax._src.cache_key")
    calls = []

    def _hash_devices(h, acc):
        calls.append(("devices", acc))
        return h

    def _hash_accel_cfg(h, acc, *extra):
        calls.append(("cfg", acc, extra))
        return h

    ck._hash_devices = _hash_devices
    ck._hash_accelerator_config = _hash_accel_cfg
    ck._calls = calls
    jax_src.cache_key = ck
    jax_mod._src = jax_src
    jaxlib_mod = types.ModuleType("jaxlib")
    jaxlib_mod.__version__ = "0.7.2"
    sys.modules.update({
        "jax": jax_mod,
        "jax.numpy": jax_mod.numpy,
        "jax._src": jax_src,
        "jax._src.cache_key": ck,
        "jaxlib": jaxlib_mod,
    })


_install_fake_jax()
from xsoma import aot_cache  # noqa: E402
import train as launcher  # noqa: E402


class TestCompileAndCache(unittest.TestCase):
    def test_cross_node_cache_patch_and_opt_out(self):
        from jax._src import cache_key

        orig = cache_key._hash_accelerator_config
        calls = []

        def fake_devices(h, acc):
            calls.append(("dev", acc))
            return ("dev", acc)

        def fake_cfg(h, acc, *extra):
            calls.append(("cfg", acc, extra))
            return ("cfg", acc, extra)

        with mock.patch.object(cache_key, "_hash_devices", fake_devices), \
             mock.patch.object(cache_key, "_hash_accelerator_config", fake_cfg), \
             mock.patch.dict(os.environ, {"XSOMA_CROSS_NODE_CACHE": "0"}, clear=False):
            src = (REPO / "xsoma" / "train.py").read_text()
            boom_jax = types.SimpleNamespace(process_count=lambda: (_ for _ in ()).throw(AssertionError("must not call jax.process_count()")))
            ns = {"os": os, "jax": boom_jax}
            s0 = src.index("def patch_cross_node_jax_cache()")
            s1 = src.index("\n\ndef set_jax(")
            exec(src[s0:s1], ns)
            fn = ns["patch_cross_node_jax_cache"]
            self.assertFalse(fn())
            with mock.patch.dict(os.environ, {"XSOMA_CROSS_NODE_CACHE": "1", "SLURM_NTASKS": "2"}):
                self.assertFalse(fn())
            with mock.patch.dict(os.environ, {"XSOMA_CROSS_NODE_CACHE": "1", "SLURM_NTASKS": "1"}):
                self.assertTrue(fn())
                self.assertTrue(getattr(cache_key._hash_accelerator_config, "_xsoma_patched", False))
                cache_key._hash_accelerator_config("h", ["g0"], "pcie_node_a")
                self.assertEqual(calls, [("dev", ["g0"])])
                self.assertTrue(fn())  # idempotent
        cache_key._hash_accelerator_config = orig

    def test_lpt_sort_lowered_by_hlo_size(self):
        class FakeLow:
            def __init__(self, n):
                self.n = n

            def as_text(self):
                return "x" * self.n

        lowered = {"unpack": FakeLow(100), "collect": FakeLow(5000), "learn": FakeLow(90000), "wmi_msg": FakeLow(25000)}
        self.assertEqual(aot_cache.lpt_sort_lowered(lowered), ["learn", "wmi_msg", "collect", "unpack"])

    def test_merkle_stablehlo_digest_alpha_invariant(self):
        hlo1 = """
module @m1 {
  func.func private @helper_0(%x: f32) -> f32 {
    %0 = stablehlo.add %x, %x : f32
    return %0 : f32
  }
  func.func @main(%a: f32) -> f32 {
    %1 = call @helper_0(%a) : (f32) -> f32 loc("a.py":1:1)
    return %1 : f32
  }
}
"""
        hlo2 = """
module @m2 {
  func.func private @sub_99(%x: f32) -> f32 {
    %0 = stablehlo.add %x, %x : f32
    return %0 : f32
  }
  func.func @main(%a: f32) -> f32 {
    %1 = call @sub_99(%a) : (f32) -> f32 loc("b.py":9:9)
    return %1 : f32
  }
}
"""
        hlo3 = hlo1.replace("stablehlo.add", "stablehlo.multiply")
        self.assertEqual(aot_cache.stablehlo_digest(hlo1), aot_cache.stablehlo_digest(hlo2))
        self.assertNotEqual(aot_cache.stablehlo_digest(hlo1), aot_cache.stablehlo_digest(hlo3))

    def test_aot_ffi_so_invalidation_sha_and_mtime(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            nb = root / "native" / "bin"
            nb.mkdir(parents=True)
            lib = nb / "libxtk.so"
            lib.write_bytes(b"ELF_V1")
            (root / "train.py").write_text("x = 1\n")
            c1 = aot_cache.AOTCache(root / "cache", mode="readwrite", repo_root=root)
            dev = types.SimpleNamespace(device_kind="NVIDIA H100 80GB HBM3", client=types.SimpleNamespace(platform_version="12.8"))
            spec = aot_cache.AOTSpec("learn", None, ())
            k1 = c1._tier1_path(c1._metadata(spec, [dev]))[1]
            # Touch mtime without changing bytes -> invalidated
            os.utime(lib, ns=(lib.stat().st_atime_ns, lib.stat().st_mtime_ns + 5_000_000))
            c2 = aot_cache.AOTCache(root / "cache", mode="readwrite", repo_root=root)
            k2 = c2._tier1_path(c2._metadata(spec, [dev]))[1]
            self.assertNotEqual(k1, k2)
            # Change bytes -> invalidated
            lib.write_bytes(b"ELF_V2_NEW")
            c3 = aot_cache.AOTCache(root / "cache", mode="readwrite", repo_root=root)
            k3 = c3._tier1_path(c3._metadata(spec, [dev]))[1]
            self.assertNotEqual(k2, k3)
            # Same file unchanged -> exact hit
            c4 = aot_cache.AOTCache(root / "cache", mode="readwrite", repo_root=root)
            self.assertEqual(k3, c4._tier1_path(c4._metadata(spec, [dev]))[1])

    def test_runtime_defaults_compile_recipe_and_safe_cache(self):
        with tempfile.TemporaryDirectory() as td:
            clean = {k: v for k, v in os.environ.items() if not k.startswith(("XSOMA_", "XS_", "XLA_", "JAX_"))}
            clean["XDG_CACHE_HOME"] = td
            clean["JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES"] = "all"
            with mock.patch.dict(os.environ, clean, clear=True), \
                 mock.patch.object(launcher, "_gpu_info", return_value=((9, 0), "9_0_nvidia_h100_80gb_hbm3")), \
                 mock.patch.object(launcher, "xla_description", lambda: None):
                launcher.runtime_defaults()
                self.assertEqual(os.environ["XSOMA_COMPILE_WORKERS"], "2")
                xf = os.environ["XLA_FLAGS"]
                self.assertIn("--xla_gpu_enable_llvm_module_compilation_parallelism=false", xf)
                self.assertNotIn("xla_gpu_force_compilation_parallelism=1", xf)
                self.assertNotIn("xla_gpu_kernel_cache_file", xf)
                self.assertEqual(os.environ["JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES"], "xla_gpu_per_fusion_autotune_cache_dir")
                self.assertIn("autotune_9_0_nvidia_h100_80gb_hbm3", os.environ["XLA_AUTOTUNE_CACHE_DIR"])
                self.assertIn("aot_v1_9_0_nvidia_h100_80gb_hbm3", os.environ["XSOMA_AOT_CACHE_DIR"])

    def test_awl_dedup_learn_source_present(self):
        src = (REPO / "xsoma" / "multi_gpu.py").read_text()
        self.assertIn("XSOMA_DEDUP_LEARN", src)
        self.assertIn("if not dedup_learn:", src)
        self.assertIn("clone_compiled_executable", src)

    def test_aot_stat_spec_restore(self):
        xs = types.SimpleNamespace(stat_spec={})
        with tempfile.TemporaryDirectory() as td:
            c = aot_cache.AOTCache(Path(td) / "cache", mode="readwrite", xs=xs, repo_root=REPO)
            c._restore_stat_spec({"stat_spec": {"collect": ("tdef", [(), (3,)]), "wm": ("tdef2", [()])}})
            self.assertEqual(xs.stat_spec["collect"], ("tdef", [(), (3,)]))
            self.assertIn("wm", xs.stat_spec)
            self.assertEqual(aot_cache.SCHEMA_VERSION, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
