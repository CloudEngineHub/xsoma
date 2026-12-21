"""Two-tier serialized AOT executable cache and LPT parallel compiler for XSoma v4 (ported from XOmnia).

Tier 1 skips JAX tracing/lowering/XLA compilation when runtime Python AST hash, native `.so` fingerprints
(sha256 + size + mtime_ns), structural config, input ABI, normalized `XLA_FLAGS`, and target device kind match.

Tier 2 falls back after lowering to reuse compiled executables keyed on an alpha-invariant Merkle DAG StableHLO
digest (plus ABI, device kind/count, normalized `XLA_FLAGS`, and native `.so` fingerprints), skipping XLA/LLVM/ptxas
compilation and deduplicating identical executables within the same process (e.g. `learn` & `learn2` in AWL).

Opt-in via `XSOMA_AOT_CACHE=1` (or `readwrite`, `readonly`, `refresh`; default `0`).
`XSOMA_COMPILE_WORKERS` (default `2`) and `compile_all` / `lpt_sort_lowered` are always active.
"""

from __future__ import annotations

import ast
import concurrent.futures
from dataclasses import dataclass, fields, is_dataclass
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import pickle
import re
import threading
import time
from typing import Any
import uuid

import jax
import jaxlib
import numpy as np

try:
    from jax._src.lib import xla_client
    from jax.experimental import serialize_executable
except Exception:  # pragma: no cover - graceful fallback if jax version differs
    xla_client = None
    serialize_executable = None

SCHEMA_VERSION = 2
_REPO_ROOT = Path(__file__).resolve().parent.parent
_VALID_MODES = ("off", "readwrite", "readonly", "refresh")
_TRANSIENT_COMPILE_RE = re.compile(r"ptxas|nvlink|CUDA_ERROR|RESOURCE_EXHAUSTED")
_TRANSIENT_CFG = frozenset({
    "seed",
    "log_dir",
    "minutes",
    "ckpt_minutes",
    "eval_n",
    "eval_scale",
    "eval_sole_friction",
    "log_every",
    "jax_cache",
})
_IGNORED_ENV = frozenset({
    "XSOMA_AOT_CACHE",
    "XSOMA_AOT_CACHE_DIR",
    "XSOMA_AOT_VERIFY_SAVE",
    "XSOMA_COMPILE_WORKERS",
    "XS_COMPILE_WORKERS",
    "XSOMA_CROSS_NODE_CACHE",
    "XSOMA_DEDUP_LEARN",
    "XSOMA_LLVM_PAR",
    "XSOMA_LOG_BG",
    "XS_ROLE_PROF",
    "XS_TAIL_DUMP",
    "XS_LNK_DUMP",
})
_EXCLUDED_AST_FILES = frozenset({"xsoma/evaluate.py"})
_VOLATILE_XLA_FLAG_PREFIXES = (
    "--xla_gpu_per_fusion_autotune_cache_dir",
    "--xla_gpu_dump_autotune_results_to",
    "--xla_gpu_load_autotune_results_from",
    "--xla_dump_to",
)
_LOC_RE = re.compile(r"\s+loc\((?:#loc\d*|\"[^\"]*\"(?::\d+(?::\d+)?)?|unknown)\)")
_LOC_DEF_RE = re.compile(r"^#loc.*$", re.MULTILINE)
_INFO_RE = re.compile(r'jax\.(?:arg|result)_info = "[^"]*"')
_MOD_RE = re.compile(r"module @\S+")
_AST_HASH_CACHE: dict[Path, str] = {}
_STATIC_LPT_ORDER = ("chunk", "step", "warm", "learn", "learn2", "pi", "wmi_msg", "wmi", "wm", "collect", "wing", "pi_idle", "unpack", "holdS", "holdR", "snap", "wm_eval")


@dataclass
class AOTSpec:
    name: str
    fn: Any
    args: tuple[Any, ...]
    static_argnums: tuple[int, ...] = ()
    compile_kwargs: dict[str, Any] | None = None
    target_devices: list[Any] | None = None
    cache_name: str | None = None


def compile_workers(default: int = 2) -> int:
    raw = os.environ.get("XSOMA_COMPILE_WORKERS") or os.environ.get("XS_COMPILE_WORKERS") or str(default)
    try:
        return max(1, int(raw))
    except ValueError:
        return default


def lpt_sort_lowered(lowered: dict[str, Any]) -> list[str]:
    """Order lowered program keys LPT-first by StableHLO text size (largest first), falling back to static priority."""
    prio = {k: i for i, k in enumerate(_STATIC_LPT_ORDER)}

    def _size(k: str) -> tuple[int, int, str]:
        try:
            txt = lowered[k].as_text()
            return (-len(txt), prio.get(k, len(prio)), k)
        except Exception:
            return (0, prio.get(k, len(prio)), k)

    return sorted(lowered.keys(), key=_size)


def compile_all(jobs, names=None, workers: int | None = None):
    """Run compile callables in parallel threads (default XSOMA_COMPILE_WORKERS=2) with transient-error retries."""
    if not jobs:
        return []
    n_w = max(1, min(compile_workers() if workers is None else workers, len(jobs)))

    def _run(i: int, job):
        lbl = names[i] if (names is not None and i < len(names)) else f"job_{i}"
        t0 = time.perf_counter()
        for attempt in range(3):
            try:
                res = job()
                break
            except Exception as err:
                if attempt == 2 or not _TRANSIENT_COMPILE_RE.search(str(err)):
                    raise
                print(f"[compile] retry {attempt + 2}/3 for {lbl}: {err!r}", flush=True)
                time.sleep(15 * (attempt + 1))
        dt = time.perf_counter() - t0
        if dt >= 5.0:
            print(f"[compile] {lbl}: {dt:.1f} s", flush=True)
        return res

    with concurrent.futures.ThreadPoolExecutor(n_w) as pool:
        futs = [pool.submit(_run, i, job) for i, job in enumerate(jobs)]
        return [f.result() for f in futs]


def _canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def _canonicalize_tree_aux(obj: Any) -> Any:
    if type(obj).__name__ == "_NumPyArrayHashWrapper" and hasattr(obj, "array"):
        arr = np.ascontiguousarray(obj.array)
        return ("__np_hash_wrapper__", str(arr.dtype), list(arr.shape), hashlib.sha256(arr.tobytes()).hexdigest())
    if isinstance(obj, np.ndarray):
        arr = np.ascontiguousarray(obj)
        return ("__ndarray__", str(arr.dtype), list(arr.shape), hashlib.sha256(arr.tobytes()).hexdigest())
    if isinstance(obj, tuple):
        return ("__tuple__", [_canonicalize_tree_aux(x) for x in obj])
    if isinstance(obj, list):
        return ("__list__", [_canonicalize_tree_aux(x) for x in obj])
    if isinstance(obj, dict):
        return ("__dict__", [(repr(k), _canonicalize_tree_aux(v)) for k, v in obj.items()])
    if isinstance(obj, type):
        return ("__type__", f"{obj.__module__}.{obj.__qualname__}")
    if isinstance(obj, (bool, int, float, str, bytes, type(None))):
        return obj
    return repr(obj)


def _canonical_tree_node(tree: Any) -> Any:
    return {"nd": _canonicalize_tree_aux(tree.node_data()), "ch": [_canonical_tree_node(c) for c in tree.children()]}


def _tree_id_sha256(tree: Any) -> str:
    raw = repr(tree)
    if "_NumPyArrayHashWrapper" in raw:
        return hashlib.sha256(_canonical_json(_canonical_tree_node(tree))).hexdigest()
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _normalize_mode(raw: str | None) -> str:
    val = (raw or "0").strip().lower()
    if val in ("", "0", "off", "false", "no"):
        return "off"
    if val in ("1", "on", "true", "yes", "rw", "readwrite"):
        return "readwrite"
    if val in ("readonly", "ro"):
        return "readonly"
    if val == "refresh":
        return "refresh"
    raise ValueError(f"XSOMA_AOT_CACHE must be one of {_VALID_MODES} (or 0/1), got {raw!r}")


def _normalize_xla_flags(raw: str) -> str:
    tokens = raw.split()
    kept: list[str] = []
    skip_next = False
    for tok in tokens:
        if skip_next:
            skip_next = False
            continue
        if any(tok.startswith(p + "=") for p in _VOLATILE_XLA_FLAG_PREFIXES):
            continue
        if tok in _VOLATILE_XLA_FLAG_PREFIXES:
            skip_next = True
            continue
        kept.append(tok)
    return " ".join(kept)


def runtime_source_files(repo_root: Path = _REPO_ROOT) -> tuple[str, ...]:
    paths: set[Path] = set()
    train_py = repo_root / "train.py"
    if train_py.is_file():
        paths.add(train_py)
    xs_dir = repo_root / "xsoma"
    if xs_dir.is_dir():
        for p in xs_dir.rglob("*.py"):
            if "__pycache__" not in p.parts and p.is_file():
                rel = p.relative_to(repo_root).as_posix()
                if rel not in _EXCLUDED_AST_FILES:
                    paths.add(p)
    return tuple(sorted(p.relative_to(repo_root).as_posix() for p in paths))


def python_ast_sha256(repo_root: Path = _REPO_ROOT, source_files: tuple[str, ...] | None = None) -> str:
    files = runtime_source_files(repo_root) if source_files is None else tuple(sorted(source_files))
    digest = hashlib.sha256()
    for rel in files:
        tree = ast.parse((repo_root / rel).read_bytes(), filename=rel)
        digest.update(len(rel).to_bytes(8, "big"))
        digest.update(rel.encode("utf-8"))
        digest.update(ast.dump(tree).encode("utf-8"))
    return digest.hexdigest()


def _cached_ast_sha256(repo_root: Path) -> str:
    resolved = repo_root.resolve()
    if resolved not in _AST_HASH_CACHE:
        _AST_HASH_CACHE[resolved] = python_ast_sha256(resolved)
    return _AST_HASH_CACHE[resolved]


def _file_fingerprint(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    st = path.stat()
    h = hashlib.sha256()
    h.update(str(st.st_size).encode("utf-8"))
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"path": path.name, "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns), "sha256": h.hexdigest()}


def _ffi_libs_fingerprint(repo_root: Path, xs: Any = None) -> dict[str, Any]:
    """Hash + size + mtime_ns for all native `.so` libraries so rebuilding `libxtk.so` invalidates stale AOT execs."""
    cands: list[Path] = []
    env_lib = os.environ.get("XSOMA_TAIL_LIB", "")
    if env_lib:
        cands.append(Path(env_lib))
    for nm in ("libxtk.so", "libxsdev.so"):
        cands.append(repo_root / "native" / "bin" / nm)
    sim = getattr(xs, "sim", None)
    nb_ffi = getattr(sim, "nb_ffi", None)
    if nb_ffi is not None:
        for attr in ("lib_path", "so_path", "_lib_path"):
            p = getattr(nb_ffi, attr, None)
            if p:
                cands.append(Path(str(p)))
    out: dict[str, Any] = {}
    seen: set[Path] = set()
    for p in cands:
        rp = p.resolve() if p.exists() else p
        if rp in seen:
            continue
        seen.add(rp)
        fp = _file_fingerprint(p)
        if fp:
            out[str(p.name)] = fp
    return out


def _structural_cfg(cfg: Any) -> dict[str, Any]:
    if not is_dataclass(cfg):
        return {}
    return {f.name: getattr(cfg, f.name) for f in fields(cfg) if f.name not in _TRANSIENT_CFG}


def _env_signature() -> dict[str, str]:
    sig: dict[str, str] = {}
    for k, v in sorted(os.environ.items()):
        if k in _IGNORED_ENV:
            continue
        if k.startswith(("XS_", "XSOMA_", "XTK_")):
            sig[k] = v
    xf = _normalize_xla_flags(os.environ.get("XLA_FLAGS", ""))
    if xf:
        sig["XLA_FLAGS"] = xf
    for k in ("JAX_ENABLE_X64", "JAX_DEFAULT_MATMUL_PRECISION", "XS_CUATTR_ON"):
        if k in os.environ:
            sig[k] = os.environ[k]
    return sig


def _normalize_stablehlo(hlo_text: str) -> str:
    txt = _LOC_DEF_RE.sub("", hlo_text)
    txt = _LOC_RE.sub("", txt)
    txt = _INFO_RE.sub("", txt)
    txt = _MOD_RE.sub("module @fn", txt, count=1)
    return "\n".join(line.rstrip() for line in txt.splitlines() if line.strip())


def _stablehlo_merkle_digest(norm_text: str) -> str | None:
    """Alpha-invariant Merkle DAG digest of StableHLO functions (from XOmnia / Gamma Zero)."""
    reference = re.compile(r'@("[^"]*"|[\w.$-]+)')
    header, *chunks = re.split(r"(?m)^(?=  func\.func )", norm_text.rstrip().removesuffix("}"))
    if not chunks:
        return None
    names = [re.match(r'  func\.func (?:\w+ )?@("[^"]*"|[\w.$-]+)', chunk) for chunk in chunks]
    if not all(names) or "main" not in {name.group(1) for name in names}:
        return None
    functions = {name.group(1): chunk for name, chunk in zip(names, chunks)}
    callees = {name: (set(reference.findall(chunk)) & functions.keys()) - {name} for name, chunk in functions.items()}
    digests: dict[str, str] = {}
    while len(digests) < len(functions):
        ready = [name for name in functions if name not in digests and callees[name] <= digests.keys()]
        if not ready:
            return None
        for name in ready:
            body = reference.sub(
                lambda m: "@" + ("self" if m.group(1) == name else digests.get(m.group(1), m.group(1))),
                functions[name],
            )
            digests[name] = hashlib.sha256(body.encode("utf-8")).hexdigest()
    return hashlib.sha256((header + digests["main"]).encode("utf-8")).hexdigest()


def stablehlo_digest(hlo_text: str) -> str:
    norm = _normalize_stablehlo(hlo_text)
    merkle = _stablehlo_merkle_digest(norm)
    return merkle if merkle is not None else hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _argument_abi(args: tuple[Any, ...], static_argnums: tuple[int, ...] = ()) -> dict[str, Any]:
    static_set = set(static_argnums)
    dynamic_args = tuple(a for i, a in enumerate(args) if i not in static_set)
    static_vals = [(i, repr(args[i])) for i in sorted(static_set) if i < len(args)]
    leaves, tree = jax.tree.flatten((dynamic_args, {}))
    avals = [
        {"shape": list(av.shape), "dtype": str(av.dtype), "weak_type": bool(getattr(av, "weak_type", False))}
        for av in (jax.core.get_aval(v) for v in leaves)
    ]
    return {"input_tree_sha256": _tree_id_sha256(tree), "input_avals": avals, "static": static_vals}


def _executable_abi(stage: Any) -> dict[str, Any]:
    return {
        "input_tree_sha256": _tree_id_sha256(stage.in_tree),
        "output_tree_sha256": _tree_id_sha256(stage.out_tree),
        "input_avals": [
            {"shape": list(v.shape), "dtype": str(v.dtype), "weak_type": bool(getattr(v, "weak_type", False))}
            for v in jax.tree.leaves(stage.in_avals)
        ],
        "output_avals": [{"shape": list(v.shape), "dtype": str(v.dtype)} for v in jax.tree.leaves(stage.out_info)],
        "donate_argnums": list(stage.donate_argnums),
    }


def _prepare_runtime_targets(xs: Any = None) -> None:
    """Register native FFI handlers before deserializing a cached executable (Tier-1 hits skip tracing)."""
    if jax.default_backend() != "gpu":
        return
    if xs is not None:
        c = getattr(xs, "cfg", None)
        if c is not None:
            if getattr(c, "kin", 0) in (4, 5) and not getattr(xs, "tail_stub", False):
                from . import tailk

                tailk.available(xs)
            if getattr(c, "lnk", 0):
                from . import lnk

                lnk.available()
            if os.environ.get("XS_FUSED_WM_IN", "0") == "1" and not getattr(xs, "tail_stub", False):
                from . import wmink

                wmink.available()


_BASE_UNPICKLER = getattr(serialize_executable, "_JaxPjrtUnpickler", None) if serialize_executable is not None else None
if _BASE_UNPICKLER is not None and xla_client is not None:

    class _DeviceRemapUnpickler(_BASE_UNPICKLER):
        """Remap single- or multi-GPU device assignment IDs on executable reload across nodes."""

        def __init__(self, file_obj: io.BytesIO, saved_device_ids: tuple[int, ...], target_devices: list[Any]):
            super().__init__(file_obj, target_devices[0].client, target_devices)
            self.devices_by_id = dict(zip(saved_device_ids, target_devices, strict=True))

        def persistent_load(self, pid):
            if pid[0] != "exec":
                return super().persistent_load(pid)
            serialized, pos, fields_map = pid[1], 0, {}
            while pos < len(serialized):
                vals = []
                for _ in range(2):
                    val = shift = 0
                    while True:
                        byte = serialized[pos]
                        pos += 1
                        val |= (byte & 0x7F) << shift
                        shift += 7
                        if byte < 0x80:
                            break
                    vals.append(val)
                if vals[0] & 7 != 2:
                    raise ValueError("serialized executable fields must be length-delimited")
                fields_map[vals[0] >> 3] = serialized[pos : pos + vals[1]]
                pos += vals[1]
            options = xla_client.CompileOptions.ParseFromString(fields_map[2])
            assignment = options.device_assignment
            shape = (assignment.replica_count(), assignment.computation_count())
            expected = xla_client.DeviceAssignment.create(np.array(list(self.devices_by_id)).reshape(shape)).serialize()
            if assignment.serialize() != expected:
                raise ValueError("serialized executable device assignment differs from recorded devices")
            options.device_assignment = xla_client.DeviceAssignment.create(
                np.array([d.id for d in self.devices_by_id.values()]).reshape(shape)
            )
            return self.backend.deserialize_executable(serialized, executable_devices=self.execution_devices, compile_options=options)
else:
    _DeviceRemapUnpickler = None


def _deserialize_record(record: dict[str, Any], target_devices: list[Any], xs: Any = None):
    if serialize_executable is None:
        raise RuntimeError("JAX version lacks jax.experimental.serialize_executable")
    serialized = record["serialized_executable"]
    saved_ids = tuple(record.get("execution_device_ids", ()))
    target_ids = tuple(d.id for d in target_devices)
    _prepare_runtime_targets(xs)
    if saved_ids and saved_ids != target_ids:
        if _DeviceRemapUnpickler is None:
            raise RuntimeError("JAX version lacks _JaxPjrtUnpickler for device-ID remapping")
        unloaded, args_info, no_kwargs = _DeviceRemapUnpickler(io.BytesIO(serialized), saved_ids, target_devices).load()
        return jax.stages.Compiled(
            unloaded.load(), [], record["input_tree"].unflatten(args_info), record["output_tree"], no_kwargs=no_kwargs
        )
    return serialize_executable.deserialize_and_load(
        serialized, record["input_tree"], record["output_tree"], execution_devices=target_devices
    )


def clone_compiled_executable(compiled: Any, target_devices: list[Any] | None = None, xs: Any = None) -> Any:
    """Instantiate a second independent Compiled executable from `compiled` without XLA recompilation (AWL learn/learn2 dedup)."""
    if serialize_executable is None:
        return compiled
    try:
        serialized, in_tree, out_tree = serialize_executable.serialize(compiled)
        devs = list(target_devices) if target_devices is not None else list(compiled.runtime_executable().local_devices())
        _prepare_runtime_targets(xs)
        return serialize_executable.deserialize_and_load(serialized, in_tree, out_tree, execution_devices=devs)
    except Exception as err:
        print(f"[aot_cache] clone_compiled_executable fallback (sharing handle): {err!r}", flush=True)
        return compiled


def _atomic_write_pickle(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        with tmp.open("xb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_hardlink(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.{uuid.uuid4().hex}.lnk"
    try:
        os.link(src, tmp)
        os.replace(tmp, dst)
    except OSError:
        tmp.unlink(missing_ok=True)


def _record_binding_sha256(record: dict[str, Any]) -> str:
    keys = ("metadata", "serialized_sha256", "executable_abi", "execution_device_ids")
    return hashlib.sha256(_canonical_json({k: record[k] for k in keys})).hexdigest()


class AOTCache:
    """Two-tier serialized executable cache keyed on AST + native `.so` fingerprints (Tier 1) and StableHLO Merkle DAG (Tier 2)."""

    def __init__(
        self,
        cache_dir: str | Path,
        mode: str = "readwrite",
        xs: Any = None,
        cfg: Any = None,
        repo_root: Path = _REPO_ROOT,
        source_sha256: str | None = None,
    ):
        self.mode = _normalize_mode(mode)
        self.directory = Path(cache_dir).expanduser()
        self.repo_root = Path(repo_root).resolve()
        self.xs = xs
        self.trace_lock = threading.Lock()
        self.source_sha256 = source_sha256 if source_sha256 is not None else _cached_ast_sha256(self.repo_root)
        self.ffi_fp = _ffi_libs_fingerprint(self.repo_root, xs)
        self.struct_cfg = _structural_cfg(cfg)
        self.env_sig = _env_signature()
        self.pkg_vers = {"jax": jax.__version__, "jaxlib": jaxlib.__version__}
        for pkg in ("numpy", "mujoco", "warp-lang"):
            try:
                self.pkg_vers[pkg] = importlib.metadata.version(pkg)
            except importlib.metadata.PackageNotFoundError:
                pass
        if self.mode != "off":
            self.directory.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls, xs: Any = None, cfg: Any = None) -> AOTCache | None:
        mode = _normalize_mode(os.environ.get("XSOMA_AOT_CACHE", "0"))
        if mode == "off" or serialize_executable is None:
            return None
        cache_dir = os.environ.get("XSOMA_AOT_CACHE_DIR", "")
        if not cache_dir:
            xdg = os.environ.get("XDG_CACHE_HOME", "")
            base = Path(xdg) / "xsoma" if xdg else Path.home() / ".cache" / "xsoma"
            cache_dir = str(base / "aot_v1")
        return cls(cache_dir=cache_dir, mode=mode, xs=xs, cfg=cfg)

    def _target_devices(self, spec: AOTSpec) -> list[Any]:
        return list(spec.target_devices) if spec.target_devices else [jax.local_devices()[0]]

    def _metadata(self, spec: AOTSpec, target_devices: list[Any]) -> dict[str, Any]:
        dev = target_devices[0]
        return {
            "schema_v": SCHEMA_VERSION,
            "name": spec.cache_name or spec.name,
            "ast_sha256": self.source_sha256,
            "ffi_fp": self.ffi_fp,
            "structural_cfg": self.struct_cfg,
            "arg_abi": _argument_abi(spec.args, spec.static_argnums),
            "compile_kwargs": spec.compile_kwargs or {},
            "device_kind": getattr(dev, "device_kind", str(dev)),
            "device_count": len(target_devices),
            "local_platform_versions": [str(getattr(getattr(d, "client", None), "platform_version", "")) for d in target_devices],
            "env_flags": self.env_sig,
            "pkg_vers": self.pkg_vers,
        }

    def _tier1_path(self, metadata: dict[str, Any]) -> tuple[Path, str]:
        key = hashlib.sha256(_canonical_json(metadata)).hexdigest()
        return self.directory / "exec" / f"{metadata['name']}_{key[:24]}.aot", key

    def _program_key_and_path(self, metadata: dict[str, Any], lowered: Any) -> tuple[str | None, Path | None]:
        compile_args = getattr(getattr(lowered, "_lowering", None), "compile_args", {})
        if compile_args.get("host_callbacks"):
            return None, None
        payload = {
            "schema_v": SCHEMA_VERSION,
            "stablehlo_sha256": stablehlo_digest(lowered.as_text()),
            "executable_abi": _executable_abi(lowered),
            "compile_kwargs": metadata["compile_kwargs"],
            "device_kind": metadata["device_kind"],
            "device_count": metadata["device_count"],
            "local_platform_versions": metadata["local_platform_versions"],
            "xla_flags": metadata["env_flags"].get("XLA_FLAGS", ""),
            "pkg_vers": metadata["pkg_vers"],
            "ffi_fp": metadata["ffi_fp"],
        }
        pkey = hashlib.sha256(_canonical_json(payload)).hexdigest()
        return pkey, self.directory / "programs" / f"{pkey}.aot"

    def _load_file(
        self,
        path: Path,
        target_devices: list[Any],
        arg_abi: dict[str, Any],
        expected_key: str | None = None,
        expected_program_key: str | None = None,
        lowered: Any = None,
    ) -> tuple[Any | None, dict[str, Any] | None]:
        if not path.is_file():
            return None, None
        try:
            with path.open("rb") as f:
                record = pickle.load(f)
            if record.get("schema_v") != SCHEMA_VERSION:
                raise ValueError("schema mismatch")
            if expected_key is not None and record.get("cache_key") != expected_key:
                raise ValueError("tier1 key mismatch")
            if expected_program_key is not None and record.get("program_key") != expected_program_key:
                raise ValueError("tier2 key mismatch")
            serialized = record["serialized_executable"]
            if record.get("serialized_sha256") != hashlib.sha256(serialized).hexdigest():
                raise ValueError("serialized checksum mismatch")
            if record.get("binding_sha256") != _record_binding_sha256(record):
                raise ValueError("binding checksum mismatch")
            abi = record["executable_abi"]
            if expected_program_key is None and record.get("arg_abi") != arg_abi:
                raise ValueError("arg ABI mismatch")
            if lowered is not None and _executable_abi(lowered) != abi:
                raise ValueError("lowered ABI mismatch")
            compiled = _deserialize_record(record, target_devices, xs=self.xs)
            if _executable_abi(compiled) != abi:
                raise ValueError("restored ABI mismatch")
            return compiled, record
        except Exception as err:
            if self.mode == "readonly":
                raise RuntimeError(f"Failed to load required AOT artifact {path}: {err}") from err
            print(f"[aot_cache] rejected {path.name}: {err!r}", flush=True)
            return None, None

    def _save_record(
        self,
        spec: AOTSpec,
        metadata: dict[str, Any],
        t1_path: Path,
        t1_key: str,
        compiled: Any,
        program_key: str | None = None,
        program_path: Path | None = None,
        source_record: dict[str, Any] | None = None,
        stat_spec: dict[str, Any] | None = None,
    ) -> Any:
        if self.mode not in ("readwrite", "refresh"):
            return compiled
        arg_abi = metadata["arg_abi"]
        if source_record is None:
            try:
                serialized, in_tree, out_tree = serialize_executable.serialize(compiled)
            except Exception as err:
                print(f"[aot_cache] serialize skipped for {spec.name}: {err!r}", flush=True)
                return compiled
            exec_ids = tuple(d.id for d in compiled.runtime_executable().local_devices())
            record = {
                "schema_v": SCHEMA_VERSION,
                "cache_key": t1_key,
                "metadata": metadata,
                "arg_abi": arg_abi,
                "serialized_sha256": hashlib.sha256(serialized).hexdigest(),
                "serialized_executable": serialized,
                "execution_device_ids": exec_ids,
                "input_tree": in_tree,
                "output_tree": out_tree,
                "executable_abi": _executable_abi(compiled),
                "program_key": program_key,
                "stat_spec": dict(stat_spec) if stat_spec else {},
            }
        else:
            record = {
                **source_record,
                "cache_key": t1_key,
                "metadata": metadata,
                "arg_abi": arg_abi,
                "stat_spec": dict(stat_spec) if stat_spec else dict(source_record.get("stat_spec") or {}),
            }
        record["binding_sha256"] = _record_binding_sha256(record)
        try:
            _atomic_write_pickle(t1_path, record)
            if source_record is None and program_path is not None:
                _atomic_hardlink(t1_path, program_path)
            return compiled
        except Exception as err:
            t1_path.unlink(missing_ok=True)
            print(f"[aot_cache] save skipped for {spec.name}: {err!r}", flush=True)
            return compiled

    def _restore_stat_spec(self, record: dict[str, Any] | None) -> None:
        if self.xs is not None and record is not None:
            ss = record.get("stat_spec")
            dst = getattr(self.xs, "stat_spec", None)
            if ss and isinstance(dst, dict):
                dst.update(ss)

    def compile_specs(self, specs: list[AOTSpec]) -> list[Any]:
        """Resolve AOTSpecs via Tier 1 -> Tier 2 -> in-batch dedup -> LPT parallel compile."""
        t0 = time.perf_counter()
        results: list[Any] = [None] * len(specs)
        jobs: list[tuple[int, AOTSpec, dict[str, Any], Path, str, list[Any], str | None, Path | None, Any, int, dict[str, Any]]] = []
        pending_by_pkey: dict[str, int] = {}
        dups: dict[int, list[tuple[int, AOTSpec, dict[str, Any], Path, str, list[Any], str, Path, Any, dict[str, Any]]]] = {}
        n_t1 = n_t2 = n_comp = 0

        for idx, spec in enumerate(specs):
            devs = self._target_devices(spec)
            meta = self._metadata(spec, devs)
            t1_path, t1_key = self._tier1_path(meta)
            if self.mode != "refresh":
                th0 = time.perf_counter()
                compiled, rec = self._load_file(t1_path, devs, meta["arg_abi"], expected_key=t1_key)
                if compiled is not None:
                    self._restore_stat_spec(rec)
                    print(f"[aot_cache] {spec.name}: tier1_hit={time.perf_counter() - th0:.2f}s", flush=True)
                    results[idx] = compiled
                    n_t1 += 1
                    continue
                if self.mode == "readonly":
                    raise FileNotFoundError(f"Missing AOT artifact for {spec.name}: {t1_path}")

            prog_stat_spec: dict[str, Any] = {}
            with self.trace_lock:
                xs_ss = getattr(self.xs, "stat_spec", None) if self.xs is not None else None
                if isinstance(xs_ss, dict):
                    saved_ss = dict(xs_ss)
                    xs_ss.clear()
                    try:
                        lowered = spec.fn.lower(*spec.args)
                        prog_stat_spec = dict(xs_ss)
                    finally:
                        merged = dict(saved_ss)
                        merged.update(xs_ss)
                        xs_ss.clear()
                        xs_ss.update(merged)
                else:
                    lowered = spec.fn.lower(*spec.args)
            try:
                hlo_len = len(lowered.as_text())
            except Exception:
                hlo_len = 0
            pkey = ppath = None
            if self.mode in ("readwrite", "refresh"):
                pkey, ppath = self._program_key_and_path(meta, lowered)
            if self.mode == "readwrite" and pkey is not None and ppath is not None and ppath.is_file():
                t20 = time.perf_counter()
                compiled, prec = self._load_file(ppath, devs, meta["arg_abi"], expected_program_key=pkey, lowered=lowered)
                if compiled is not None and prec is not None:
                    self._save_record(spec, meta, t1_path, t1_key, compiled, pkey, ppath, source_record=prec, stat_spec=prog_stat_spec)
                    self._restore_stat_spec(prec)
                    print(f"[aot_cache] {spec.name}: tier2_hit={time.perf_counter() - t20:.2f}s", flush=True)
                    results[idx] = compiled
                    n_t2 += 1
                    continue

            if pkey is not None and ppath is not None and pkey in pending_by_pkey:
                dups.setdefault(pending_by_pkey[pkey], []).append((idx, spec, meta, t1_path, t1_key, devs, pkey, ppath, lowered, prog_stat_spec))
                continue
            job_i = len(jobs)
            if pkey is not None and ppath is not None:
                pending_by_pkey[pkey] = job_i
            jobs.append((idx, spec, meta, t1_path, t1_key, devs, pkey, ppath, lowered, hlo_len, prog_stat_spec))

        if jobs:
            order = sorted(range(len(jobs)), key=lambda j: (-jobs[j][9], j))
            n_w = max(1, min(compile_workers(), len(jobs)))

            def _do_one(j: int):
                idx, spec, meta, t1_path, t1_key, devs, pkey, ppath, lowered, _, prog_stat_spec = jobs[j]
                kw = spec.compile_kwargs or {}
                tc0 = time.perf_counter()
                for attempt in range(3):
                    try:
                        comp = lowered.compile(**kw)
                        break
                    except Exception as err:
                        if attempt == 2 or not _TRANSIENT_COMPILE_RE.search(str(err)):
                            raise
                        print(f"[compile] retry {attempt + 2}/3 for {spec.name}: {err!r}", flush=True)
                        time.sleep(15 * (attempt + 1))
                c_dt = time.perf_counter() - tc0
                self._save_record(spec, meta, t1_path, t1_key, comp, pkey, ppath, stat_spec=prog_stat_spec)
                print(f"[aot_cache] {spec.name}: compile={c_dt:.1f}s", flush=True)
                return j, idx, comp

            with concurrent.futures.ThreadPoolExecutor(n_w) as pool:
                for fut in concurrent.futures.as_completed([pool.submit(_do_one, j) for j in order]):
                    j, idx, comp = fut.result()
                    results[idx] = comp
                    n_comp += 1
                    for d_idx, d_spec, d_meta, d_t1_path, d_t1_key, d_devs, d_pkey, d_ppath, d_lowered, d_stat_spec in dups.get(j, ()):
                        d_comp, d_rec = self._load_file(d_ppath, d_devs, d_meta["arg_abi"], expected_program_key=d_pkey, lowered=d_lowered)
                        if d_comp is not None and d_rec is not None:
                            self._save_record(d_spec, d_meta, d_t1_path, d_t1_key, d_comp, d_pkey, d_ppath, source_record=d_rec, stat_spec=d_stat_spec)
                            results[d_idx] = d_comp
                            n_t2 += 1
                            print(f"[aot_cache] {d_spec.name}: in_batch_tier2_hit=ok", flush=True)
                        else:
                            d_fb = d_lowered.compile(**(d_spec.compile_kwargs or {}))
                            self._save_record(d_spec, d_meta, d_t1_path, d_t1_key, d_fb, d_pkey, d_ppath, stat_spec=d_stat_spec)
                            results[d_idx] = d_fb
                            n_comp += 1

        print(f"[aot_cache] tier1={n_t1} tier2={n_t2} compiled={n_comp} ({time.perf_counter() - t0:.1f}s)", flush=True)
        return results
