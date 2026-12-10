#!/usr/bin/env python
"""
Offline Verification & Simulation Suite for `notebooks/OCT2017_E1_MedImageInsight_RunAll.ipynb`.

Validates:
  1. Notebook JSON schema, cell counts, and clean outputs.
  2. Python AST/compile checks for all code cells and zero interactive `input()` calls.
  3. Execution-order & undefined-variable audit top-to-bottom across all code cells.
  4. Configuration consistency and scientific protocol preservation.
  5. Two-stage automatic gate (locked before preflight, fails closed on preflight error, unlocks only on pass).
  6. MedImageInsight persistent cache reuse & corrupt-checkpoint rejection (mocked Hub).
  7. Nested dataset discovery + restartable `DiskMemmapUint8Cache` + metadata/tensor equivalence.
  8. Exact 4-step gradient accumulation arithmetic & optimizer/scheduler/logging parity.
  9. Non-interactive `EXISTING_EXPERIMENT_POLICY="auto"` across fresh / pre-eval OOM resume / completed / incompatible / orphan-archive runs.
 10. Disk-budget check, ZIP inclusion/exclusion filter, and source/E0 immutability.
"""

from __future__ import annotations

import ast
import builtins
import hashlib
import json
import os
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
import types
import warnings
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SRC_E1_NB = REPO_ROOT / "notebooks" / "OCT2017_E1_MedImageInsight.ipynb"
RUNALL_NB = REPO_ROOT / "notebooks" / "OCT2017_E1_MedImageInsight_RunAll.ipynb"

from models.medimageinsight_e2ad import (  # noqa: E402
    CONFIG_RELATIVE_PATH,
    HF_CHECKPOINT_SHA256,
    HF_REVISION,
    UPSTREAM_DAVIT_RELATIVE_PATH,
    UPSTREAM_REGISTRY_RELATIVE_PATH,
    WEIGHTS_RELATIVE_PATH,
    prepare_verified_medimageinsight_cache,
)
from tools.preflight_medimageinsight_e2ad import run_e1_notebook_preflight  # noqa: E402
from tools.test_e1_medimageinsight_interface import _build_synthetic_snapshot  # noqa: E402


def _load_nb_cells() -> list[dict]:
    nb = json.loads(RUNALL_NB.read_text(encoding="utf-8"))
    assert isinstance(nb, dict) and "cells" in nb and "metadata" in nb
    assert nb.get("nbformat", 4) == 4
    return nb["cells"]


def test_1_and_2_notebook_json_and_compile() -> list[dict]:
    cells = _load_nb_cells()
    assert len(cells) == 35, f"Expected 35 cells, got {len(cells)}"
    code_cells = [c for c in cells if c["cell_type"] == "code"]
    assert len(code_cells) == 19, f"Expected 19 code cells, got {len(code_cells)}"

    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always", SyntaxWarning)
        for idx, cell in enumerate(cells):
            if cell["cell_type"] != "code":
                continue
            assert cell.get("execution_count") is None, f"Cell {idx} has stale execution_count"
            assert not cell.get("outputs"), f"Cell {idx} has leftover outputs"
            src = "".join(cell["source"])
            ast.parse(src, filename=f"{RUNALL_NB.name}#cell_{idx}")
            compile(src, f"{RUNALL_NB.name}#cell_{idx}", "exec")
            # Ensure no interactive input() prompt exists anywhere in Run-All execution code
            for node in ast.walk(ast.parse(src)):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "input":
                    raise AssertionError(f"Interactive input() found in Cell {idx}")

    syn_warns = [str(w.message) for w in wrec if issubclass(w.category, SyntaxWarning)]
    assert not syn_warns, f"Unexpected SyntaxWarnings in notebook: {syn_warns}"
    print("[PASS] Test 1-2: Notebook JSON, outputs cleared, AST/compile & no-input() check")
    return cells


def _extract_target_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    if isinstance(node, ast.Name):
        names.add(node.id)
    elif isinstance(node, (ast.Tuple, ast.List)):
        for elt in node.elts:
            names.update(_extract_target_names(elt))
    elif isinstance(node, ast.Starred):
        names.update(_extract_target_names(node.value))
    return names


class _CellTopLevelVisitor(ast.NodeVisitor):
    """Track module/top-level defined names and check unresolved free variables in execution order."""

    def __init__(self, known_globals: set[str]):
        self.defined: set[str] = set(known_globals)
        self.scope_stack: list[set[str]] = []
        self.undefined_loads: list[tuple[int, str]] = []

    def _is_bound(self, name: str) -> bool:
        if name in self.defined:
            return True
        return any(name in sc for sc in self.scope_stack)

    def _bind(self, name: str) -> None:
        if self.scope_stack:
            self.scope_stack[-1].add(name)
        else:
            self.defined.add(name)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._bind(alias.asname or alias.name.split(".")[0])

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            if alias.name != "*":
                self._bind(alias.asname or alias.name)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._bind(node.name)
        # Evaluate defaults and annotations in enclosing scope BEFORE entering function body
        for dec in node.decorator_list:
            self.visit(dec)
        for d in list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]:
            self.visit(d)
        all_args = (
            list(node.args.posonlyargs)
            + list(node.args.args)
            + ([node.args.vararg] if node.args.vararg else [])
            + list(node.args.kwonlyargs)
            + ([node.args.kwarg] if node.args.kwarg else [])
        )
        for a in all_args:
            if a.annotation is not None:
                self.visit(a.annotation)
        if node.returns is not None:
            self.visit(node.returns)

        fn_locals = {a.arg for a in all_args}
        # Pre-collect assigned locals inside function body (Python lexical scoping rule)
        for sub in ast.walk(ast.Module(body=node.body, type_ignores=[])):
            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if sub is not node:
                    fn_locals.add(sub.name)
            elif isinstance(sub, ast.Assign):
                for t in sub.targets:
                    fn_locals.update(_extract_target_names(t))
            elif isinstance(sub, (ast.AugAssign, ast.AnnAssign)) and sub.target is not None:
                fn_locals.update(_extract_target_names(sub.target))
            elif isinstance(sub, ast.For):
                fn_locals.update(_extract_target_names(sub.target))
            elif isinstance(sub, ast.With):
                for item in sub.items:
                    if item.optional_vars is not None:
                        fn_locals.update(_extract_target_names(item.optional_vars))
            elif isinstance(sub, ast.ExceptHandler) and sub.name:
                fn_locals.add(sub.name)
            elif isinstance(sub, (ast.Import, ast.ImportFrom)):
                for alias in sub.names:
                    fn_locals.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(sub, ast.NamedExpr):
                fn_locals.add(sub.target.id)

        self.scope_stack.append(fn_locals)
        for stmt in node.body:
            self.visit(stmt)
        self.scope_stack.pop()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._bind(node.name)
        for b in node.bases:
            self.visit(b)
        for kw in node.keywords:
            self.visit(kw.value)
        cls_scope: set[str] = set()
        self.scope_stack.append(cls_scope)
        for stmt in node.body:
            self.visit(stmt)
        self.scope_stack.pop()

    def _visit_comp(self, generators: list[ast.comprehension], elts: list[ast.AST]) -> None:
        comp_locals: set[str] = set()
        for idx, gen in enumerate(generators):
            # Outermost iter evaluated outside comprehension scope
            if idx == 0:
                self.visit(gen.iter)
            comp_locals.update(_extract_target_names(gen.target))
        self.scope_stack.append(comp_locals)
        for idx, gen in enumerate(generators):
            if idx > 0:
                self.visit(gen.iter)
            for cond in gen.ifs:
                self.visit(cond)
        for e in elts:
            self.visit(e)
        self.scope_stack.pop()

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_comp(node.generators, [node.elt])

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._visit_comp(node.generators, [node.elt])

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._visit_comp(node.generators, [node.elt])

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_comp(node.generators, [node.key, node.value])

    def visit_Lambda(self, node: ast.Lambda) -> None:
        all_args = (
            list(node.args.posonlyargs)
            + list(node.args.args)
            + ([node.args.vararg] if node.args.vararg else [])
            + list(node.args.kwonlyargs)
            + ([node.args.kwarg] if node.args.kwarg else [])
        )
        lam_locals = {a.arg for a in all_args}
        self.scope_stack.append(lam_locals)
        self.visit(node.body)
        self.scope_stack.pop()

    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        for t in node.targets:
            for name in _extract_target_names(t):
                self._bind(name)
            self.visit(t)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.visit(node.annotation)
        if node.value is not None:
            self.visit(node.value)
        for name in _extract_target_names(node.target):
            self._bind(name)

    def visit_For(self, node: ast.For) -> None:
        self.visit(node.iter)
        for name in _extract_target_names(node.target):
            self._bind(name)
        for s in node.body + node.orelse:
            self.visit(s)

    def visit_With(self, node: ast.With) -> None:
        for item in node.items:
            self.visit(item.context_expr)
            if item.optional_vars is not None:
                for name in _extract_target_names(item.optional_vars):
                    self._bind(name)
        for s in node.body:
            self.visit(s)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.type is not None:
            self.visit(node.type)
        if node.name:
            self._bind(node.name)
        for s in node.body:
            self.visit(s)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load) and not self._is_bound(node.id):
            self.undefined_loads.append((node.lineno, node.id))


def test_3_execution_order_and_undefined_names(cells: list[dict]) -> None:
    known = set(dir(builtins)) | {"__name__", "__file__"}
    visitor = _CellTopLevelVisitor(known)
    all_missing = []
    for idx, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        tree = ast.parse(src)
        before = len(visitor.undefined_loads)
        visitor.visit(tree)
        for lineno, name in visitor.undefined_loads[before:]:
            all_missing.append(f"Cell {idx} L{lineno}: undefined name '{name}'")

    assert not all_missing, "Undefined names or out-of-order definitions detected:\n  " + "\n  ".join(all_missing)

    # Also verify HF cache env vars are configured in Cell 2 BEFORE Cell 4/15 HF usage
    c2 = "".join(cells[2]["source"])
    assert "os.environ[\"HF_HOME\"]" in c2 and "os.environ[\"HF_HUB_CACHE\"]" in c2
    assert c2.index("HF_HUB_CACHE") < c2.index("import torchvision")
    print("[PASS] Test 3: Top-to-bottom AST execution-order & undefined-variable audit (0 errors across all 19 code cells)")


def test_4_config_consistency(cells: list[dict]) -> None:
    c4 = "".join(cells[4]["source"])
    c22 = "".join(cells[22]["source"])
    assert 'EXECUTION_MODE = "strict"' in c4
    assert "AUTO_TRAIN_AFTER_PREFLIGHT = True" in c4
    assert "RUN_TRAINING = False" in c4
    assert "PREFLIGHT_PASSED = False" in c4
    assert "TRAINING_STARTED = False" in c4
    assert "TRAINING_COMPLETED = False" in c4
    assert 'EXISTING_EXPERIMENT_POLICY = "auto"' in c4
    assert "GLOBAL_BATCH_SIZE = 32" in c4
    assert "MICRO_BATCH_SIZE = 8" in c4
    assert "GRAD_ACCUM_STEPS = 4" in c4
    assert "INITIAL_EVAL_BATCH_SIZE = 8" in c4
    assert '"eval_candidate_batches": [8, 4, 2]' in c4
    assert '"num_train_iter": 2000' in c4
    assert '"num_eval_iter": 100' in c4
    assert '"lr_decoder": 5e-4' in c4
    assert '"lr_encoder": 1e-5' in c4
    assert '"amap_reduction": "max"' in c4
    assert '"encoder_freeze_first_stages": 0' in c4
    assert '"encoder_gradient_checkpointing": True' in c4
    assert '"bn_pretrain": True' in c4
    assert '"amp": mode_amp' in c4

    for rk in ("micro_batch_size", "grad_accum_steps", "batch_size", "backbone", "encoder_revision", "encoder_checkpoint_revision", "encoder_checkpoint_sha256"):
        assert f'"{rk}"' in c22, f"Missing {rk} in CRITICAL_RESUME_KEYS"
    print("[PASS] Test 4: Configuration & CRITICAL_RESUME_KEYS consistency verified")


def test_5_two_stage_gate_and_preflight(cells: list[dict]) -> None:
    c26 = "".join(cells[26]["source"])
    c28 = "".join(cells[28]["source"])
    assert "assert RUN_TRAINING is False" in c26
    assert "eval_candidate_batches=eval_probe_cands" in c26
    assert "if not E1_PREFLIGHT_REPORT.get(\"all_checks_passed\"):" in c26
    assert "PREFLIGHT_PASSED = True" in c26 and "RUN_TRAINING = True" in c26
    assert "assert PREFLIGHT_PASSED" in c28 and "assert RUN_TRAINING" in c28

    # Run real CPU preflight with synthetic snapshot including eval_candidate_batches=(8,4,2)
    with tempfile.TemporaryDirectory() as tmp:
        snap = _build_synthetic_snapshot(Path(tmp) / "snap")
        preflight_out = Path(tmp) / "logs" / "oct2017_e1_preflight.json"
        rep = run_e1_notebook_preflight(
            input_size=256,
            bn_pretrain=True,
            lr_decoder=5e-4,
            lr_encoder=1e-5,
            weight_decay=1e-4,
            grad_clip=1.0,
            snapshot_root=str(snap),
            pretrained=False,
            freeze_first_stages=0,
            gradient_checkpointing=False,
            target_global_bs=32,
            use_amp=False,
            verify_checkpoint_hash=False,
            git_provenance={"branch": "research/e1-medimageinsight", "head_commit": "test"},
            gate_audit={"run_training_flag_before_preflight": False},
            output_json_paths=[str(preflight_out)],
            train_candidate_batches=(8, 4, 2),
            eval_candidate_batches=(8, 4, 2),
            amap_reduction="max",
        )
        assert rep["all_checks_passed"] is True
        assert all(rep["model_checks"].values()), f"Failed model checks: {rep['model_checks']}"
        assert rep["tested_train_batches"] == [8, 4, 2]
        assert rep["tested_eval_batches"] == [8, 4, 2]
        assert rep["eval_recommendation"]["eval_probe_passed"] is True
        assert preflight_out.is_file() and preflight_out.stat().st_size > 0
    print("[PASS] Test 5: Two-stage gate & training+eval preflight verified cleanly")


def test_6_medimageinsight_cache_reuse_and_corrupt_rejection() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        hub_cache = Path(tmp) / "hf_cache" / "hub"
        snap_dir = hub_cache / "models--lion-ai--MedImageInsights" / "snapshots" / HF_REVISION
        snap_dir.mkdir(parents=True, exist_ok=True)
        for rel in (CONFIG_RELATIVE_PATH, UPSTREAM_DAVIT_RELATIVE_PATH, UPSTREAM_REGISTRY_RELATIVE_PATH, WEIGHTS_RELATIVE_PATH):
            p = snap_dir / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"valid-stub-payload-123456")

        weights_p = snap_dir / WEIGHTS_RELATIVE_PATH
        valid_sha = hashlib.sha256(weights_p.read_bytes()).hexdigest()
        valid_size = weights_p.stat().st_size
        manifest_p = Path(tmp) / "hf_cache" / "medimageinsight_cache_manifest.json"

        fake_hf = types.ModuleType("huggingface_hub")
        fake_hf.snapshot_download = mock.Mock(side_effect=AssertionError("Must reuse local cache without Hub download"))

        with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}), \
             mock.patch("models.medimageinsight_e2ad.HF_CHECKPOINT_SHA256", valid_sha), \
             mock.patch("models.medimageinsight_e2ad.HF_CHECKPOINT_SIZE_BYTES", valid_size):
            rep = prepare_verified_medimageinsight_cache(
                cache_dir=str(hub_cache),
                revision=HF_REVISION,
                verify_checkpoint_hash=True,
                manifest_path=manifest_p,
            )
            assert rep["cache_status"] == "REUSED_EXISTING_CACHE"
            assert rep["actual_sha256"] == valid_sha
            assert rep["actual_size_bytes"] == valid_size
            assert manifest_p.is_file()
            assert fake_hf.snapshot_download.call_count == 0

        # Corrupt cached weights must be rejected explicitly
        weights_p.write_bytes(b"tampered-corrupt-bytes")
        try:
            with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}), \
                 mock.patch("models.medimageinsight_e2ad.HF_CHECKPOINT_SHA256", valid_sha), \
                 mock.patch("models.medimageinsight_e2ad.HF_CHECKPOINT_SIZE_BYTES", valid_size):
                prepare_verified_medimageinsight_cache(cache_dir=str(hub_cache), revision=HF_REVISION)
            raise AssertionError("Corrupt cached checkpoint should have been rejected")
        except RuntimeError as exc:
            assert "mismatch" in str(exc).lower()

        # Empty cache must trigger unauthenticated public download once and write manifest
        empty_cache = Path(tmp) / "fresh_hub_cache"
        dl_snap = empty_cache / "models--lion-ai--MedImageInsights" / "snapshots" / HF_REVISION
        dl_snap.mkdir(parents=True, exist_ok=True)
        for rel in (CONFIG_RELATIVE_PATH, UPSTREAM_DAVIT_RELATIVE_PATH, UPSTREAM_REGISTRY_RELATIVE_PATH, WEIGHTS_RELATIVE_PATH):
            p = dl_snap / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"valid-stub-payload-123456")

        def _fake_dl(**kw):
            if kw.get("local_files_only"):
                raise FileNotFoundError("not yet in local hub cache")
            return str(dl_snap)

        fresh_hf = types.ModuleType("huggingface_hub")
        fresh_hf.snapshot_download = mock.Mock(side_effect=_fake_dl)
        empty_no_snap = Path(tmp) / "empty_no_preexisting_dir"
        with mock.patch.dict(sys.modules, {"huggingface_hub": fresh_hf}), \
             mock.patch("models.medimageinsight_e2ad.HF_CHECKPOINT_SHA256", valid_sha), \
             mock.patch("models.medimageinsight_e2ad.HF_CHECKPOINT_SIZE_BYTES", valid_size):
            rep_dl = prepare_verified_medimageinsight_cache(
                cache_dir=str(empty_no_snap),
                revision=HF_REVISION,
                verify_checkpoint_hash=True,
                manifest_path=Path(tmp) / "fresh_manifest.json",
            )
            assert rep_dl["cache_status"] == "DOWNLOADED_FRESH"
            assert rep_dl["requires_hf_token"] is False
            assert fresh_hf.snapshot_download.call_count == 2
    print("[PASS] Test 6: MedImageInsight persistent cache reuse & corrupt rejection verified")


def _make_tiny_oct_dataset(root: Path, n_train: int = 8, n_per_eval_cls: int = 2) -> Path:
    rng = np.random.default_rng(0)
    folder_name = "OCT2017" if os.name == "nt" else "OCT2017 "
    ds_root = root / "nested_mount" / "kermany" / folder_name
    for sp in ("train", "val", "test"):
        for cls in ("NORMAL", "CNV", "DME", "DRUSEN"):
            d = ds_root / sp / cls
            d.mkdir(parents=True, exist_ok=True)
            cnt = n_train if (sp == "train" and cls == "NORMAL") else (0 if sp == "train" else n_per_eval_cls)
            for i in range(cnt):
                arr = rng.integers(0, 255, size=(64, 64), dtype=np.uint8)
                Image.fromarray(arr, mode="L").save(d / f"{cls}_{sp}_{i}.jpeg", format="JPEG")
    return ds_root


def _build_notebook_test_namespace(work_dir: Path, data_dir: Path, snap_root: Path, cells: list[dict], *, num_iter: int = 4, num_eval: int = 2, micro_bs: int = 2, accum: int = 2) -> dict:
    """Compile notebook definitions (Cells 2, 4, 6, 8, 10, 17, 20, 22, 24, 34 helpers) cleanly on CPU."""
    try:
        import albumentations as A
        from albumentations.pytorch.transforms import ToTensorV2
    except ImportError:
        class _Compose:
            def __init__(self, ops):
                self.ops = ops
            def __call__(self, image):
                x = image
                for op in self.ops:
                    x = op(x)
                return {"image": x}

        class _Resize:
            def __init__(self, h, w):
                self.h, self.w = h, w
            def __call__(self, x):
                return np.array(Image.fromarray(x).resize((self.w, self.h)))

        class _CenterCrop:
            def __init__(self, h, w):
                self.h, self.w = h, w
            def __call__(self, x):
                return x[: self.h, : self.w]

        class _Normalize:
            def __call__(self, x):
                arr = x.astype(np.float32) / 255.0
                mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
                std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
                return (arr - mean) / std

        class _Lambda:
            def __init__(self, image):
                self.fn = image
            def __call__(self, x):
                return self.fn(x)

        class _ToTensorV2:
            def __call__(self, x):
                return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))

        A = types.SimpleNamespace(
            Compose=_Compose,
            Resize=_Resize,
            CenterCrop=_CenterCrop,
            Normalize=_Normalize,
            Lambda=_Lambda,
            RandomRotate90=lambda: (lambda x: x),
        )
        ToTensorV2 = _ToTensorV2
    from models.edc import E2AD, SA

    out_root = work_dir / "E1_MedImageInsight_OCT2017"
    for sub in ["config", "checkpoints", "logs", "predictions", "metrics", "plots", "audit", "report"]:
        (out_root / sub).mkdir(parents=True, exist_ok=True)

    ns: dict = {
        "__builtins__": __builtins__,
        "os": os,
        "sys": sys,
        "gc": __import__("gc"),
        "json": json,
        "csv": __import__("csv"),
        "time": __import__("time"),
        "shutil": shutil,
        "hashlib": hashlib,
        "zipfile": zipfile,
        "random": __import__("random"),
        "datetime": __import__("datetime").datetime,
        "timezone": __import__("datetime").timezone,
        "Optional": __import__("typing").Optional,
        "SimpleNamespace": __import__("types").SimpleNamespace,
        "Counter": __import__("collections").Counter,
        "Image": Image,
        "tqdm": lambda it, *a, **k: it,
        "np": np,
        "pd": __import__("pandas"),
        "torch": torch,
        "nn": nn,
        "F": __import__("torch.nn.functional"),
        "A": A,
        "ToTensorV2": ToTensorV2,
        "E2AD": E2AD,
        "SA": SA,
        "WORKING_BASE": str(work_dir),
        "HF_CACHE_DIR": str(work_dir / "_hf_cache_medimageinsight"),
        "OUTPUT_ROOT": str(out_root),
        "GPU_COUNT": 0,
        "ENV_INFO": {"cpu_only_test": True},
        "DATA_DIR": str(data_dir),
        "MII_SNAPSHOT_ROOT": str(snap_root),
        "EXISTING_EXPERIMENT_POLICY": "auto",
        "PIPELINE_MODE": "disk",
        "ACTIVE_NUM_WORKERS": 0,
        "HF_REVISION": HF_REVISION,
        "HF_CHECKPOINT_REVISION": f"sha256:{HF_CHECKPOINT_SHA256}",
        "HF_CHECKPOINT_SHA256": HF_CHECKPOINT_SHA256,
    }
    ns["tqdm"] = type("TqdmStub", (), {
        "__call__": staticmethod(lambda it=None, *a, **k: types.SimpleNamespace(update=lambda *x: None, set_postfix=lambda *x: None, close=lambda: None) if it is None else it),
        "write": staticmethod(lambda *a, **k: None),
    })()

    # Replace tqdm function carefully so both tqdm(iterable) and tqdm(total=...) work
    class _TqdmObj:
        def __init__(self, it=None, *a, **k):
            self._it = it
        def __iter__(self):
            return iter(self._it)
        def update(self, *a, **k): pass
        def set_postfix(self, *a, **k): pass
        def close(self): pass
        @staticmethod
        def write(*a, **k): pass

    def _tqdm_fn(it=None, *a, **k):
        return _TqdmObj(it, *a, **k)
    _tqdm_fn.write = lambda *a, **k: None
    ns["tqdm"] = _tqdm_fn

    config_dict = {
        "execution_mode": "strict",
        "execution_mode_note": "CPU synthetic test",
        "grad_accum_equivalence_note": "test",
        "official_commit": "6df38c7449aee9c7c7fea5187d9a1e992ef80dd6",
        "dataset_name": "oct",
        "eval_split_subdirs": ["val", "test"],
        "train_samples_limit": 30000,
        "run_full_corruption_audit": False,
        "img_size": 256,
        "crop_size": 256,
        "imagenet_norm": True,
        "use_train_tta_transform": False,
        "experiment_variant": "E1_MedImageInsight",
        "model_name": "E2AD",
        "backbone": "medimageinsight_davit",
        "encoder_revision": HF_REVISION,
        "encoder_checkpoint_revision": f"sha256:{HF_CHECKPOINT_SHA256}",
        "encoder_checkpoint_sha256": HF_CHECKPOINT_SHA256,
        "encoder_freeze_first_stages": 0,
        "encoder_gradient_checkpointing": False,
        "encoder_input_size": 256,
        "encoder_pretrained": False,
        "bn_pretrain": True,
        "bn_momentum": 0.01,
        "alpha_aux": 0.5,
        "amap_reduction": "max",
        "num_train_iter": num_iter,
        "num_eval_iter": num_eval,
        "checkpoint_freq": num_eval,
        "batch_size": micro_bs * accum,
        "micro_batch_size": micro_bs,
        "grad_accum_steps": accum,
        "eval_batch_size": 4,
        "eval_use_data_parallel": False,
        "optim": "AdamW",
        "lr_decoder": 5e-4,
        "lr_encoder": 1e-5,
        "momentum": 0.9,
        "weight_decay": 1e-4,
        "grad_clip": 1.0,
        "lr_milestones": [1e10],
        "lr_gamma": 0.2,
        "num_warmup_steps": 0,
        "amp": False,
        "persistent_workers": False,
        "prefetch_factor": 2,
        "pin_memory": False,
        "gpu_ids": [],
        "use_data_parallel": False,
        "primary_device": "cpu",
        "seeds": [0],
    }
    ns["CONFIG"] = config_dict
    ns["cfg"] = types.SimpleNamespace(**config_dict)

    # Exec helper defs from Cells 6, 10, 17, 20, 22, 24 (trimmed of module-level dataset/training triggers)
    c6 = "".join(cells[6]["source"]).split("set_seed(cfg.seeds[0])")[0]
    c8 = "".join(cells[8]["source"]).split("DATA_DIR = resolve_oct_data_dir")[0]
    c10 = "".join(cells[10]["source"])
    c17 = "".join(cells[17]["source"])
    c20 = "".join(cells[20]["source"])
    c22 = "".join(cells[22]["source"])
    c24 = "".join(cells[24]["source"])
    c34_hdr = "".join(cells[34]["source"]).split("assert PREFLIGHT_PASSED")[0]

    for block in (c6, c8, c10, c17, c20, c22, c24, c34_hdr):
        exec(compile(block, "nb_helpers", "exec"), ns)

    ns["DISK_TRAIN_DSET"] = ns["AD_Dataset"](
        data_dir=str(data_dir), train=True, img_size=256, crop_size=256, split_subdirs=("val", "test")
    ).get_dset()
    ns["DISK_EVAL_DSET"] = ns["AD_Dataset"](
        data_dir=str(data_dir), train=False, img_size=256, crop_size=256, split_subdirs=("val", "test")
    ).get_dset()
    ns["ACTIVE_TRAIN_DSET"] = ns["DISK_TRAIN_DSET"]
    ns["ACTIVE_EVAL_DSET"] = ns["DISK_EVAL_DSET"]
    return ns


def test_7_nested_discovery_and_restartable_disk_cache(cells: list[dict]) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        data_dir = _make_tiny_oct_dataset(tmp_p, n_train=6, n_per_eval_cls=1)
        snap = _build_synthetic_snapshot(tmp_p / "snap")
        ns = _build_notebook_test_namespace(tmp_p / "work", data_dir, snap, cells)

        resolved = ns["resolve_oct_data_dir"]("/nonexistent/OCT2017 ", str(tmp_p))
        assert Path(resolved).resolve() == data_dir.resolve()

        cache_dir = str(tmp_p / "work" / "_oct2017_uint8_cache")
        fp_info = ns["compute_dataset_preproc_cache_key"]("fp123", ns["DISK_TRAIN_DSET"].img_paths, ns["DISK_EVAL_DSET"].img_paths)
        mm_tr, st1 = ns["build_disk_memmap_cache_for_dataset"](
            ns["DISK_TRAIN_DSET"], cache_dir, "train", fp_info, "disk cache test", chunk_size=2
        )
        assert st1 == "BUILT_DISK_CACHE"
        mm_tr.release()
        mm_tr2, st2 = ns["build_disk_memmap_cache_for_dataset"](
            ns["DISK_TRAIN_DSET"], cache_dir, "train", fp_info, "disk cache reuse", chunk_size=2
        )
        assert st2 == "REUSED_DISK_CACHE"
        cached_ds = ns["AD_Dataset"](data_dir=str(data_dir), train=True).get_dset(cached_uint8=mm_tr2)
        ver = ns["verify_cached_equivalence"](ns["DISK_TRAIN_DSET"], cached_ds, num_tensor_samples=6)
        assert ver["max_abs_diff_on_sampled"] == 0.0
        mm_tr2.release()
    print("[PASS] Test 7: Nested dataset resolution + restartable disk memmap uint8 cache & tensor equivalence")


def test_8_and_9_grad_accum_and_auto_resume_policies(cells: list[dict]) -> None:
    import gc
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        work = tmp_p / "work"
        data_dir = _make_tiny_oct_dataset(tmp_p, n_train=6, n_per_eval_cls=1)
        snap = _build_synthetic_snapshot(tmp_p / "snap")

        # 4 updates * grad_accum_steps=4 = 16 micro-batches (micro_bs=1 -> effective bs=4)
        ns = _build_notebook_test_namespace(work, data_dir, snap, cells, num_iter=4, num_eval=2, micro_bs=1, accum=4)
        out_root = Path(ns["OUTPUT_ROOT"])

        # Write Cell 26 preflight + Cell 4 config + Cell 8 audit beforehand (must NOT trigger false resume!)
        (out_root / "config" / "reproduction_config.json").write_text(json.dumps(ns["CONFIG"]), encoding="utf-8")
        (out_root / "audit" / "dataset_audit.json").write_text("{}", encoding="utf-8")
        (out_root / "logs" / "oct2017_e1_preflight.json").write_text("{}", encoding="utf-8")

        action0, _ = ns["resolve_existing_experiment_action"](
            str(out_root), "auto", current_config=ns["CONFIG"], expected_seed=0, target_num_iter=4
        )
        assert action0 == "fresh", f"Preflight/audit JSON must NOT look like prior training run (got {action0})"

        # Scenario B: Inject OOM inside evaluate_model at iter 2 -> latest_checkpoint must ALREADY be saved BEFORE eval!
        orig_eval = ns["evaluate_model"]
        eval_calls = {"count": 0}

        def _failing_eval_once(*args, **kwargs):
            eval_calls["count"] += 1
            if eval_calls["count"] == 1:
                raise torch.cuda.OutOfMemoryError("Simulated OOM during evaluation at iter 2")
            return orig_eval(*args, **kwargs)

        ns["evaluate_model"] = _failing_eval_once
        try:
            ns["run_e2ad_training"](seed=0, run_dir=str(out_root), num_train_iter=4, num_eval_iter=2, policy="auto")
            raise AssertionError("Expected simulated eval OOM")
        except torch.cuda.OutOfMemoryError:
            gc.collect()

        latest_p = out_root / "checkpoints" / "latest_checkpoint.pth"
        assert latest_p.is_file(), "latest_checkpoint.pth MUST be saved BEFORE evaluate_model() so OOM never loses 100 updates!"
        saved_meta = torch.load(latest_p, map_location="cpu", weights_only=False)
        assert saved_meta["completed_iter"] == 2
        del saved_meta

        # Now restore evaluate_model and run "auto" again -> auto-resumes from iter 2 -> finishes iter 4
        ns["evaluate_model"] = orig_eval
        action_res, _ = ns["resolve_existing_experiment_action"](
            str(out_root), "auto", current_config=ns["CONFIG"], expected_seed=0, target_num_iter=4
        )
        assert action_res == "resume"
        summary = ns["run_e2ad_training"](seed=0, run_dir=str(out_root), num_train_iter=4, num_eval_iter=2, policy="auto")
        assert summary["completed_iterations"] == 4
        assert (out_root / "checkpoints" / "final_checkpoint.pth").is_file()
        assert (out_root / "checkpoints" / "best_checkpoint.pth").is_file()

        tr_lines = (out_root / "logs" / "training_log.csv").read_text(encoding="utf-8").strip().splitlines()
        # header + 4 optimizer update rows (2 before OOM + 2 after resume)
        assert len(tr_lines) == 5, f"Expected 1 header + 4 update rows, got {len(tr_lines)}"
        jsonl_lines = (out_root / "logs" / "training_log.jsonl").read_text(encoding="utf-8").strip().splitlines()
        assert len(jsonl_lines) == 4

        # Scenario C: Completed run detection -> skip re-training without overwriting
        action_done, _ = ns["resolve_existing_experiment_action"](
            str(out_root), "auto", current_config=ns["CONFIG"], expected_seed=0, target_num_iter=4
        )
        assert action_done == "completed"
        summary_skip = ns["run_e2ad_training"](seed=0, run_dir=str(out_root), num_train_iter=4, num_eval_iter=2, policy="auto")
        assert summary_skip["resumed_or_completed_action"] == "completed"

        # Scenario D: Incompatible config -> fail loudly, never overwrite
        bad_cfg = dict(ns["CONFIG"])
        bad_cfg["lr_encoder"] = 9e-5
        try:
            ns["resolve_existing_experiment_action"](str(out_root), "auto", current_config=bad_cfg, expected_seed=0, target_num_iter=4)
            raise AssertionError("Incompatible checkpoint should raise ValueError")
        except ValueError as exc:
            assert "lr_encoder" in str(exc)

        # Scenario E: Partial orphan logs without valid checkpoints -> archive safely
        arch_root = work / "orphan_run"
        (arch_root / "logs").mkdir(parents=True, exist_ok=True)
        (arch_root / "logs" / "training_log.csv").write_text("iteration,loss_total\n1,3.5\n", encoding="utf-8")
        action_arch, arch_ctx = ns["resolve_existing_experiment_action"](
            str(arch_root), "auto", current_config=ns["CONFIG"], expected_seed=0, target_num_iter=4
        )
        assert action_arch == "fresh_archived"
        assert Path(arch_ctx["archived_to"]).is_dir()
        assert not (arch_root / "logs" / "training_log.csv").is_file()
        assert (Path(arch_ctx["archived_to"]) / "logs" / "training_log.csv").is_file()

        # Verify pure gradient accumulation linear equivalence on fixed eval/LayerNorm-style linear sum:
        # Compare 4 micro-batches of bs=1 vs 1 physical batch of bs=4 in eval() (deterministic, no BN batch shift)
        m_ref = ns["build_e2ad_model"](pretrained_encoder=False)
        m_acc = ns["build_e2ad_model"](pretrained_encoder=False)
        m_acc.load_state_dict(m_ref.state_dict())
        m_ref.eval()
        m_acc.eval()
        x4 = torch.randn(4, 3, 256, 256)
        m_ref.zero_grad(set_to_none=True)
        out4 = m_ref(x4)
        out4["loss"].mean().backward()

        m_acc.zero_grad(set_to_none=True)
        for mb in torch.split(x4, 1, dim=0):
            (m_acc(mb)["loss"].mean() / 4.0).backward()

        max_g_diff = max(
            float((p1.grad - p2.grad).abs().max().item())
            for p1, p2 in zip(m_ref.parameters(), m_acc.parameters())
            if p1.grad is not None and p2.grad is not None
        )
        assert max_g_diff < 1e-4, f"Gradient accumulation mismatch vs physical batch (eval mode): max_diff={max_g_diff}"
    print("[PASS] Test 8-9: 4-step grad accum equivalence + auto resume (fresh, pre-eval OOM survival, completed, incompatible, orphan archive)")


def test_10_disk_budget_zip_filters_and_e0_safety(cells: list[dict]) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        work = tmp_p / "work"
        data_dir = _make_tiny_oct_dataset(tmp_p, n_train=4, n_per_eval_cls=1)
        snap = _build_synthetic_snapshot(tmp_p / "snap")
        ns = _build_notebook_test_namespace(work, data_dir, snap, cells)
        fn_zip = ns["should_include_in_artifact_zip"]
        fn_disk = ns["check_training_disk_budget"]

        p_stats = {"total_all": 410_000_000, "total_trainable": 410_000_000}
        with mock.patch("shutil.disk_usage", return_value=types.SimpleNamespace(total=20*(1024**3), used=18*(1024**3), free=2*(1024**3))):
            try:
                fn_disk(str(work), p_stats)
                raise AssertionError("Insufficient disk space should fail before training")
            except RuntimeError as exc:
                assert "Insufficient disk space" in str(exc)

        with mock.patch("shutil.disk_usage", return_value=types.SimpleNamespace(total=40*(1024**3), used=10*(1024**3), free=30*(1024**3))):
            rep_ok = fn_disk(str(work), p_stats)
            assert rep_ok["sufficient"] is True

        # ZIP filters
        assert fn_zip("config/reproduction_config.json", 1024)[0] is True
        assert fn_zip("checkpoints/best_checkpoint.pth", 1_600_000_000)[0] is True
        assert fn_zip("checkpoints/final_checkpoint.pth", 1_600_000_000)[0] is True
        assert fn_zip("plots/roc_curve.png", 50_000)[0] is True
        assert fn_zip("predictions/test_predictions.csv", 12_000)[0] is True
        assert fn_zip("report/reproduction_report.md", 4_000)[0] is True
        assert fn_zip("checkpoints/latest_checkpoint.pth", 4_800_000_000)[0] is False
        assert fn_zip("checkpoints/final_checkpoint.pth.tmp", 100)[0] is False
        assert fn_zip("_hf_cache_medimageinsight/hub/medimageinsigt-v1.0.0.pt", 2_464_060_700)[0] is False
        assert fn_zip("_oct2017_uint8_cache/train_abc.dat", 5_000_000_000)[0] is False
        assert fn_zip("train/NORMAL/img.jpeg", 20_000)[0] is False
        assert fn_zip("recovery_archive_20260101T000000Z/logs/training_log.csv", 100)[0] is False

    # Verify source notebook & E0 baselines untouched in git
    assert SRC_E1_NB.is_file()
    status = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--", "baselines/", "basee/", str(SRC_E1_NB.relative_to(REPO_ROOT))],
        text=True,
    ).strip()
    assert not status, f"Protected baseline/source paths were modified: {status}"
    main_sha = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "main"], text=True).strip()
    assert main_sha == "b4cd89d25d467e52d37210c19dde537becc8504b", f"Unexpected main commit: {main_sha}"
    print("[PASS] Test 10: Disk-budget guard, ZIP include/exclude filters, and E0/source immutability verified")


def test_11_bootstrap_stale_same_repo_eviction(cells: list[dict]) -> None:
    """Verify Cell 4 unconditionally evicts stale cached modules even from the same repo path."""
    c4_src = "".join(cells[4]["source"])
    # Extract everything from `_bootstrap_e2ad_e1_repo` definition through its module-eviction block
    bootstrap_block = c4_src.split("def _bootstrap_e2ad_e1_repo(")[1].split("GIT_PROVENANCE = _bootstrap_e2ad_e1_repo()")[0]
    fn_code = "def _bootstrap_e2ad_e1_repo(" + bootstrap_block

    fake_stale = types.ModuleType("models.medimageinsight_e2ad")
    fake_stale.__file__ = str(REPO_ROOT / "models" / "medimageinsight_e2ad.py")
    assert not hasattr(fake_stale, "prepare_verified_medimageinsight_cache")

    ns: dict = {
        "__builtins__": __builtins__,
        "os": os,
        "sys": sys,
        "importlib": __import__("importlib"),
        "WORKING_BASE": str(REPO_ROOT.parent),
        "EXPECTED_E1_BRANCH": "research/e1-medimageinsight",
        "EXPECTED_E1_ANCHOR_COMMIT": "06f984e60141f900ca9561ced8bfabec961b05ec",
        "_verify_and_sync_e1_git_repo": lambda chosen, **kw: {
            "repo_dir": str(REPO_ROOT),
            "remote_url": "https://github.com/gnanadeep256/E2AD.git",
            "branch": "research/e1-medimageinsight",
            "head_commit": "06f984e60141f900ca9561ced8bfabec961b05ec",
            "provenance_verified": True,
        },
    }
    exec(compile(fn_code, "cell4_bootstrap", "exec"), ns)

    pkg_stubs = {
        pkg: types.ModuleType(pkg)
        for pkg in ("einops", "timm", "mup", "yaml", "safetensors", "huggingface_hub")
    }
    pkg_stubs["models.medimageinsight_e2ad"] = fake_stale

    with mock.patch.dict(sys.modules, pkg_stubs):
        prov = ns["_bootstrap_e2ad_e1_repo"]()
        assert prov["provenance_verified"] is True
        import importlib
        reloaded = importlib.import_module("models.medimageinsight_e2ad")
        assert hasattr(reloaded, "prepare_verified_medimageinsight_cache")
        from models.medimageinsight_e2ad import prepare_verified_medimageinsight_cache as _fn
        assert callable(_fn)
    print("[PASS] Test 11: Cell 4 unconditionally evicts stale same-path sys.modules cache after repo sync")


def main() -> None:
    cells = test_1_and_2_notebook_json_and_compile()
    test_3_execution_order_and_undefined_names(cells)
    test_4_config_consistency(cells)
    test_5_two_stage_gate_and_preflight(cells)
    test_6_medimageinsight_cache_reuse_and_corrupt_rejection()
    test_7_nested_discovery_and_restartable_disk_cache(cells)
    test_8_and_9_grad_accum_and_auto_resume_policies(cells)
    test_10_disk_budget_zip_filters_and_e0_safety(cells)
    test_11_bootstrap_stale_same_repo_eviction(cells)
    print("[ALL OCT2017 RUN-ALL NOTEBOOK TESTS PASSED]")


if __name__ == "__main__":
    main()
