# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Transactional acquisition of an ElasticKV restore's CPU source.

The native allocator may evict a demoted pair's CPU FULL backing at any time, and the
invalidation feedback only reaches the scheduler after a round trip through the worker,
so a restore intent can name a store hash that is already gone. prepare_load() assumes
every block is present: it raises KeyError on the missing one *after* having taken a
reference on the earlier blocks of the same batch, which both kills EngineCore and leaks
the reference. prepare_load_if_present() is the all-or-nothing form used by the restore
path.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_isolated():
    """Load abstract/backend/lru_manager standing alone, leaving sys.modules as found.

    These three modules need only vllm.v1.core.kv_cache_utils.BlockHash, so they are
    loaded against placeholder packages which are removed again afterwards: a regression
    test must not leave a half-built `vllm` package behind for the rest of the session.
    """
    injected: list[str] = []

    def _put(name: str, module):
        if name not in sys.modules:
            sys.modules[name] = module
            injected.append(name)
        return sys.modules[name]

    def _placeholder(name: str, is_package: bool):
        module = importlib.util.module_from_spec(
            importlib.util.spec_from_loader(name, loader=None)
        )
        if is_package:
            module.__path__ = []  # type: ignore[attr-defined]
        return module

    def _load(name: str, relative: str):
        spec = importlib.util.spec_from_file_location(name, REPO_ROOT / relative)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        _put(name, module)
        spec.loader.exec_module(module)
        return module

    try:
        for package in ("vllm", "vllm.v1", "vllm.v1.core", "vllm.v1.kv_offload"):
            _put(package, _placeholder(package, is_package=True))
        kv_cache_utils = _placeholder("vllm.v1.core.kv_cache_utils", is_package=False)
        kv_cache_utils.BlockHash = bytes
        _put("vllm.v1.core.kv_cache_utils", kv_cache_utils)

        abstract = _load("vllm.v1.kv_offload.abstract", "vllm/v1/kv_offload/abstract.py")
        backend = _load("vllm.v1.kv_offload.backend", "vllm/v1/kv_offload/backend.py")
        lru = _load("vllm.v1.kv_offload.lru_manager", "vllm/v1/kv_offload/lru_manager.py")
    finally:
        for name in reversed(injected):
            sys.modules.pop(name, None)
    return abstract, backend, lru


ABSTRACT, BACKEND, LRU = _load_isolated()

LRUOffloadingManager = LRU.LRUOffloadingManager
BlockStatus = BACKEND.BlockStatus


class _Spec(ABSTRACT.LoadStoreSpec):
    def __init__(self, block_hashes, blocks):
        self.block_hashes = tuple(block_hashes)
        self.blocks = tuple(blocks)

    @staticmethod
    def medium() -> str:
        return "test"


class _Backend(BACKEND.Backend):
    """Minimal backend: unlimited capacity, records freed blocks."""

    def __init__(self):
        super().__init__(block_size=1, medium="test")
        self.freed: list[BlockStatus] = []

    def get_num_free_blocks(self) -> int:
        return 1 << 30

    def allocate_blocks(self, block_hashes) -> list[BlockStatus]:
        return [BlockStatus() for _ in block_hashes]

    def free(self, block: BlockStatus) -> None:
        self.freed.append(block)

    def get_load_store_spec(self, block_hashes, blocks) -> _Spec:
        return _Spec(block_hashes, blocks)


def _manager_with(*hashes: bytes) -> LRUOffloadingManager:
    manager = LRUOffloadingManager(_Backend())
    output = manager.prepare_store(list(hashes))
    assert output is not None
    manager.complete_store(output.block_hashes_to_store)
    for block_hash in hashes:
        assert manager.blocks[block_hash].is_ready
    return manager


def test_prepare_load_if_present_pins_when_every_block_is_present():
    manager = _manager_with(b"a", b"b")

    spec = manager.prepare_load_if_present([b"a", b"b"])

    assert isinstance(spec, _Spec)
    assert spec.block_hashes == (b"a", b"b")
    assert manager.blocks[b"a"].ref_cnt == 1
    assert manager.blocks[b"b"].ref_cnt == 1
    manager.complete_load([b"a", b"b"])
    assert manager.blocks[b"a"].ref_cnt == 0


def test_prepare_load_if_present_returns_none_without_partial_pinning():
    """The regression: the first hash must not stay pinned when a later one is gone."""
    manager = _manager_with(b"a", b"b")
    del manager.blocks[b"b"]  # evicted between demotion and restore

    assert manager.prepare_load_if_present([b"a", b"b"]) is None
    assert manager.blocks[b"a"].ref_cnt == 0, "present sibling must not be pinned"

    with pytest.raises(KeyError):
        manager.prepare_load([b"a", b"b"])  # unchanged upstream behaviour
    assert manager.blocks[b"a"].ref_cnt == 1, (
        "prepare_load still leaks the earlier reference; that is why the restore "
        "path must use prepare_load_if_present"
    )


def test_prepare_load_if_present_rejects_a_block_that_is_not_ready():
    manager = LRUOffloadingManager(_Backend())
    output = manager.prepare_store([b"a"])
    assert output is not None  # store prepared but never completed -> not ready

    assert manager.prepare_load_if_present([b"a"]) is None
    # ref_cnt == -1 is the "not ready" encoding (BlockStatus.is_ready); it must be
    # left exactly as it was, not bumped into the ready range.
    assert manager.blocks[b"a"].ref_cnt == -1
    assert not manager.blocks[b"a"].is_ready


def test_offloading_manager_default_is_all_or_nothing():
    """Managers that do not override the single-pass form still behave correctly."""

    class _Manager(ABSTRACT.OffloadingManager):
        def __init__(self):
            self.present = {b"a"}
            self.prepared: list[tuple[bytes, ...]] = []

        def lookup(self, block_hashes):
            hits = 0
            for block_hash in block_hashes:
                if block_hash not in self.present:
                    break
                hits += 1
            return hits

        def prepare_load(self, block_hashes):
            block_hashes = tuple(block_hashes)
            self.prepared.append(block_hashes)
            return _Spec(block_hashes, ())

        def prepare_store(self, block_hashes):
            return None

        def complete_store(self, block_hashes, success: bool = True):
            return None

    manager = _Manager()
    assert isinstance(manager.prepare_load_if_present([b"a"]), _Spec)
    assert manager.prepare_load_if_present([b"a", b"missing"]) is None
    assert manager.prepared == [(b"a",)], "no prepare_load when a block is missing"
