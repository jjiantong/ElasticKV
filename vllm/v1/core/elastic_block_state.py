# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum

try:
    from vllm.v1.attention.elastic_metadata import ElasticAttentionRequestMetadata
except ModuleNotFoundError:
    @dataclass(frozen=True)
    class ElasticAttentionRequestMetadata:
        base_pair_ids_in_req: tuple[int, ...]
        base_pair_block_ids: tuple[int, ...]


class ElasticBlockRepresentation(str, Enum):
    NATIVE_FULL = "NATIVE_FULL"
    ELASTIC_FULL = "ELASTIC_FULL"
    BASE = "BASE"
    ABSENT = "ABSENT"


@dataclass(frozen=True)
class LogicalBlockKey:
    request_id: str
    block_id_in_req: int


@dataclass(frozen=True)
class ElasticPairKey:
    request_id: str
    pair_id_in_req: int


@dataclass
class LogicalBlockRecord:
    request_id: str
    block_id_in_req: int
    pair_id: int
    pair_slot: int
    is_complete: bool = False


@dataclass
class ElasticPairEntry:
    """Pair-level ElasticKV state source.

    GPU interpretation:
    - NATIVE_FULL: `pair_gpu_block_id1` / `pair_gpu_block_id2` are the two
      native full GPU blocks for adjacent logical blocks.
    - ELASTIC_FULL: those same two GPU block ids are reinterpreted in place as
      the BASE container and REFINE container.
    - BASE: `pair_gpu_block_id1` keeps the BASE container and
      `pair_gpu_block_id2` has been freed, so it is None.
    - ABSENT: both GPU block ids are None.

    A BASE -> NATIVE_FULL transition would need to allocate a second GPU block
    again; that new block id does not need to match any previous
    `pair_gpu_block_id2`. This file only models the metadata and does not
    implement that transition.
    """

    pair_id: int
    request_id: str
    pair_id_in_req: int
    representation: ElasticBlockRepresentation = ElasticBlockRepresentation.NATIVE_FULL
    pair_gpu_block_id1: int | None = None
    pair_gpu_block_id2: int | None = None
    cpu_representation: ElasticBlockRepresentation | None = None
    pair_cpu_block_id1: int | None = None
    pair_cpu_block_id2: int | None = None
    in_flight: bool = False
    keep_full: bool = False


@dataclass
class ElasticRequestEntry:
    request_id: str
    pair_ids: list[int] = field(default_factory=list)
    num_native_full_pairs: int = 0
    num_elastic_full_pairs: int = 0
    num_base_pairs: int = 0
    num_absent_pairs: int = 0
    num_inflight_pairs: int = 0
    demotable_pair_ids: set[int] = field(default_factory=set)


@dataclass(frozen=True)
class LogicalBlockStateTableStats:
    num_block_records: int
    num_pair_records: int
    num_request_records: int
    num_complete_pairs: int
    num_incomplete_pairs: int
    num_native_full_pairs: int
    num_elastic_full_pairs: int
    num_base_pairs: int
    num_absent_pairs: int
    num_gpu_block_mappings: int
    num_demotable_pairs: int


class LogicalBlockStateTable:
    def __init__(self) -> None:
        self.block_records: dict[LogicalBlockKey, LogicalBlockRecord] = {}
        self.pairs_by_id: dict[int, ElasticPairEntry] = {}
        self.requests: dict[str, ElasticRequestEntry] = {}
        self.request_block_keys: dict[str, set[LogicalBlockKey]] = defaultdict(set)
        self.request_pair_to_id: dict[ElasticPairKey, int] = {}
        self.pair_slot_to_block_key: dict[tuple[int, int], LogicalBlockKey] = {}
        self.pair_slot_to_cpu_block_sub_index: dict[tuple[int, int], int] = {}
        self.gpu_block_to_pair_slot: dict[int, tuple[int, int]] = {}
        self.cpu_native_to_elastic_candidate_pair_ids: deque[int] = deque()
        self._cpu_native_to_elastic_candidate_pair_id_set: set[int] = set()
        self.next_pair_id = 1
        self.register_native_block_calls = 0
        self.registered_blocks = 0
        self.remove_request_calls = 0
        self.cpu_native_to_elastic_candidates_added = 0
        self.cpu_native_to_elastic_candidates_popped = 0
        self.cpu_native_to_elastic_intents_emitted = 0
        self.cpu_native_to_elastic_candidates_requeued = 0
        self.cpu_native_to_elastic_intents_skipped_invalid_state = 0
        self.cpu_split_candidates_skipped_missing_pair = 0
        self.cpu_split_candidates_skipped_request_finished = 0
        self.cpu_split_candidates_skipped_incomplete_pair = 0
        self.cpu_split_candidates_skipped_inflight = 0
        self.cpu_split_candidates_skipped_not_native_full = 0
        self.cpu_split_candidates_skipped_missing_cpu_blocks = 0
        self.cpu_split_candidates_skipped_unknown_reason = 0
        self.pairs_created_total = 0
        self.complete_pairs_total = 0
        self.cpu_full_backup_blocks_recorded_total = 0
        self.cpu_native_full_pairs_total = 0
        self.cpu_elastic_full_pairs_total = 0
        self._complete_pair_ids_current: set[int] = set()
        self._complete_pair_ids_ever: set[int] = set()
        self._retired_candidate_pair_ids: set[int] = set()

    def _normalize_transition_task_type(self, task_type: object) -> str:
        if hasattr(task_type, "value"):
            task_type = getattr(task_type, "value")
        if not isinstance(task_type, str):
            raise ValueError(f"Unsupported transition task type: {task_type!r}")
        return task_type

    def _get_or_create_request_entry(self, request_id: str) -> ElasticRequestEntry:
        request_entry = self.requests.get(request_id)
        if request_entry is None:
            request_entry = ElasticRequestEntry(request_id=request_id)
            self.requests[request_id] = request_entry
        return request_entry

    def _get_or_create_pair(
        self, request_id: str, pair_id_in_req: int
    ) -> ElasticPairEntry:
        pair_key = ElasticPairKey(request_id=request_id, pair_id_in_req=pair_id_in_req)
        pair_id = self.request_pair_to_id.get(pair_key)
        if pair_id is not None:
            return self.pairs_by_id[pair_id]

        pair_entry = ElasticPairEntry(
            pair_id=self.next_pair_id,
            request_id=request_id,
            pair_id_in_req=pair_id_in_req,
        )
        self.next_pair_id += 1
        self.pairs_created_total += 1
        self.pairs_by_id[pair_entry.pair_id] = pair_entry
        self.request_pair_to_id[pair_key] = pair_entry.pair_id
        request_entry = self._get_or_create_request_entry(request_id)
        request_entry.pair_ids.append(pair_entry.pair_id)
        return pair_entry

    def _get_pair_slot_key(self, pair_id: int, pair_slot: int) -> tuple[int, int]:
        return (pair_id, pair_slot)

    def _set_pair_gpu_block_id(
        self, pair: ElasticPairEntry, pair_slot: int, gpu_block_id: int | None
    ) -> None:
        if pair_slot == 0:
            pair.pair_gpu_block_id1 = gpu_block_id
        else:
            pair.pair_gpu_block_id2 = gpu_block_id

    def _get_pair_gpu_block_id(self, pair: ElasticPairEntry, pair_slot: int) -> int | None:
        return pair.pair_gpu_block_id1 if pair_slot == 0 else pair.pair_gpu_block_id2

    def _set_pair_cpu_block_id(
        self, pair: ElasticPairEntry, pair_slot: int, cpu_block_id: int | None
    ) -> None:
        if pair_slot == 0:
            pair.pair_cpu_block_id1 = cpu_block_id
        else:
            pair.pair_cpu_block_id2 = cpu_block_id

    def _get_pair_cpu_block_id(self, pair: ElasticPairEntry, pair_slot: int) -> int | None:
        return pair.pair_cpu_block_id1 if pair_slot == 0 else pair.pair_cpu_block_id2

    def _set_pair_cpu_block_sub_index(
        self, pair_id: int, pair_slot: int, cpu_block_sub_index: int | None
    ) -> None:
        pair_slot_key = self._get_pair_slot_key(pair_id, pair_slot)
        if cpu_block_sub_index is None:
            self.pair_slot_to_cpu_block_sub_index.pop(pair_slot_key, None)
        else:
            self.pair_slot_to_cpu_block_sub_index[pair_slot_key] = cpu_block_sub_index

    def _get_pair_cpu_block_sub_index(self, pair_id: int, pair_slot: int) -> int | None:
        return self.pair_slot_to_cpu_block_sub_index.get(
            self._get_pair_slot_key(pair_id, pair_slot)
        )

    def _clear_pair_cpu_backing(self, pair: ElasticPairEntry) -> None:
        pair.cpu_representation = None
        pair.pair_cpu_block_id1 = None
        pair.pair_cpu_block_id2 = None
        self._set_pair_cpu_block_sub_index(pair.pair_id, 0, None)
        self._set_pair_cpu_block_sub_index(pair.pair_id, 1, None)
        pair.in_flight = False

    def _pair_slots_present(self, pair_id: int) -> tuple[bool, bool]:
        return (
            self._get_pair_slot_key(pair_id, 0) in self.pair_slot_to_block_key,
            self._get_pair_slot_key(pair_id, 1) in self.pair_slot_to_block_key,
        )

    def _sync_pair_completeness(self, pair_id: int) -> None:
        slot0_present, slot1_present = self._pair_slots_present(pair_id)
        is_complete = slot0_present and slot1_present
        for pair_slot, slot_present in enumerate((slot0_present, slot1_present)):
            if not slot_present:
                continue
            block_key = self.pair_slot_to_block_key[self._get_pair_slot_key(pair_id, pair_slot)]
            self.block_records[block_key].is_complete = is_complete
        pair = self.pairs_by_id[pair_id]
        if not is_complete:
            pair.cpu_representation = None
        if not slot0_present:
            pair.pair_gpu_block_id1 = None
            pair.pair_cpu_block_id1 = None
            self._set_pair_cpu_block_sub_index(pair_id, 0, None)
        if not slot1_present:
            pair.pair_gpu_block_id2 = None
            pair.pair_cpu_block_id2 = None
            self._set_pair_cpu_block_sub_index(pair_id, 1, None)
        if pair.pair_cpu_block_id1 is None or pair.pair_cpu_block_id2 is None:
            pair.cpu_representation = None
        if is_complete:
            if pair_id not in self._complete_pair_ids_current:
                self._complete_pair_ids_current.add(pair_id)
                if pair_id not in self._complete_pair_ids_ever:
                    self._complete_pair_ids_ever.add(pair_id)
                    self.complete_pairs_total += 1
        else:
            self._complete_pair_ids_current.discard(pair_id)

    def _pair_is_complete(self, pair_id: int) -> bool:
        slot0_present, slot1_present = self._pair_slots_present(pair_id)
        return slot0_present and slot1_present

    def _is_pair_demotable(self, pair: ElasticPairEntry) -> bool:
        return (
            self._pair_is_complete(pair.pair_id)
            and pair.representation == ElasticBlockRepresentation.ELASTIC_FULL
            and pair.cpu_representation
            in (
                ElasticBlockRepresentation.ELASTIC_FULL,
                ElasticBlockRepresentation.NATIVE_FULL,
            )
            and not pair.in_flight
            and not pair.keep_full
            and pair.pair_gpu_block_id2 is not None
        )

    def _is_pair_cpu_native_to_elastic_candidate(self, pair: ElasticPairEntry) -> bool:
        return (
            self._pair_is_complete(pair.pair_id)
            and pair.cpu_representation == ElasticBlockRepresentation.NATIVE_FULL
            and not pair.in_flight
            and pair.pair_cpu_block_id1 is not None
            and pair.pair_cpu_block_id2 is not None
            and self._get_pair_cpu_block_sub_index(pair.pair_id, 0) is not None
            and self._get_pair_cpu_block_sub_index(pair.pair_id, 1) is not None
        )

    def _classify_cpu_native_to_elastic_candidate_skip(
        self, pair_id: int
    ) -> str | None:
        pair = self.pairs_by_id.get(pair_id)
        if pair is None:
            if pair_id in self._retired_candidate_pair_ids:
                self._retired_candidate_pair_ids.discard(pair_id)
                return "request_finished"
            return "missing_pair"
        if not self._pair_is_complete(pair_id):
            return "incomplete_pair"
        if pair.in_flight:
            return "inflight"
        if pair.cpu_representation != ElasticBlockRepresentation.NATIVE_FULL:
            return "not_native_full"
        if (
            pair.pair_cpu_block_id1 is None
            or pair.pair_cpu_block_id2 is None
            or self._get_pair_cpu_block_sub_index(pair_id, 0) is None
            or self._get_pair_cpu_block_sub_index(pair_id, 1) is None
        ):
            return "missing_cpu_blocks"
        return None

    def _record_cpu_native_to_elastic_candidate_skip(self, reason: str) -> None:
        if reason == "missing_pair":
            self.cpu_split_candidates_skipped_missing_pair += 1
        elif reason == "request_finished":
            self.cpu_split_candidates_skipped_request_finished += 1
        elif reason == "incomplete_pair":
            self.cpu_split_candidates_skipped_incomplete_pair += 1
        elif reason == "inflight":
            self.cpu_split_candidates_skipped_inflight += 1
        elif reason == "not_native_full":
            self.cpu_split_candidates_skipped_not_native_full += 1
        elif reason == "missing_cpu_blocks":
            self.cpu_split_candidates_skipped_missing_cpu_blocks += 1
        else:
            self.cpu_split_candidates_skipped_unknown_reason += 1

    def _enqueue_cpu_native_to_elastic_candidate(self, pair_id: int) -> None:
        if pair_id in self._cpu_native_to_elastic_candidate_pair_id_set:
            return
        pair = self.pairs_by_id.get(pair_id)
        if pair is None or not self._is_pair_cpu_native_to_elastic_candidate(pair):
            return
        self._cpu_native_to_elastic_candidate_pair_id_set.add(pair_id)
        self.cpu_native_to_elastic_candidate_pair_ids.append(pair_id)
        self.cpu_native_to_elastic_candidates_added += 1

    def _requeue_cpu_native_to_elastic_candidate(self, pair_id: int) -> None:
        previous_added = self.cpu_native_to_elastic_candidates_added
        self._enqueue_cpu_native_to_elastic_candidate(pair_id)
        if self.cpu_native_to_elastic_candidates_added != previous_added:
            self.cpu_native_to_elastic_candidates_requeued += 1

    def _is_transient_cpu_native_to_elastic_skip(self, event: object) -> bool:
        if self._normalize_transition_task_type(getattr(event, "task_type")) != (
            "CPU_NATIVE_TO_ELASTIC"
        ):
            return False
        error_message = getattr(event, "error_message", None)
        return error_message in {
            "skipped_restore_backlog",
            "skipped_pending_limit",
            "skipped_inflight",
        }

    def _refresh_request_entry(self, request_id: str) -> None:
        request_entry = self.requests.get(request_id)
        if request_entry is None:
            return
        request_entry.num_native_full_pairs = 0
        request_entry.num_elastic_full_pairs = 0
        request_entry.num_base_pairs = 0
        request_entry.num_absent_pairs = 0
        request_entry.num_inflight_pairs = 0
        request_entry.demotable_pair_ids.clear()

        for pair_id in request_entry.pair_ids:
            pair = self.pairs_by_id.get(pair_id)
            if pair is None:
                continue
            if pair.in_flight:
                request_entry.num_inflight_pairs += 1
            if not self._pair_is_complete(pair_id):
                continue
            if pair.representation == ElasticBlockRepresentation.NATIVE_FULL:
                request_entry.num_native_full_pairs += 1
            elif pair.representation == ElasticBlockRepresentation.ELASTIC_FULL:
                request_entry.num_elastic_full_pairs += 1
            elif pair.representation == ElasticBlockRepresentation.BASE:
                request_entry.num_base_pairs += 1
            elif pair.representation == ElasticBlockRepresentation.ABSENT:
                request_entry.num_absent_pairs += 1
            if self._is_pair_demotable(pair):
                request_entry.demotable_pair_ids.add(pair_id)

    def register_native_block(
        self,
        request_id: str,
        block_id_in_req: int,
        native_block_id: int,
        *,
        refresh_request_entry: bool = True,
    ) -> LogicalBlockRecord:
        self.register_native_block_calls += 1
        if block_id_in_req < 0:
            raise ValueError("block_id_in_req must be non-negative")

        pair_id_in_req = block_id_in_req // 2
        pair_slot = block_id_in_req % 2
        pair = self._get_or_create_pair(request_id, pair_id_in_req)
        pair_slot_key = self._get_pair_slot_key(pair.pair_id, pair_slot)
        block_key = LogicalBlockKey(request_id=request_id, block_id_in_req=block_id_in_req)
        mapped_pair_slot = self.gpu_block_to_pair_slot.get(native_block_id)
        if mapped_pair_slot is not None and mapped_pair_slot != pair_slot_key:
            raise ValueError(
                "native_block_id is already registered to another logical block: "
                f"native_block_id={native_block_id}, pair_id={mapped_pair_slot[0]}, "
                f"pair_slot={mapped_pair_slot[1]}"
            )

        record = self.block_records.get(block_key)
        if record is None:
            record = LogicalBlockRecord(
                request_id=request_id,
                block_id_in_req=block_id_in_req,
                pair_id=pair.pair_id,
                pair_slot=pair_slot,
            )
            self.block_records[block_key] = record
            self.request_block_keys[request_id].add(block_key)
            self.pair_slot_to_block_key[pair_slot_key] = block_key
            self.registered_blocks += 1
        else:
            if record.pair_id != pair.pair_id or record.pair_slot != pair_slot:
                raise ValueError(
                    "Logical block is already mapped to a different pair slot: "
                    f"request_id={request_id}, block_id_in_req={block_id_in_req}, "
                    f"pair_id={record.pair_id}, pair_slot={record.pair_slot}, "
                    f"new_pair_id={pair.pair_id}, new_pair_slot={pair_slot}"
                )

        previous_gpu_block_id = self._get_pair_gpu_block_id(pair, pair_slot)
        if previous_gpu_block_id is not None and previous_gpu_block_id != native_block_id:
            self.gpu_block_to_pair_slot.pop(previous_gpu_block_id, None)
            self._clear_pair_cpu_backing(pair)

        self._set_pair_gpu_block_id(pair, pair_slot, native_block_id)
        self.gpu_block_to_pair_slot[native_block_id] = pair_slot_key
        pair.representation = ElasticBlockRepresentation.NATIVE_FULL
        self._sync_pair_completeness(pair.pair_id)
        if refresh_request_entry:
            self._refresh_request_entry(request_id)
        return record

    def get_by_request_block(
        self, request_id: str, block_id_in_req: int
    ) -> LogicalBlockRecord | None:
        return self.block_records.get(
            LogicalBlockKey(request_id=request_id, block_id_in_req=block_id_in_req)
        )

    def get_by_native_block_id(self, native_block_id: int) -> LogicalBlockRecord | None:
        pair_slot_key = self.gpu_block_to_pair_slot.get(native_block_id)
        if pair_slot_key is None:
            return None
        block_key = self.pair_slot_to_block_key.get(pair_slot_key)
        if block_key is None:
            return None
        return self.block_records.get(block_key)

    def get_pair_by_id(self, pair_id: int) -> ElasticPairEntry | None:
        return self.pairs_by_id.get(pair_id)

    def get_pair_by_request_pair_id_in_req(
        self, request_id: str, pair_id_in_req: int
    ) -> ElasticPairEntry | None:
        pair_id = self.request_pair_to_id.get(
            ElasticPairKey(request_id=request_id, pair_id_in_req=pair_id_in_req)
        )
        if pair_id is None:
            return None
        return self.pairs_by_id.get(pair_id)

    def get_request_entry(self, request_id: str) -> ElasticRequestEntry | None:
        return self.requests.get(request_id)

    def get_elastic_attention_request_metadata(
        self, request_id: str
    ) -> ElasticAttentionRequestMetadata | None:
        request_entry = self.requests.get(request_id)
        if request_entry is None or request_entry.num_base_pairs == 0:
            return None

        base_pair_ids_in_req: list[int] = []
        base_pair_block_ids: list[int] = []
        for pair_id in request_entry.pair_ids:
            pair = self.pairs_by_id.get(pair_id)
            if pair is None or not self._pair_is_complete(pair_id):
                continue
            if pair.representation != ElasticBlockRepresentation.BASE:
                continue
            if pair.pair_gpu_block_id1 is None:
                raise ValueError(
                    "BASE pair must expose pair_gpu_block_id1 for attention: "
                    f"request_id={request_id} pair_id={pair_id}"
                )
            base_pair_ids_in_req.append(pair.pair_id_in_req)
            base_pair_block_ids.append(pair.pair_gpu_block_id1)

        if not base_pair_ids_in_req:
            return None
        return ElasticAttentionRequestMetadata(
            base_pair_ids_in_req=tuple(base_pair_ids_in_req),
            base_pair_block_ids=tuple(base_pair_block_ids),
        )

    def get_request_records(self, request_id: str) -> list[LogicalBlockRecord]:
        block_keys = self.request_block_keys.get(request_id, ())
        return sorted(
            (self.block_records[block_key] for block_key in block_keys),
            key=lambda record: record.block_id_in_req,
        )

    def has_request(self, request_id: str) -> bool:
        return request_id in self.requests

    def get_gpu_block_id_for_block(
        self, request_id: str, block_id_in_req: int
    ) -> int | None:
        record = self.get_by_request_block(request_id, block_id_in_req)
        if record is None:
            return None
        pair = self.pairs_by_id[record.pair_id]
        return self._get_pair_gpu_block_id(pair, record.pair_slot)

    def remove_by_request_block(self, request_id: str, block_id_in_req: int) -> None:
        block_key = LogicalBlockKey(request_id=request_id, block_id_in_req=block_id_in_req)
        record = self.block_records.pop(block_key, None)
        if record is None:
            return

        request_block_keys = self.request_block_keys.get(request_id)
        if request_block_keys is not None:
            request_block_keys.discard(block_key)
            if not request_block_keys:
                self.request_block_keys.pop(request_id, None)

        pair = self.pairs_by_id.get(record.pair_id)
        pair_slot_key = self._get_pair_slot_key(record.pair_id, record.pair_slot)
        self.pair_slot_to_block_key.pop(pair_slot_key, None)
        self._set_pair_cpu_block_sub_index(record.pair_id, record.pair_slot, None)
        if pair is None:
            return

        previous_gpu_block_id = self._get_pair_gpu_block_id(pair, record.pair_slot)
        if previous_gpu_block_id is not None:
            self.gpu_block_to_pair_slot.pop(previous_gpu_block_id, None)
        self._set_pair_gpu_block_id(pair, record.pair_slot, None)
        self._set_pair_cpu_block_id(pair, record.pair_slot, None)
        if not self._pair_is_complete(pair.pair_id):
            pair.cpu_representation = None
            pair.in_flight = False

        if (
            self._get_pair_slot_key(pair.pair_id, 0) not in self.pair_slot_to_block_key
            and self._get_pair_slot_key(pair.pair_id, 1) not in self.pair_slot_to_block_key
        ):
            self._remove_pair(pair)
        else:
            self._sync_pair_completeness(pair.pair_id)
            self._refresh_request_entry(request_id)

    def _remove_pair(self, pair: ElasticPairEntry) -> None:
        self._retired_candidate_pair_ids.add(pair.pair_id)
        request_entry = self.requests.get(pair.request_id)
        if request_entry is not None:
            request_entry.pair_ids = [
                existing_pair_id
                for existing_pair_id in request_entry.pair_ids
                if existing_pair_id != pair.pair_id
            ]
            request_entry.demotable_pair_ids.discard(pair.pair_id)
        self._cpu_native_to_elastic_candidate_pair_id_set.discard(pair.pair_id)
        self.request_pair_to_id.pop(
            ElasticPairKey(request_id=pair.request_id, pair_id_in_req=pair.pair_id_in_req),
            None,
        )
        self.pairs_by_id.pop(pair.pair_id, None)
        if request_entry is not None:
            if request_entry.pair_ids:
                self._refresh_request_entry(pair.request_id)
            else:
                self.requests.pop(pair.request_id, None)

    def remove_request(self, request_id: str) -> None:
        self.remove_request_calls += 1
        for record in list(self.get_request_records(request_id)):
            pair = self.pairs_by_id.get(record.pair_id)
            if pair is None:
                continue
            gpu_block_id = self._get_pair_gpu_block_id(pair, record.pair_slot)
            if gpu_block_id is not None:
                self.gpu_block_to_pair_slot.pop(gpu_block_id, None)
            self.pair_slot_to_block_key.pop(
                self._get_pair_slot_key(record.pair_id, record.pair_slot), None
            )
            self._set_pair_cpu_block_sub_index(record.pair_id, record.pair_slot, None)
            self.block_records.pop(
                LogicalBlockKey(request_id=request_id, block_id_in_req=record.block_id_in_req),
                None,
            )

        request_entry = self.requests.pop(request_id, None)
        self.request_block_keys.pop(request_id, None)
        if request_entry is not None:
            for pair_id in request_entry.pair_ids:
                self._retired_candidate_pair_ids.add(pair_id)
                self._cpu_native_to_elastic_candidate_pair_id_set.discard(pair_id)
                pair = self.pairs_by_id.pop(pair_id, None)
                if pair is not None:
                    self.request_pair_to_id.pop(
                        ElasticPairKey(
                            request_id=pair.request_id,
                            pair_id_in_req=pair.pair_id_in_req,
                        ),
                        None,
                    )

    def mark_transition_submitted(self, pair_id: int, task_type: object) -> None:
        task_type_name = self._normalize_transition_task_type(task_type)
        pair = self.pairs_by_id.get(pair_id)
        if pair is None:
            raise ValueError(f"Unknown ElasticPair pair_id={pair_id}")
        if not self._pair_is_complete(pair_id):
            raise ValueError(
                "Cannot submit ElasticTransition task for incomplete pair: "
                f"pair_id={pair_id}"
            )
        if pair.in_flight:
            raise ValueError(
                "Cannot submit ElasticTransition task for in-flight pair: "
                f"pair_id={pair_id}"
            )

        if task_type_name == "GPU_NATIVE_TO_ELASTIC":
            if pair.representation != ElasticBlockRepresentation.NATIVE_FULL:
                raise ValueError(
                    "GPU_NATIVE_TO_ELASTIC requires pair.representation == "
                    f"NATIVE_FULL, got {pair.representation.value}"
                )
            if pair.pair_gpu_block_id1 is None or pair.pair_gpu_block_id2 is None:
                raise ValueError(
                    "GPU_NATIVE_TO_ELASTIC requires two GPU native blocks"
                )
        elif task_type_name == "GPU_ELASTIC_TO_NATIVE":
            if pair.representation != ElasticBlockRepresentation.ELASTIC_FULL:
                raise ValueError(
                    "GPU_ELASTIC_TO_NATIVE requires pair.representation == "
                    f"ELASTIC_FULL, got {pair.representation.value}"
                )
            if pair.pair_gpu_block_id1 is None or pair.pair_gpu_block_id2 is None:
                raise ValueError(
                    "GPU_ELASTIC_TO_NATIVE requires BASE/REFINE GPU containers"
                )
        elif task_type_name == "CPU_NATIVE_TO_ELASTIC":
            if pair.cpu_representation != ElasticBlockRepresentation.NATIVE_FULL:
                raise ValueError(
                    "CPU_NATIVE_TO_ELASTIC requires pair.cpu_representation == "
                    f"NATIVE_FULL, got {pair.cpu_representation}"
                )
            if pair.pair_cpu_block_id1 is None or pair.pair_cpu_block_id2 is None:
                raise ValueError(
                    "CPU_NATIVE_TO_ELASTIC requires two CPU FULL backing blocks"
                )
        else:
            raise ValueError(f"Unsupported transition task type: {task_type_name}")

        pair.in_flight = True
        self._cpu_native_to_elastic_candidate_pair_id_set.discard(pair_id)
        self._refresh_request_entry(pair.request_id)

    def apply_transition_completion(self, event: object) -> str:
        pair_id = getattr(event, "pair_id")
        pair = self.pairs_by_id.get(pair_id)
        if pair is None:
            return "missing"

        pair.in_flight = False
        task_type_name = self._normalize_transition_task_type(getattr(event, "task_type"))
        if getattr(event, "success"):
            if task_type_name == "GPU_NATIVE_TO_ELASTIC":
                pair.representation = ElasticBlockRepresentation.ELASTIC_FULL
            elif task_type_name == "GPU_ELASTIC_TO_NATIVE":
                pair.representation = ElasticBlockRepresentation.NATIVE_FULL
            elif task_type_name == "CPU_NATIVE_TO_ELASTIC":
                if pair.cpu_representation != ElasticBlockRepresentation.ELASTIC_FULL:
                    self.cpu_elastic_full_pairs_total += 1
                pair.cpu_representation = ElasticBlockRepresentation.ELASTIC_FULL
                self._set_pair_cpu_block_sub_index(pair.pair_id, 0, None)
                self._set_pair_cpu_block_sub_index(pair.pair_id, 1, None)
            else:
                raise ValueError(
                    f"Unsupported transition completion task type: {task_type_name}"
                )
            status = "applied"
        else:
            if self._is_transient_cpu_native_to_elastic_skip(event):
                self._requeue_cpu_native_to_elastic_candidate(pair.pair_id)
            status = "failed"

        self._refresh_request_entry(pair.request_id)
        return status

    def pop_cpu_native_to_elastic_candidate_infos(
        self, max_candidates_per_step: int, max_intents_per_step: int
    ) -> list[tuple[str, int, int, int, int, int]]:
        if max_candidates_per_step <= 0 or max_intents_per_step <= 0:
            return []

        candidate_infos: list[tuple[str, int, int, int, int, int]] = []
        candidates_examined = 0
        while (
            self.cpu_native_to_elastic_candidate_pair_ids
            and candidates_examined < max_candidates_per_step
            and len(candidate_infos) < max_intents_per_step
        ):
            pair_id = self.cpu_native_to_elastic_candidate_pair_ids.popleft()
            self._cpu_native_to_elastic_candidate_pair_id_set.discard(pair_id)
            self.cpu_native_to_elastic_candidates_popped += 1
            candidates_examined += 1

            skip_reason = self._classify_cpu_native_to_elastic_candidate_skip(pair_id)
            if skip_reason is not None:
                self._record_cpu_native_to_elastic_candidate_skip(skip_reason)
                continue
            pair = self.pairs_by_id[pair_id]

            try:
                self.mark_transition_submitted(pair_id, "CPU_NATIVE_TO_ELASTIC")
            except ValueError:
                self.cpu_native_to_elastic_intents_skipped_invalid_state += 1
                self.cpu_split_candidates_skipped_unknown_reason += 1
                continue

            assert pair.pair_cpu_block_id1 is not None
            assert pair.pair_cpu_block_id2 is not None
            sub_index1 = self._get_pair_cpu_block_sub_index(pair_id, 0)
            sub_index2 = self._get_pair_cpu_block_sub_index(pair_id, 1)
            if sub_index1 is None or sub_index2 is None:
                self.cpu_native_to_elastic_intents_skipped_invalid_state += 1
                self.cpu_split_candidates_skipped_missing_cpu_blocks += 1
                pair.in_flight = False
                self._refresh_request_entry(pair.request_id)
                continue

            candidate_infos.append(
                (
                    pair.request_id,
                    pair.pair_id,
                    pair.pair_cpu_block_id1,
                    sub_index1,
                    pair.pair_cpu_block_id2,
                    sub_index2,
                )
            )
            self.cpu_native_to_elastic_intents_emitted += 1

        return candidate_infos

    def mark_cpu_full_backup_completed(
        self,
        request_id: str,
        block_id_in_req: int,
        native_block_id: int,
        cpu_block_id: int | None,
        cpu_block_sub_index: int | None,
    ) -> str:
        record = self.get_by_request_block(request_id, block_id_in_req)
        if record is None:
            return "missing"

        pair = self.pairs_by_id[record.pair_id]
        expected_native_block_id = self._get_pair_gpu_block_id(pair, record.pair_slot)
        if expected_native_block_id != native_block_id:
            raise ValueError(
                "Native block mismatch while applying CPU backup completion: "
                f"request_id={request_id}, "
                f"block_id_in_req={block_id_in_req}, "
                f"expected_native_block_id={expected_native_block_id}, "
                f"actual_native_block_id={native_block_id}"
            )

        existing_cpu_block_id = self._get_pair_cpu_block_id(pair, record.pair_slot)
        if existing_cpu_block_id is not None:
            if existing_cpu_block_id == cpu_block_id:
                return "duplicate_idempotent"
            raise ValueError(
                "Conflicting CPU FULL backup completion event for logical block: "
                f"request_id={request_id}, "
                f"block_id_in_req={block_id_in_req}, "
                f"existing_cpu_block_id={existing_cpu_block_id}, "
                f"new_cpu_block_id={cpu_block_id}, "
                f"cpu_block_sub_index={cpu_block_sub_index}"
            )

        self._set_pair_cpu_block_id(pair, record.pair_slot, cpu_block_id)
        self._set_pair_cpu_block_sub_index(
            pair.pair_id, record.pair_slot, cpu_block_sub_index
        )
        self.cpu_full_backup_blocks_recorded_total += 1
        if pair.pair_cpu_block_id1 is not None and pair.pair_cpu_block_id2 is not None:
            if pair.cpu_representation != ElasticBlockRepresentation.NATIVE_FULL:
                self.cpu_native_full_pairs_total += 1
            pair.cpu_representation = ElasticBlockRepresentation.NATIVE_FULL
            self._enqueue_cpu_native_to_elastic_candidate(pair.pair_id)
        else:
            pair.cpu_representation = None
        self._refresh_request_entry(request_id)
        return "applied"

    def get_backup_debug_snapshot(self) -> dict[str, int]:
        return {
            "logical_blocks_registered_total": self.registered_blocks,
            "pairs_created_total": self.pairs_created_total,
            "complete_pairs_total": self.complete_pairs_total,
            "cpu_full_backup_blocks_recorded_total": (
                self.cpu_full_backup_blocks_recorded_total
            ),
            "cpu_native_full_pairs_total": self.cpu_native_full_pairs_total,
            "cpu_native_to_elastic_candidates_added": (
                self.cpu_native_to_elastic_candidates_added
            ),
            "cpu_native_to_elastic_candidates_popped": (
                self.cpu_native_to_elastic_candidates_popped
            ),
            "cpu_native_to_elastic_candidates_requeued": (
                self.cpu_native_to_elastic_candidates_requeued
            ),
            "cpu_native_to_elastic_intents_emitted": (
                self.cpu_native_to_elastic_intents_emitted
            ),
            "cpu_native_to_elastic_intents_skipped_invalid_state": (
                self.cpu_native_to_elastic_intents_skipped_invalid_state
            ),
            "cpu_split_candidates_skipped_missing_pair": (
                self.cpu_split_candidates_skipped_missing_pair
            ),
            "cpu_split_candidates_skipped_request_finished": (
                self.cpu_split_candidates_skipped_request_finished
            ),
            "cpu_split_candidates_skipped_incomplete_pair": (
                self.cpu_split_candidates_skipped_incomplete_pair
            ),
            "cpu_split_candidates_skipped_inflight": (
                self.cpu_split_candidates_skipped_inflight
            ),
            "cpu_split_candidates_skipped_not_native_full": (
                self.cpu_split_candidates_skipped_not_native_full
            ),
            "cpu_split_candidates_skipped_missing_cpu_blocks": (
                self.cpu_split_candidates_skipped_missing_cpu_blocks
            ),
            "cpu_split_candidates_skipped_unknown_reason": (
                self.cpu_split_candidates_skipped_unknown_reason
            ),
            "cpu_native_to_elastic_candidate_queue_len": len(
                self.cpu_native_to_elastic_candidate_pair_ids
            ),
            "cpu_elastic_full_pairs_total": self.cpu_elastic_full_pairs_total,
            "cpu_elastic_full_blocks_total": self.cpu_elastic_full_pairs_total * 2,
        }

    def stats(self) -> LogicalBlockStateTableStats:
        num_complete_pairs = 0
        num_incomplete_pairs = 0
        num_native_full_pairs = 0
        num_elastic_full_pairs = 0
        num_base_pairs = 0
        num_absent_pairs = 0
        num_demotable_pairs = 0

        for pair in self.pairs_by_id.values():
            if self._pair_is_complete(pair.pair_id):
                num_complete_pairs += 1
                if pair.representation == ElasticBlockRepresentation.NATIVE_FULL:
                    num_native_full_pairs += 1
                elif pair.representation == ElasticBlockRepresentation.ELASTIC_FULL:
                    num_elastic_full_pairs += 1
                elif pair.representation == ElasticBlockRepresentation.BASE:
                    num_base_pairs += 1
                elif pair.representation == ElasticBlockRepresentation.ABSENT:
                    num_absent_pairs += 1
                if self._is_pair_demotable(pair):
                    num_demotable_pairs += 1
            else:
                num_incomplete_pairs += 1

        return LogicalBlockStateTableStats(
            num_block_records=len(self.block_records),
            num_pair_records=len(self.pairs_by_id),
            num_request_records=len(self.requests),
            num_complete_pairs=num_complete_pairs,
            num_incomplete_pairs=num_incomplete_pairs,
            num_native_full_pairs=num_native_full_pairs,
            num_elastic_full_pairs=num_elastic_full_pairs,
            num_base_pairs=num_base_pairs,
            num_absent_pairs=num_absent_pairs,
            num_gpu_block_mappings=len(self.gpu_block_to_pair_slot),
            num_demotable_pairs=num_demotable_pairs,
        )

    def check_invariants(self) -> None:
        """Validate internal table/index consistency.

        This is an O(n) debug/test-only check. Do not call it in serving hot path.
        """
        for block_key, record in self.block_records.items():
            assert record.request_id == block_key.request_id
            assert record.block_id_in_req == block_key.block_id_in_req
            assert record.pair_slot in (0, 1)
            assert record.pair_slot == record.block_id_in_req % 2
            assert record.pair_id in self.pairs_by_id
            pair = self.pairs_by_id[record.pair_id]
            assert pair.request_id == record.request_id
            assert pair.pair_id_in_req == record.block_id_in_req // 2
            assert self.pair_slot_to_block_key[
                self._get_pair_slot_key(record.pair_id, record.pair_slot)
            ] == block_key
            assert block_key in self.request_block_keys.get(record.request_id, set())
            assert record.is_complete == self._pair_is_complete(record.pair_id)

            gpu_block_id = self._get_pair_gpu_block_id(pair, record.pair_slot)
            if gpu_block_id is not None:
                assert self.gpu_block_to_pair_slot[gpu_block_id] == (
                    record.pair_id,
                    record.pair_slot,
                )
            cpu_block_id = self._get_pair_cpu_block_id(pair, record.pair_slot)
            cpu_block_sub_index = self._get_pair_cpu_block_sub_index(
                record.pair_id, record.pair_slot
            )
            if cpu_block_id is None:
                assert cpu_block_sub_index is None
            if pair.cpu_representation == ElasticBlockRepresentation.ELASTIC_FULL:
                assert self._get_pair_cpu_block_sub_index(record.pair_id, 0) is None
                assert self._get_pair_cpu_block_sub_index(record.pair_id, 1) is None

        for request_id, request_entry in self.requests.items():
            for pair_id in request_entry.pair_ids:
                pair = self.pairs_by_id[pair_id]
                assert pair.request_id == request_id
                assert self.request_pair_to_id[
                    ElasticPairKey(
                        request_id=request_id,
                        pair_id_in_req=pair.pair_id_in_req,
                    )
                ] == pair_id
            recomputed_demotable_pair_ids = {
                pair_id
                for pair_id in request_entry.pair_ids
                if self._is_pair_demotable(self.pairs_by_id[pair_id])
            }
            assert request_entry.demotable_pair_ids == recomputed_demotable_pair_ids
            for pair_id in request_entry.demotable_pair_ids:
                assert self._pair_is_complete(pair_id)

        for gpu_block_id, pair_slot_key in self.gpu_block_to_pair_slot.items():
            pair_id, pair_slot = pair_slot_key
            pair = self.pairs_by_id[pair_id]
            assert self._get_pair_gpu_block_id(pair, pair_slot) == gpu_block_id

        for pair_id in self.cpu_native_to_elastic_candidate_pair_ids:
            assert pair_id in self._cpu_native_to_elastic_candidate_pair_id_set
        for pair_id in self._cpu_native_to_elastic_candidate_pair_id_set:
            assert pair_id in self.pairs_by_id or pair_id not in self.cpu_native_to_elastic_candidate_pair_ids
