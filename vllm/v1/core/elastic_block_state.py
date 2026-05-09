# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import defaultdict
from dataclasses import dataclass
from enum import Enum


class ElasticBlockRepresentation(str, Enum):
    NATIVE_FULL = "NATIVE_FULL"
    ELASTIC_FULL = "ELASTIC_FULL"
    BASE = "BASE"
    ABSENT = "ABSENT"


@dataclass(frozen=True)
class LogicalBlockKey:
    request_id: str
    logical_block_id_in_req: int


@dataclass
class LogicalBlockRecord:
    logical_block_id: int
    request_id: str
    logical_block_id_in_req: int
    representation: ElasticBlockRepresentation
    native_block_id: int | None = None
    base_object_id: int | None = None
    refine_object_id: int | None = None
    base_on_cpu: bool = False
    refine_on_cpu: bool = False
    cpu_full_on_cpu: bool = False
    cpu_full_block_id: int | None = None
    cpu_full_block_sub_index: int | None = None
    cpu_full_native_block_id: int | None = None
    in_flight: bool = False


@dataclass(frozen=True)
class LogicalBlockStateTableStats:
    num_records: int
    num_requests: int
    num_native_full_blocks: int
    num_elastic_full_blocks: int
    num_base_blocks: int
    num_absent_blocks: int
    num_native_mappings: int
    num_object_mappings: int


class LogicalBlockStateTable:
    def __init__(self) -> None:
        self.records: dict[int, LogicalBlockRecord] = {}
        self.request_block_to_id: dict[LogicalBlockKey, int] = {}
        self.request_to_ids: dict[str, set[int]] = defaultdict(set)
        self.native_block_to_id: dict[int, int] = {}
        self.object_to_id: dict[int, int] = {}
        self.next_logical_block_id = 1
        self.register_native_block_calls = 0
        self.registered_records = 0
        self.remove_request_calls = 0

    def _validate_representation(self, record: LogicalBlockRecord) -> None:
        if record.representation == ElasticBlockRepresentation.NATIVE_FULL:
            assert record.native_block_id is not None
            if record.base_object_id is None or record.refine_object_id is None:
                assert record.base_object_id is None
                assert record.refine_object_id is None
            else:
                assert record.base_object_id != record.refine_object_id
            if record.cpu_full_on_cpu:
                assert record.cpu_full_block_id is not None
                assert record.cpu_full_block_sub_index is not None
                assert record.cpu_full_native_block_id == record.native_block_id
            else:
                assert record.cpu_full_block_id is None
                assert record.cpu_full_block_sub_index is None
                assert record.cpu_full_native_block_id is None
        elif record.representation == ElasticBlockRepresentation.BASE:
            assert record.native_block_id is None
            assert record.base_object_id is not None
            assert record.refine_object_id is None
            assert record.cpu_full_on_cpu is False
            assert record.cpu_full_block_id is None
            assert record.cpu_full_block_sub_index is None
            assert record.cpu_full_native_block_id is None
        elif record.representation == ElasticBlockRepresentation.ELASTIC_FULL:
            assert record.native_block_id is None
            assert record.base_object_id is not None
            assert record.refine_object_id is not None
            assert record.base_object_id != record.refine_object_id
            assert record.cpu_full_on_cpu is False
            assert record.cpu_full_block_id is None
            assert record.cpu_full_block_sub_index is None
            assert record.cpu_full_native_block_id is None
        elif record.representation == ElasticBlockRepresentation.ABSENT:
            assert record.native_block_id is None
            assert record.base_object_id is None
            assert record.refine_object_id is None
            assert record.cpu_full_on_cpu is False
            assert record.cpu_full_block_id is None
            assert record.cpu_full_block_sub_index is None
            assert record.cpu_full_native_block_id is None
        else:
            raise AssertionError(
                f"Unknown elastic block representation: {record.representation}"
            )

    def _add_object_mapping(self, object_id: int, logical_block_id: int) -> None:
        mapped_logical_block_id = self.object_to_id.get(object_id)
        if (
            mapped_logical_block_id is not None
            and mapped_logical_block_id != logical_block_id
        ):
            raise ValueError(
                "Elastic object is already registered to a different logical block: "
                f"object_id={object_id}, logical_block_id={mapped_logical_block_id}, "
                f"new_logical_block_id={logical_block_id}"
            )
        self.object_to_id[object_id] = logical_block_id

    def _remove_object_mapping(
        self, object_id: int | None, logical_block_id: int
    ) -> None:
        if object_id is None:
            return
        mapped_logical_block_id = self.object_to_id.get(object_id)
        if mapped_logical_block_id == logical_block_id:
            del self.object_to_id[object_id]

    def register_native_block(
        self,
        request_id: str,
        logical_block_id_in_req: int,
        native_block_id: int,
    ) -> LogicalBlockRecord:
        self.register_native_block_calls += 1
        if logical_block_id_in_req < 0:
            raise ValueError("logical_block_id_in_req must be non-negative")

        key = LogicalBlockKey(
            request_id=request_id, logical_block_id_in_req=logical_block_id_in_req
        )
        existing_logical_block_id = self.request_block_to_id.get(key)
        mapped_logical_block_id = self.native_block_to_id.get(native_block_id)

        if existing_logical_block_id is None:
            if mapped_logical_block_id is not None:
                raise ValueError(
                    "native_block_id is already registered to another logical block: "
                    f"native_block_id={native_block_id}, "
                    f"logical_block_id={mapped_logical_block_id}"
                )
            logical_block_id = self.next_logical_block_id
            self.next_logical_block_id += 1
            record = LogicalBlockRecord(
                logical_block_id=logical_block_id,
                request_id=request_id,
                logical_block_id_in_req=logical_block_id_in_req,
                representation=ElasticBlockRepresentation.NATIVE_FULL,
                native_block_id=native_block_id,
            )
            self.records[logical_block_id] = record
            self.request_block_to_id[key] = logical_block_id
            self.request_to_ids[request_id].add(logical_block_id)
            self.native_block_to_id[native_block_id] = logical_block_id
            self.registered_records += 1
            return record

        record = self.records[existing_logical_block_id]
        if record.native_block_id == native_block_id:
            return record

        if (
            mapped_logical_block_id is not None
            and mapped_logical_block_id != existing_logical_block_id
        ):
            raise ValueError(
                "native_block_id is already registered to another logical block: "
                f"native_block_id={native_block_id}, "
                f"logical_block_id={mapped_logical_block_id}, "
                f"request_id={request_id}, "
                f"logical_block_id_in_req={logical_block_id_in_req}"
            )

        if record.native_block_id is not None:
            self.native_block_to_id.pop(record.native_block_id, None)
        self._remove_object_mapping(record.base_object_id, record.logical_block_id)
        self._remove_object_mapping(record.refine_object_id, record.logical_block_id)

        record.representation = ElasticBlockRepresentation.NATIVE_FULL
        record.native_block_id = native_block_id
        record.base_object_id = None
        record.refine_object_id = None
        record.base_on_cpu = False
        record.refine_on_cpu = False
        record.cpu_full_on_cpu = False
        record.cpu_full_block_id = None
        record.cpu_full_block_sub_index = None
        record.cpu_full_native_block_id = None
        record.in_flight = False
        self.native_block_to_id[native_block_id] = existing_logical_block_id

        return record

    def get_by_id(self, logical_block_id: int) -> LogicalBlockRecord | None:
        return self.records.get(logical_block_id)

    def get_by_request_block(
        self, request_id: str, logical_block_id_in_req: int
    ) -> LogicalBlockRecord | None:
        logical_block_id = self.request_block_to_id.get(
            LogicalBlockKey(
                request_id=request_id, logical_block_id_in_req=logical_block_id_in_req
            )
        )
        if logical_block_id is None:
            return None
        return self.records.get(logical_block_id)

    def get_by_native_block_id(self, native_block_id: int) -> LogicalBlockRecord | None:
        logical_block_id = self.native_block_to_id.get(native_block_id)
        if logical_block_id is None:
            return None
        return self.records.get(logical_block_id)

    def get_request_records(self, request_id: str) -> list[LogicalBlockRecord]:
        logical_block_ids = self.request_to_ids.get(request_id, ())
        return [self.records[logical_block_id] for logical_block_id in logical_block_ids]

    def has_request(self, request_id: str) -> bool:
        return request_id in self.request_to_ids

    def remove_by_id(self, logical_block_id: int) -> None:
        record = self.records.pop(logical_block_id, None)
        if record is None:
            return

        key = LogicalBlockKey(
            request_id=record.request_id,
            logical_block_id_in_req=record.logical_block_id_in_req,
        )
        self.request_block_to_id.pop(key, None)

        request_ids = self.request_to_ids.get(record.request_id)
        if request_ids is not None:
            request_ids.discard(logical_block_id)
            if not request_ids:
                del self.request_to_ids[record.request_id]

        if record.native_block_id is not None:
            mapped_logical_block_id = self.native_block_to_id.get(record.native_block_id)
            if mapped_logical_block_id == logical_block_id:
                del self.native_block_to_id[record.native_block_id]

        self._remove_object_mapping(record.base_object_id, logical_block_id)
        self._remove_object_mapping(record.refine_object_id, logical_block_id)

    def remove_request(self, request_id: str) -> None:
        self.remove_request_calls += 1
        logical_block_ids = list(self.request_to_ids.get(request_id, ()))
        for logical_block_id in logical_block_ids:
            self.remove_by_id(logical_block_id)
        self.request_to_ids.pop(request_id, None)

    def mark_cpu_full_backup_completed(
        self,
        request_id: str,
        logical_block_id_in_req: int,
        native_block_id: int,
        cpu_block_id: int | None,
        cpu_block_sub_index: int | None,
    ) -> str:
        record = self.get_by_request_block(request_id, logical_block_id_in_req)
        if record is None:
            return "missing"
        if record.native_block_id != native_block_id:
            raise ValueError(
                "Native block mismatch while applying CPU backup completion: "
                f"request_id={request_id}, "
                f"logical_block_id_in_req={logical_block_id_in_req}, "
                f"expected_native_block_id={record.native_block_id}, "
                f"actual_native_block_id={native_block_id}"
            )
        if record.cpu_full_on_cpu:
            if (
                record.cpu_full_block_id == cpu_block_id
                and record.cpu_full_block_sub_index == cpu_block_sub_index
                and record.cpu_full_native_block_id == native_block_id
            ):
                return "duplicate_idempotent"
            raise ValueError(
                "Conflicting CPU FULL backup completion event for logical block: "
                f"request_id={request_id}, "
                f"logical_block_id_in_req={logical_block_id_in_req}, "
                f"existing_cpu_block_id={record.cpu_full_block_id}, "
                f"existing_cpu_block_sub_index={record.cpu_full_block_sub_index}, "
                f"new_cpu_block_id={cpu_block_id}, "
                f"new_cpu_block_sub_index={cpu_block_sub_index}"
            )
        record.cpu_full_on_cpu = True
        record.cpu_full_block_id = cpu_block_id
        record.cpu_full_block_sub_index = cpu_block_sub_index
        record.cpu_full_native_block_id = native_block_id
        record.base_on_cpu = False
        record.refine_on_cpu = False
        record.base_object_id = None
        record.refine_object_id = None
        return "applied"

    def stats(self) -> LogicalBlockStateTableStats:
        num_native_full_blocks = 0
        num_elastic_full_blocks = 0
        num_base_blocks = 0
        num_absent_blocks = 0
        for record in self.records.values():
            if record.representation == ElasticBlockRepresentation.NATIVE_FULL:
                num_native_full_blocks += 1
            elif record.representation == ElasticBlockRepresentation.ELASTIC_FULL:
                num_elastic_full_blocks += 1
            elif record.representation == ElasticBlockRepresentation.BASE:
                num_base_blocks += 1
            elif record.representation == ElasticBlockRepresentation.ABSENT:
                num_absent_blocks += 1

        return LogicalBlockStateTableStats(
            num_records=len(self.records),
            num_requests=len(self.request_to_ids),
            num_native_full_blocks=num_native_full_blocks,
            num_elastic_full_blocks=num_elastic_full_blocks,
            num_base_blocks=num_base_blocks,
            num_absent_blocks=num_absent_blocks,
            num_native_mappings=len(self.native_block_to_id),
            num_object_mappings=len(self.object_to_id),
        )

    def check_invariants(self) -> None:
        """Validate internal table/index consistency.

        This is an O(n) debug/test-only check. Do not call it in serving hot path.
        """
        for logical_block_id, record in self.records.items():
            assert record.logical_block_id == logical_block_id
            self._validate_representation(record)

            key = LogicalBlockKey(
                request_id=record.request_id,
                logical_block_id_in_req=record.logical_block_id_in_req,
            )
            assert self.request_block_to_id.get(key) == logical_block_id
            assert logical_block_id in self.request_to_ids.get(record.request_id, set())

            if record.native_block_id is not None:
                assert self.native_block_to_id.get(record.native_block_id) == logical_block_id

            if record.base_object_id is not None:
                assert self.object_to_id.get(record.base_object_id) == logical_block_id
            if record.refine_object_id is not None:
                assert self.object_to_id.get(record.refine_object_id) == logical_block_id

        for key, logical_block_id in self.request_block_to_id.items():
            record = self.records[logical_block_id]
            assert record.request_id == key.request_id
            assert record.logical_block_id_in_req == key.logical_block_id_in_req

        for request_id, logical_block_ids in self.request_to_ids.items():
            assert logical_block_ids
            for logical_block_id in logical_block_ids:
                record = self.records[logical_block_id]
                assert record.request_id == request_id

        for native_block_id, logical_block_id in self.native_block_to_id.items():
            record = self.records[logical_block_id]
            assert record.native_block_id == native_block_id

        for object_id, logical_block_id in self.object_to_id.items():
            record = self.records[logical_block_id]
            assert object_id in (record.base_object_id, record.refine_object_id)
