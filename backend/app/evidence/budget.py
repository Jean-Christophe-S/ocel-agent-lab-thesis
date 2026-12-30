from copy import deepcopy

from app.evidence.models import (
    EvidenceBudgetLedger,
    EvidenceBudgetRequest,
    EvidenceBudgetReservation,
    EvidencePolicy,
    EvidenceResourceUsage,
)


class EvidenceBudgetExceeded(RuntimeError):
    def __init__(self, resource: str) -> None:
        super().__init__(f"Evidence budget exhausted: {resource}.")
        self.resource = resource


class EvidenceBudgetTracker:
    """Reserves hard resources before work and records actual usage afterwards."""

    _RESOURCE_LIMITS = {
        "queries": "max_queries_per_run",
        "database_milliseconds": "max_database_milliseconds",
        "rows": "max_rows_returned",
        "bytes": "max_bytes_returned",
        "cells": "max_cells_returned",
        "prompt_tokens": "max_prompt_tokens",
        "provider_calls": "max_provider_calls_per_run",
    }

    def __init__(
        self,
        policy: EvidencePolicy,
        ledger: EvidenceBudgetLedger | None = None,
    ) -> None:
        self.policy = policy
        self.ledger = ledger or EvidenceBudgetLedger(
            policy_version=policy.policy_version
        )
        if self.ledger.policy_version != policy.policy_version:
            raise ValueError("Budget ledger policy version does not match the policy.")

    def reserve(
        self,
        reservation_id: str,
        request_signature: str,
        requested: EvidenceBudgetRequest,
    ) -> EvidenceBudgetReservation:
        if any(
            reservation.reservation_id == reservation_id
            for reservation in self.ledger.reservations
        ):
            raise ValueError(f"Duplicate evidence reservation: {reservation_id}")
        resources = EvidenceResourceUsage(
            queries=requested.queries,
            database_milliseconds=requested.database_milliseconds,
            rows=requested.rows,
            bytes=requested.bytes,
            cells=requested.cells,
            prompt_tokens=requested.prompt_tokens,
            provider_calls=requested.provider_calls,
        )
        self._assert_fits(resources)
        self._assert_soft_cost_can_start(requested.provider_worst_case_usd)
        reservation = EvidenceBudgetReservation(
            reservation_id=reservation_id,
            request_signature=request_signature,
            resources=resources,
            provider_worst_case_usd=requested.provider_worst_case_usd,
        )
        self.ledger.reservations.append(reservation)
        self.ledger.provider_estimated_usd += requested.provider_worst_case_usd
        return reservation

    def consume(
        self,
        reservation_id: str,
        actual: EvidenceResourceUsage,
        *,
        provider_actual_usd: float = 0.0,
    ) -> EvidenceBudgetLedger:
        reservation = self._pop_reservation(reservation_id)
        remaining_reserved = self._reserved_usage()
        for resource, policy_name in self._RESOURCE_LIMITS.items():
            total = (
                getattr(self.ledger.consumed, resource)
                + getattr(remaining_reserved, resource)
                + getattr(actual, resource)
            )
            if total > getattr(self.policy, policy_name):
                # Put the reservation back: failed accounting is not a partial write.
                self.ledger.reservations.append(reservation)
                raise EvidenceBudgetExceeded(resource)
        self.ledger.consumed = _add_usage(self.ledger.consumed, actual)
        self.ledger.provider_actual_usd += provider_actual_usd
        return deepcopy(self.ledger)

    def release(self, reservation_id: str) -> EvidenceBudgetLedger:
        self._pop_reservation(reservation_id)
        return deepcopy(self.ledger)

    def record_cache(self, *, hit: bool) -> None:
        if hit:
            self.ledger.cache_hits += 1
        else:
            self.ledger.cache_misses += 1

    def remaining(self) -> EvidenceResourceUsage:
        reserved = self._reserved_usage()
        return EvidenceResourceUsage(
            **{
                resource: max(
                    0,
                    getattr(self.policy, policy_name)
                    - getattr(self.ledger.consumed, resource)
                    - getattr(reserved, resource),
                )
                for resource, policy_name in self._RESOURCE_LIMITS.items()
            }
        )

    def snapshot(self) -> EvidenceBudgetLedger:
        return deepcopy(self.ledger)

    def _assert_fits(self, requested: EvidenceResourceUsage) -> None:
        remaining = self.remaining()
        for resource in self._RESOURCE_LIMITS:
            if getattr(requested, resource) > getattr(remaining, resource):
                raise EvidenceBudgetExceeded(resource)

    def _assert_soft_cost_can_start(self, new_estimate: float) -> None:
        ceiling = self.policy.soft_max_total_cost_usd
        if ceiling is None or new_estimate == 0:
            return
        already_reserved = sum(
            reservation.provider_worst_case_usd
            for reservation in self.ledger.reservations
        )
        if (
            self.ledger.total_run_actual_usd
            + self.ledger.provider_actual_usd
            + already_reserved
            + new_estimate
            > ceiling
        ):
            raise EvidenceBudgetExceeded("soft_provider_cost_estimate")

    def _reserved_usage(self) -> EvidenceResourceUsage:
        result = EvidenceResourceUsage()
        for reservation in self.ledger.reservations:
            result = _add_usage(result, reservation.resources)
        return result

    def _pop_reservation(self, reservation_id: str) -> EvidenceBudgetReservation:
        for index, reservation in enumerate(self.ledger.reservations):
            if reservation.reservation_id == reservation_id:
                return self.ledger.reservations.pop(index)
        raise ValueError(f"Unknown evidence reservation: {reservation_id}")


def _add_usage(
    left: EvidenceResourceUsage,
    right: EvidenceResourceUsage,
) -> EvidenceResourceUsage:
    return EvidenceResourceUsage(
        queries=left.queries + right.queries,
        database_milliseconds=(
            left.database_milliseconds + right.database_milliseconds
        ),
        rows=left.rows + right.rows,
        bytes=left.bytes + right.bytes,
        cells=left.cells + right.cells,
        prompt_tokens=left.prompt_tokens + right.prompt_tokens,
        provider_calls=left.provider_calls + right.provider_calls,
    )
