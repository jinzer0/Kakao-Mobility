"""Frozen contract version, explicit error hierarchy, and run status rules."""

from __future__ import annotations

from enum import Enum

CONTRACT_VERSION: str = "1.0.0"


class ContractError(Exception):
    """Base exception for all frozen G0 contract violations."""


class SchemaValidationError(ContractError):
    """Raised when input/output data violates a frozen schema or type rule."""


class NonFiniteValueError(SchemaValidationError):
    """Raised when NaN, +Infinity, or -Infinity is encountered where forbidden."""


class OutOfCityError(ContractError):
    """Raised when a coordinate falls outside the configured 3x3 city boundary."""


class NoRouteError(ContractError):
    """Raised when no valid directed path exists between two road nodes."""


class DuplicateIdError(ContractError):
    """Raised when a duplicate identifier is detected in a unique collection."""


class FutureLeakageError(ContractError):
    """Raised when future information (available_at > as_of or target leakage) is detected."""


class InvalidLogError(ContractError):
    """Raised when a replay/state log is corrupt, out-of-order, or version-mismatched."""


class EmptySupplyError(ContractError):
    """Raised when an operation requires available vehicles but supply is empty."""


class ZeroDemandError(ContractError):
    """Raised when an operation explicitly cannot proceed with zero demand."""


class BudgetExceededError(ContractError):
    """Raised when a proposed or applied incentive would exceed remaining budget."""


class RunStatus(str, Enum):
    """Canonical lifecycle status for pipeline and simulation runs.

    Rule: A failed run MUST NEVER emit a completion/success marker.
    """

    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class WaitRule(str, Enum):
    """Explicit wait/rejection behavior rules for dispatch and traffic engine."""

    QUEUE_UNTIL_SUPPLY = "queue_until_supply"
    CANCEL_ON_MAX_WAIT = "cancel_on_max_wait"
    REJECT_OUT_OF_CITY = "reject_out_of_city"
    REJECT_NO_ROUTE = "reject_no_route"
    WAIT_AT_STOP_LINE = "wait_at_stop_line"
    SKIP_INCENTIVE_ON_ZERO_BUDGET = "skip_incentive_on_zero_budget"
    SKIP_REPOSITION_ON_ZERO_DEMAND = "skip_reposition_on_zero_demand"
