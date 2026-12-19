"""QEMU VM handle for running microVMs.

Provides the QemuVM class which represents a running QEMU microVM and handles
code execution, file transfer, state management, QEMU events, and resource cleanup.
"""

import asyncio
import binascii
import contextlib
import errno
import json
import logging
import os
import signal
import sys
from collections import deque
from collections.abc import Callable, Coroutine
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Final, NoReturn, cast
from uuid import uuid4

import psutil
from pydantic import ValidationError
from tenacity import (
    retry_if_exception_type,
    wait_random_exponential,
)

from exec_sandbox import constants
from exec_sandbox.aio_utils import AsyncRetrying, await_settled, run_to_end
from exec_sandbox.cgroup import NO_CGROUP_STATS, Cgroup
from exec_sandbox.exceptions import (
    CommunicationError,
    ErrorCode,
    InternalError,
    InvalidInputError,
    OutcomeUnknownError,
    SandboxError,
    TransientError,
)
from exec_sandbox.guest_agent_protocol import (
    NO_UTF8_FORM,
    ExecuteCodeRequest,
    FileChunkResponseMessage,
    FileListMessage,
    FileReadCompleteMessage,
    FileWriteAckMessage,
    ListFilesRequest,
    PingRequest,
    PongMessage,
    ReadFileRequest,
    StreamingErrorMessage,
    StreamingMessage,
    WriteFileRequest,
    request_line,
    utf8_size,
)
from exec_sandbox.guest_channel import (
    DualPortChannel,
    OperationInbox,
    StreamDeadlineExceededError,
    StreamResult,
    consume_stream,
)
from exec_sandbox.models import ExecutionResult, ExposedPort, FileInfo, TimingBreakdown
from exec_sandbox.permission_utils import get_expected_socket_uid
from exec_sandbox.platform_utils import detect_host_os
from exec_sandbox.qmp_client import QmpClient
from exec_sandbox.qmp_events import QmpEvent, QmpEventWatch
from exec_sandbox.vm_spec import VmSpec
from exec_sandbox.vm_timing import VmTiming
from exec_sandbox.vm_types import VALID_STATE_TRANSITIONS, AccelType, VmState
from exec_sandbox.vm_working_directory import VmWorkingDirectory

if TYPE_CHECKING:
    from exec_sandbox.admission import ResourceReservation
    from exec_sandbox.files.locks import EntryLease
    from exec_sandbox.platform_utils import ProcessWrapper

logger = logging.getLogger(__name__)


def _outcome_unknown(message: str, *, context: dict[str, Any]) -> OutcomeUnknownError:
    """The OutcomeUnknownError (GUEST_OUTCOME_UNKNOWN) of a call dispatched, then lost."""
    return OutcomeUnknownError(
        message, code=ErrorCode.GUEST_OUTCOME_UNKNOWN, context=context, hint=None, instance_id=None
    )


_HOST_DISK_FULL = "stopped: the host disk is full (a write to its home disk found no space)"
"""Why a VM that QEMU paused at ENOSPC fails its calls (QemuVM._stop_for_full_host_disk)."""


def _crashed(message: str, *, context: dict[str, Any]) -> TransientError:
    """The TransientError (QEMU_CRASHED) of a QEMU that exited during boot."""
    return TransientError(message, code=ErrorCode.QEMU_CRASHED, context=context, hint=None, instance_id=None)


def _write_all_bytes(sink: IO[bytes], data: bytes) -> None:
    """Write one buffer completely or reject a non-progressing destination.

    Raw (unbuffered) IO[bytes] writers may short-write; loop until done.
    A raw non-blocking writer returns None (would-block) and a broken writer
    can over-report progress — both would silently corrupt the file, so both
    are rejected as OSError like any other non-progressing destination.
    """
    offset = 0
    while offset < len(data):
        # IO[bytes] types write() as -> int, but raw non-blocking writers
        # return None at runtime (io.RawIOBase.write would-block contract).
        written = cast("int | None", sink.write(data[offset:]))
        remaining = len(data) - offset
        if written is None or written <= 0 or written > remaining:
            raise OSError(
                f"read_file destination made no write progress: returned {written!r} for {remaining} remaining bytes"
            )
        offset += written


def _source_extent(stream: IO[bytes]) -> tuple[int | None, int | None]:
    """Where write_file's source stands and the bytes left after it (0 for a stream past its end).
    (None, None): not seekable, or no position (a duck-typed reader); (start, None): no end to
    seek to (a procfs file refuses SEEK_END). Blocking: a seek to the end can wait for a network
    file's server, or read a compressed stream to its end.

    Raises:
        OSError, ValueError: the seek back to its start failed (the stream moved); ValueError
            also from a closed stream
    """
    try:
        if not stream.seekable():
            return None, None
        start = stream.tell()
    except (AttributeError, OSError):
        return None, None
    try:
        stream.seek(0, os.SEEK_END)
        end: int | None = stream.tell()
    except OSError:  # a failed seek leaves the position as it was
        end = None
    stream.seek(start)
    return start, None if end is None else max(0, end - start)


_HOME_DISK_LIMITS: Final[dict[str, str | int]] = {
    "device": constants.HOME_DRIVE_ID,
    "bps_rd": 0,
    "bps_wr": 0,
    "iops_rd": 0,
    "iops_wr": 0,
    **constants.DISK_IO_LIMITS,
}
"""block_set_io_throttle arguments of the home disk's command-line limits. The command sets
every limit: one left out is 0, and each *_max_length takes QEMU's default (1 s), as on the
command line. With some limit on (write_file never turns them all off), the drive keeps the
throttle group the command line gave it (the drive id): no `group` is passed."""

_HOME_DISK_UPLOAD_LIMITS: Final[dict[str, str | int]] = {
    **_HOME_DISK_LIMITS,
    "bps": 0,
    "bps_max": 0,
}
"""The same with no bandwidth limit (write_file). The IOPS limits stay: with a limit on, the
drive keeps its throttle group, and QEMU does not drain it as it does when every limit is 0."""


_CALLER_PATH_ERRNOS = frozenset(
    {
        errno.ENOENT,
        errno.EACCES,
        errno.EPERM,
        errno.EROFS,
        errno.ENOTDIR,
        errno.EISDIR,
        errno.ELOOP,
        errno.ENAMETOOLONG,
        errno.EEXIST,
    }
)
"""Errors of a local path the caller gave that the same call gets again: missing, no access, a
read-only disk, a file in the path, a folder at it, a symlink loop, too long, taken."""


def local_path_error(
    error: OSError | ValueError, *, failure: str, path: Path | None, context: dict[str, Any]
) -> InvalidInputError | TransientError:
    """The error of a local path the caller gave (write_file's source, read_file's destination).
    One the caller can fix (_CALLER_PATH_ERRNOS; ValueError: a NUL byte or no file name) is
    InvalidInputError ARGUMENT_INVALID. Any other is this host's and can pass later (disk full,
    quota, I/O error, out of file handles or memory): TransientError LOCAL_DISK."""
    if isinstance(error, ValueError):  # its text names the fault; the path is not printed (a NUL byte)
        return InvalidInputError(
            f"{failure} ({error})", code=ErrorCode.ARGUMENT_INVALID, context=context, hint=None, instance_id=None
        )
    reason = error.strerror or str(error)
    message = f"{failure} ({reason})" if path is None else f"{failure} ({reason}): {path}"
    context = {**context, "errno": error.errno}
    if error.errno in _CALLER_PATH_ERRNOS:
        return InvalidInputError(message, code=ErrorCode.ARGUMENT_INVALID, context=context, hint=None, instance_id=None)
    return TransientError(message, code=ErrorCode.LOCAL_DISK, context=context, hint=None, instance_id=None)


_DESTINATION_FAILURE: Final = "read_file could not write the local destination"
_SOURCE_FAILURE: Final = "write_file could not read the local source"


def _local_file_error(
    error: OSError | ValueError, *, failure: str, vm_id: str, path: str
) -> InvalidInputError | TransientError:
    """local_path_error of the local side of a file call: read_file's destination
    (_DESTINATION_FAILURE) or write_file's source (_SOURCE_FAILURE); *path* is the guest file."""
    return local_path_error(error, failure=f"VM {vm_id} {failure}", path=None, context={"vm_id": vm_id, "path": path})


async def _local_file_job[T](call: Callable[[], T], *, failure: str, vm_id: str, path: str) -> T:
    """Run one job on the local side of a file call to its end (a worker thread). Its OSError
    or ValueError is this host's or the caller's (_local_file_error), never the guest's
    (GUEST_UNAVAILABLE)."""
    try:
        return await run_to_end(call)
    except (OSError, ValueError) as e:
        raise _local_file_error(e, failure=failure, vm_id=vm_id, path=path) from e


def guest_error_to_exception(
    msg: StreamingErrorMessage,
    vm_id: str,
    *,
    operation: str,
) -> SandboxError:
    """Map a guest StreamingErrorMessage to the matching SandboxError.

    Args:
        msg: The error message from the guest agent.
        vm_id: VM identifier for context.
        operation: Operation name for the message prefix and context (e.g., "write_file
            '/a'").

    Returns:
        The error (not raised, caller raises): TransientError GUEST_UNAVAILABLE
        when the command never ran or the guest stopped it at its deadline (an
        exec's timeout is a result: execute drops this error for it), InvalidInputError
        for bad input, a path or a guest I/O failure, or a command the guest agent
        does not know (another release's agent), InternalError GUEST_PROTOCOL for
        the other request, protocol and unknown errors.
    """
    context: dict[str, object] = {
        "vm_id": vm_id,
        "error_type": msg.error_type,
        "guest_message": msg.message,
        "operation": operation,
    }
    formatted = f"{operation}: [{msg.error_type}] {msg.message}"

    cls: type[SandboxError]
    match msg.error_type:
        case constants.GuestErrorType.TIMEOUT | constants.GuestErrorType.EXECUTION:
            cls, code = TransientError, ErrorCode.GUEST_UNAVAILABLE  # never ran, or stopped at the guest's deadline
        case constants.GuestErrorType.ENV_VAR:
            cls, code = InvalidInputError, ErrorCode.ENV_VAR_INVALID
        case constants.GuestErrorType.CODE:
            cls, code = InvalidInputError, ErrorCode.CODE_INVALID
        case constants.GuestErrorType.PACKAGE:  # format, not allow-list: the guest has no allow-list
            cls, code = InvalidInputError, ErrorCode.ARGUMENT_INVALID
        case constants.GuestErrorType.OUTPUT_LIMIT:
            cls, code = InvalidInputError, ErrorCode.OUTPUT_LIMIT
        case constants.GuestErrorType.PATH:
            cls, code = InvalidInputError, ErrorCode.PATH_INVALID
        case constants.GuestErrorType.IO:
            cls, code = InvalidInputError, ErrorCode.GUEST_IO
        case constants.GuestErrorType.REQUEST if msg.message.startswith(_UNKNOWN_COMMAND):
            # The guest agent of another release (a VM it saved): this VM cannot take the call
            cls, code = InvalidInputError, ErrorCode.ARGUMENT_INVALID
            formatted = (
                f"{operation}: the guest agent of this VM does not know this command (another "
                f"exec-sandbox release started the VM): {msg.message}"
            )
        case _:  # REQUEST, PROTOCOL, unknown
            cls, code = InternalError, ErrorCode.GUEST_PROTOCOL
    return cls(formatted, code=code, context=context, hint=None, instance_id=None)


_UNKNOWN_COMMAND: Final = "Invalid command: unknown variant"
"""Start of the guest agent's request_error for a command it does not know (serde's
"unknown variant" text, as every release of the agent writes it)."""


# Use native zstd module (Python 3.14+) or backports.zstd
if sys.version_info >= (3, 14):
    from compression import zstd
else:
    from backports import zstd


@dataclass(frozen=True, slots=True)
class QemuDiagnostics:
    """Crash diagnostics snapshot from a QEMU VM process.

    Captures the console ring buffer (QEMU stdout and stderr lines, from the
    drain task), signal info, and host environment for structured logging and
    error context.
    """

    vm_id: str
    exit_code: int | None
    signal_name: str  # "" if not signal-killed
    console_log: str  # full ring buffer join (already bounded by CONSOLE_RING_LINES)
    accel_type: str  # "hvf" | "tcg" | "kvm"
    host_os: str  # "macos" | "linux" | "unknown"


class QemuVM:
    """Handle to running QEMU microVM.

    Lifecycle managed by VmManager (VmManager.destroy_vm ends it).
    Communicates via DualPortChannel (dual-port virtio-serial).

    Attributes:
        vm_id: Unique VM identifier format: {tenant_id}-{task_id}-{uuid4}
        process: QEMU subprocess handle
        cgroup: the VM's cgroup v2 (limits, stats, the end of its processes); None without one
        workdir: Working directory containing all VM temp files
        gvproxy_proc: gvproxy-wrapper process (network access or exposed ports), or None
        gvproxy_log_task: Optional background task draining gvproxy stdout/stderr
    """

    def __init__(
        self,
        vm_id: str,
        *,
        process: "ProcessWrapper",
        cgroup: Cgroup | None,
        workdir: VmWorkingDirectory,
        channel: DualPortChannel,
        spec: VmSpec,
        console_lines: deque[str],
        base_image: Path,
        packages_image: Path | None,
        accel_type: AccelType,
        gvproxy_proc: "ProcessWrapper | None",
        qemu_log_task: asyncio.Task[None] | None,
        gvproxy_log_task: asyncio.Task[None] | None,
        device_layout: str,
    ):
        """Initialize VM handle.

        Args:
            vm_id: Unique VM identifier (scoped by tenant_id)
            process: Running QEMU subprocess (ProcessWrapper for PID-reuse safety)
            cgroup: the VM's cgroup (None: this host gave it none)
            workdir: Working directory: overlay and sockets (the home disk is outside it:
                VmWorkingDirectory.home_disk)
            channel: Communication channel for guest agent
            spec: Creation settings of this VM (stored with a saved instance)
            console_lines: In-memory ring buffer of QEMU console output lines (for error diagnostics)
            base_image: Base image the VM runs on (a saved instance records its digest)
            packages_image: L2 packages image the VM runs on, None without packages
            accel_type: Accelerator in this VM's QEMU command (TCG when emulation is forced)
            gvproxy_proc: Optional gvproxy-wrapper process (ProcessWrapper)
            qemu_log_task: Background task draining QEMU stdout/stderr (prevents pipe deadlock)
            gvproxy_log_task: Background task draining gvproxy stdout/stderr (prevents pipe deadlock)
            device_layout: The guest-visible devices of its QEMU command (qemu_cmd.device_layout):
                a save records it, a load compares it with the command it would run
        """
        self.vm_id = vm_id
        self.process = process
        self.cgroup = cgroup
        self.workdir = workdir
        self.channel = channel
        self.spec = spec
        self.console_lines = console_lines
        self.base_image = base_image
        self.packages_image = packages_image
        self.accel_type = accel_type
        self.gvproxy_proc = gvproxy_proc
        self.qemu_log_task = qemu_log_task
        self.gvproxy_log_task = gvproxy_log_task
        self.device_layout = device_layout
        self._state = VmState.CREATING
        self._cleanup_lock = asyncio.Lock()
        self._process_exit_task: asyncio.Task[int] | None = None
        # Timing instrumentation (set by VmManager.create_vm and restore_vm)
        self.timing = VmTiming()
        # Resource reservation from admission controller (set by VmManager at the launch; None:
        # the VM holds no admission slot, which prevents a double release in destroy_vm)
        self.resource_reservation: ResourceReservation | None = None
        # Port forwarding: the resolved port mappings, set by VmManager at create and
        # restore (Session.exposed_ports reports them)
        self.exposed_ports: list[ExposedPort] = []
        # Restored from a saved state (VmManager.restore_vm: L1 template or saved instance), not cold booted
        self.l1_restored: bool = False
        # The next exec asks the REPL to reseed its random generators (set by VmManager.restore_vm:
        # every copy of one saved state starts with the same generator state)
        self.reseed_next_exec: bool = False
        # Previous nr_throttled from cgroup cpu.stat (for delta-based warning)
        self._prev_nr_throttled: int = 0
        # Reads the QEMU events (start_event_watch); ends with QEMU
        self._event_watch = QmpEventWatch(
            path=workdir.qmp_events_socket,
            expected_uid=get_expected_socket_uid(workdir.use_qemu_vm_user),
            vm_id=vm_id,
            qemu_exit_code=lambda: self.process.returncode,
            on_event=self._on_qmp_event,
            on_connect=self._check_block_io_status,
        )
        # Context of the host-disk-full stop (_check_host_disk), None while the disk has room
        self._host_disk_full: dict[str, Any] | None = None
        # Last state (open) of each guest agent port that VSERPORT_CHANGE told (_on_guest_port_change)
        self._guest_port_open: dict[str, bool] = {}
        # QEMU sent SHUTDOWN: it ends (quit after a save that stops the VM, a signal, a guest poweroff)
        self._qemu_shut_down = False
        # This VM's shares of the leases on the cache entries it runs on (set by VmManager at
        # the spawn): eviction skips those entries until QEMU's death is confirmed
        self.cache_leases: tuple[EntryLease, ...] = ()
        # SHA-256 of base_image and packages_image when QEMU opened them (set by VmManager
        # at the spawn; None: unknown). A save records these, not the files at those paths
        # now: a file rebuilt there since holds other bytes than the VM runs on.
        self.base_image_digest: str | None = None
        self.packages_image_digest: str | None = None
        # The kernel and initramfs the guest booted (a restore: the saved ones), as a save
        # records them (GuestFacts)
        self.kernel_digest: str | None = None
        self.initramfs_digest: str | None = None
        # The rate of the counter the guest's clock runs on, from its boot (a restore: the
        # saved one; None: its boot host had no exact source), as a save records it (GuestFacts)
        self.counter_hz: int | None = None
        # The machine type QEMU runs, as it resolves the -M value (set by VmManager at the
        # spawn from the cached machine type probe; None: unknown): a save records it
        self.machine_type: str | None = None
        # The domains its gvproxy lets it reach with the network on (empty: all), set at the
        # spawn: the spec's resolved at its boot, a saved instance's from its save. A save
        # records it: the policy at save stays the policy of every load
        self.egress_domains: tuple[str, ...] = ()

    @property
    def use_qemu_vm_user(self) -> bool:
        """Whether QEMU runs as qemu-vm user."""
        return self.workdir.use_qemu_vm_user

    @property
    def qmp_socket(self) -> Path:
        """Path to QMP control socket (from workdir)."""
        return self.workdir.qmp_socket

    @property
    def cleanup_lock(self) -> asyncio.Lock:
        """Serialize all direct and manager-owned cleanup attempts."""
        return self._cleanup_lock

    @property
    def state(self) -> VmState:
        """Current VM state."""
        return self._state

    def transition_state(self, new_state: VmState) -> None:
        """Transition VM to new state with validation.

        Validates state transition against VALID_STATE_TRANSITIONS to prevent
        invalid state changes (e.g., DESTROYED -> READY).

        Args:
            new_state: Target state to transition to

        Raises:
            InternalError: INTERNAL if the transition is invalid for the current state
        """
        # No await from the check to the set: no other coroutine sees a half-made move
        allowed_transitions = VALID_STATE_TRANSITIONS[self._state]
        if new_state not in allowed_transitions:
            raise InternalError(
                f"Invalid state transition: {self._state.value} -> {new_state.value}",
                code=ErrorCode.INTERNAL,
                context={
                    "vm_id": self.vm_id,
                    "current_state": self._state.value,
                    "target_state": new_state.value,
                    "allowed_transitions": [s.value for s in allowed_transitions],
                },
                hint=None,
                instance_id=None,
            )

        old_state = self._state
        self._state = new_state
        logger.debug(
            "VM state transition",
            extra={
                "debug_category": "lifecycle",
                "vm_id": self.vm_id,
                "old_state": old_state.value,
                "new_state": new_state.value,
            },
        )

    async def execute(  # noqa: PLR0915
        self,
        code: str,
        timeout_seconds: int,
        *,
        env_vars: dict[str, str] | None,
        on_stdout: Callable[[str], None] | None,
        on_stderr: Callable[[str], None] | None,
    ) -> ExecutionResult:
        """Execute code via guest agent communication.

        Implementation:
        1. Connect to guest via dual-port virtio-serial channel
        2. Send execution request JSON with action, language, code, reseed, timeout, env_vars
        3. Stream the output until the completion event, within the hard timeout
        4. Build the result: stdout, stderr, exit_code, execution_time_ms (guest), and
           the CPU time, memory peak and throttling of the VM cgroup (host)

        Timeout Architecture (3-layer system):
        1. Init timeout (GUEST_CONNECT_TIMEOUT_SECONDS, 5s): Connection establishment to guest agent
        2. Soft timeout (timeout_seconds): Guest agent enforcement (sent in request)
        3. Hard timeout (timeout_seconds + EXECUTION_TIMEOUT_MARGIN_SECONDS): Host watchdog

        Example: timeout_seconds=30
        - connect(5s) - Fixed init window for socket establishment
        - consume_stream(timeout=40s) - 30s soft + 10s bounded-infrastructure margin
        - Guest enforces 30s of user code; the host also budgets readiness and cleanup

        Args:
            code: Code to execute in guest VM
            timeout_seconds: Maximum execution time (enforced by the guest agent; the host
                deadline adds EXECUTION_TIMEOUT_MARGIN_SECONDS)
            env_vars: Environment variables for code execution, or None
            on_stdout: Callback for real-time stdout streaming, or None.
                If the callback raises, it is disabled for the remainder of the
                execution (output collection is unaffected).
            on_stderr: Callback for real-time stderr streaming, or None.
                Same defensive semantics as on_stdout.

        Returns:
            ExecutionResult with stdout, stderr, exit code, and resource usage

        Raises:
            InvalidInputError: CODE_INVALID (code empty, only white space, or
                with null bytes: the guest checks these; Session.exec refuses a
                surrogate and a size above MAX_CODE_SIZE first),
                ENV_VAR_INVALID (a refused name, control characters, a surrogate,
                size limits), OUTPUT_LIMIT (stdout or stderr exceeded
                guest-enforced size limits); PATH_INVALID, GUEST_IO or
                ARGUMENT_INVALID when the guest answers with a path, I/O or
                package error (guest_error_to_exception).
            TransientError: GUEST_UNAVAILABLE on a failure before dispatch
                (connect failure or timeout, guest readiness gate, a REPL that
                cannot start (a VM that the guest retired after exit code 137
                included), stdin write failure, host deadline before command
                dispatch). Code never ran.
                LOCAL_DISK when QEMU stopped the VM because the host disk is full (the VM
                is then non-reusable; a call in flight then raised OutcomeUnknownError)
            InternalError: INTERNAL (VM not in READY state), GUEST_PROTOCOL
                (protocol/request corruption).
            OutcomeUnknownError: GUEST_OUTCOME_UNKNOWN when the transport is
                lost after dispatch (socket EOF, QEMU crash, a guest that closed
                its port, hard deadline): the code may have run; reconcile side
                effects before retrying.

        Failure modes:
            System/infrastructure errors (raised as exceptions):
                - TransientError: failure before dispatch — code never ran,
                  caller can retry
                - OutcomeUnknownError: transport lost after dispatch (socket
                  EOF, QEMU crash, a closed guest port, hard deadline) —
                  reconcile before retrying;
                  a died-mid-REPL-spawn guest surfaces here
                - InternalError: protocol/request corruption
            User code results (returned as ExecutionResult, not retryable):
                - exit_code=0: success
                - exit_code>0: code error
                - exit_code>128: killed by signal (128 + signal_number)
                - exit_code=-1: execution timeout (code ran too long)
        """
        self._check_host_disk()
        # READY, then EXECUTING with no await between (transition_state does not yield)
        if self._state != VmState.READY:
            raise InternalError(
                f"Cannot execute in state {self._state.value}, must be READY",
                code=ErrorCode.INTERNAL,
                context={
                    "vm_id": self.vm_id,
                    "current_state": self._state.value,
                    "language": self.spec.language,
                },
                hint=None,
                instance_id=None,
            )
        self.transition_state(VmState.EXECUTING)

        # Prepare execution request
        timeout_phase = "connect"
        hard_timeout = timeout_seconds + constants.EXECUTION_TIMEOUT_MARGIN_SECONDS

        try:
            request = ExecuteCodeRequest(
                language=self.spec.language,
                code=code,
                reseed=self.reseed_next_exec,
                timeout=timeout_seconds,
                env_vars=env_vars or {},
            )
        except ValidationError as e:
            # Translate Pydantic structural errors through the same path as guest-agent errors so
            # all error mapping lives in one place. The code field has no constraint (Session.exec
            # checks the code first): an error on a field other than env_vars is the host's own
            # request error. Field and reason only, never the values: str(e) holds every env var
            # value (credentials), and the CLI prints the message. No cause, for the same reason.
            errors = e.errors(include_url=False, include_input=False, include_context=False)
            error_type = (
                constants.GuestErrorType.ENV_VAR
                if any("env_vars" in err["loc"] for err in errors)
                else constants.GuestErrorType.REQUEST
            )
            reasons = "; ".join(f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in errors)
            msg = StreamingErrorMessage(message=f"Invalid request: {reasons}", error_type=error_type.value)
            exc = guest_error_to_exception(msg, self.vm_id, operation="execute")
            if isinstance(exc, InvalidInputError):
                # Input was invalid but VM is fine — restore READY for session reuse
                with contextlib.suppress(InternalError):
                    self.transition_state(VmState.READY)
            raise exc from None

        try:
            # Connect to guest agent with timing
            # Fixed init timeout (connection establishment, independent of execution timeout)
            connect_start = asyncio.get_running_loop().time()
            await self.channel.connect(constants.GUEST_CONNECT_TIMEOUT_SECONDS)
            connect_ms = round((asyncio.get_running_loop().time() - connect_start) * 1000)

            # Stream execution output to console
            # Hard timeout = soft timeout (guest enforcement) + margin (host watchdog)
            # Error handler: input validation restores READY and raises,
            # timeout falls through to consume_stream's default (exit_code=-1),
            # all other errors raise as infrastructure failures.
            async def _handle_exec_error(msg: StreamingErrorMessage) -> None:
                exc = guest_error_to_exception(msg, self.vm_id, operation="execute")
                # Recoverable input errors: VM is fine, restore READY for session reuse
                if isinstance(exc, InvalidInputError):
                    if msg.error_type == constants.GuestErrorType.OUTPUT_LIMIT:
                        self.reseed_next_exec = False  # the REPL ran the code, after its reseed
                    with contextlib.suppress(InternalError):
                        self.transition_state(VmState.READY)
                    raise exc
                # Timeout: code ran too long — this is a user code result, not infrastructure.
                # Fall through to consume_stream's default handling (exit_code=-1 + stderr message).
                if msg.error_type == constants.GuestErrorType.TIMEOUT:
                    # With the guest's [repl-timeout] line (console): where the exec waited
                    report = next((line for line in reversed(self.console_lines) if "[repl-timeout]" in line), "")
                    logger.warning(
                        f"Execution timeout: [{msg.error_type}] {msg.message}" + (f"\n  {report}" if report else ""),
                        extra={
                            "vm_id": self.vm_id,
                            "error_message": msg.message,
                            "error_type": msg.error_type,
                        },
                    )
                    return
                # All other guest errors = infrastructure/system failures.
                # Code never ran or system is broken — raise for caller to handle.
                raise exc

            timeout_phase = "execution"
            result = await self._consume_while_qemu_alive(
                consume_stream(
                    self.channel,
                    request,
                    timeout=hard_timeout,
                    vm_id=self.vm_id,
                    on_stdout=on_stdout,
                    on_stderr=on_stderr,
                    on_error=_handle_exec_error,
                ),
                soft_timeout_seconds=timeout_seconds,
                hard_timeout_seconds=hard_timeout,
            )
            # A result (or OUTPUT_LIMIT, above): the REPL reseeded before the code, or it ended (it
            # died, or the guest killed it at the timeout) and the next exec gets a new REPL with
            # new seeds. A refusal of the code or the env vars (host or guest, before the REPL
            # reads the request) or a failure keeps the flag: one more reseed is harmless
            self.reseed_next_exec = False

            # Measure external resources from host (cgroup v2)
            stats = NO_CGROUP_STATS if self.cgroup is None else self.cgroup.stats()
            external_nr_throttled = stats.nr_throttled

            if external_nr_throttled is not None and external_nr_throttled > self._prev_nr_throttled:
                new_throttles = external_nr_throttled - self._prev_nr_throttled
                logger.warning(
                    "VM CPU throttled by cgroup — consider increasing cpu_cores or DEFAULT_VM_CPU_OVERHEAD_CORES",
                    extra={
                        "vm_id": self.vm_id,
                        "nr_throttled_delta": new_throttles,
                        "nr_throttled_total": external_nr_throttled,
                    },
                )
            if external_nr_throttled is not None:
                self._prev_nr_throttled = external_nr_throttled

            # Debug log final execution output
            logger.debug(
                "Code execution complete",
                extra={
                    "vm_id": self.vm_id,
                    "exit_code": result.exit_code,
                    "execution_time_ms": result.execution_time_ms,
                    "stdout_len": len(result.stdout),
                    "stderr_len": len(result.stderr),
                    "stdout": result.stdout[:500],
                    "stderr": result.stderr[:500] if result.stderr else None,
                },
            )

            # Parse result with both internal (guest) and external (host) measurements.
            # execute_ms is a placeholder: the session measures the whole call.
            exec_result = ExecutionResult(
                stdout=result.stdout,
                stderr=result.stderr,
                exit_code=result.exit_code,
                execution_time_ms=result.execution_time_ms,  # Guest-reported
                external_cpu_time_ms=stats.cpu_time_ms or None,  # Host-measured
                external_memory_peak_mb=stats.peak_memory_mb or None,  # Host-measured
                external_cpu_nr_throttled=external_nr_throttled,  # Host-measured
                timing=TimingBreakdown(execute_ms=0, connect_ms=connect_ms),
                spawn_ms=result.spawn_ms,  # Guest-reported granular timing
                process_ms=result.process_ms,  # Guest-reported granular timing
            )

            # Success - transition back to READY for reuse (if not destroyed)
            try:
                self.transition_state(VmState.READY)
            except InternalError as e:
                # VM destroyed while executing, skip transition
                logger.debug(
                    "VM destroyed during execution, skipping READY transition",
                    extra={"vm_id": self.vm_id, "error": str(e)},
                )
            return exec_result

        except asyncio.CancelledError:
            logger.warning(
                "Code execution cancelled",
                extra={"vm_id": self.vm_id, "language": self.spec.language},
            )
            # Re-raise to propagate cancellation
            raise
        except StreamDeadlineExceededError as e:
            context = {
                "vm_id": self.vm_id,
                "timeout_seconds": timeout_seconds,
                "soft_timeout_seconds": timeout_seconds,
                "hard_timeout_seconds": hard_timeout,
                "timeout_margin_seconds": constants.EXECUTION_TIMEOUT_MARGIN_SECONDS,
                "timeout_phase": timeout_phase,
                "timeout_source": "total_stream_deadline",
                "language": self.spec.language,
                **await self.deadline_diagnostics(operation="execute"),
            }
            raise _outcome_unknown(
                f"VM {self.vm_id} execution exceeded {hard_timeout}s host deadline "
                f"({timeout_seconds}s guest timeout + "
                f"{constants.EXECUTION_TIMEOUT_MARGIN_SECONDS}s infrastructure margin) "
                "after command dispatch",
                context=context,
            ) from e
        except TimeoutError as e:
            deadline = await self.deadline_diagnostics(operation="execute")
            if timeout_phase == "connect":
                raise self._guest_unavailable(
                    f"VM {self.vm_id} guest connection timed out before execution dispatch",
                    context={
                        "vm_id": self.vm_id,
                        "timeout_seconds": timeout_seconds,
                        "connect_attempt_timeout_seconds": constants.GUEST_CONNECT_TIMEOUT_SECONDS,
                        "timeout_phase": timeout_phase,
                        "language": self.spec.language,
                        **deadline,
                    },
                ) from e
            raise _outcome_unknown(
                f"VM {self.vm_id} execution transport timed out before a terminal event",
                context={
                    "vm_id": self.vm_id,
                    "language": self.spec.language,
                    "soft_timeout_seconds": timeout_seconds,
                    "hard_timeout_seconds": hard_timeout,
                    "timeout_phase": timeout_phase,
                    "timeout_source": "nested_transport",
                    **deadline,
                },
            ) from e
        except (OSError, ValidationError, RuntimeError, CommunicationError) as e:
            raise self._guest_unavailable(
                f"VM {self.vm_id} communication failed: {e}",
                context={
                    "vm_id": self.vm_id,
                    "language": self.spec.language,
                    "error_type": type(e).__name__,
                },
            ) from e

    async def _consume_while_qemu_alive(
        self,
        stream: Coroutine[object, object, StreamResult],
        *,
        soft_timeout_seconds: int,
        hard_timeout_seconds: int,
    ) -> StreamResult:
        """Race execution streaming against QEMU process death.

        A terminal guest frame routed before socket EOF wins over process
        death. The channel uses a bounded EOF-drain window; prolonged consumer
        backpressure therefore resolves conservatively as outcome-unknown.
        QEMU death is also published through the channel's out-of-band failure
        signal instead of consuming a bounded data-queue slot.
        """
        stream_task = asyncio.create_task(stream)
        death_task = self._get_process_exit_task()
        try:
            done, _pending = await asyncio.wait(
                {stream_task, death_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if stream_task in done and death_task not in done:
                result = await stream_task
                # Let the VM-lifetime waiter publish a process exit that was
                # delivered in the same scheduling turn as the terminal frame.
                await asyncio.sleep(0)
                if not death_task.done():
                    return result

            exit_code = await death_task
            await self.channel.fail_pending_operations(f"QEMU exited during execution with code {exit_code}")
            try:
                result = await stream_task
            except OutcomeUnknownError as error:
                raise _outcome_unknown(
                    f"QEMU exited during execution before a terminal guest event: {error}",
                    context={
                        "vm_id": self.vm_id,
                        "language": self.spec.language,
                        "exit_code": exit_code,
                        "soft_timeout_seconds": soft_timeout_seconds,
                        "hard_timeout_seconds": hard_timeout_seconds,
                    },
                ) from error
            except (SandboxError, CommunicationError):
                # A parsed terminal guest error, or a transport failure before
                # dispatch (CommunicationError, internal: execute() turns it into
                # GUEST_UNAVAILABLE), is a known operation outcome, but the VM
                # that reported it has exited and is not reusable.
                self.begin_destroy()
                raise
            except Exception as error:
                raise _outcome_unknown(
                    f"QEMU exited during execution before a trustworthy terminal guest event: "
                    f"{type(error).__name__}: {error}",
                    context={
                        "vm_id": self.vm_id,
                        "language": self.spec.language,
                        "exit_code": exit_code,
                        "soft_timeout_seconds": soft_timeout_seconds,
                        "hard_timeout_seconds": hard_timeout_seconds,
                    },
                ) from error

            # The command result is known, but the VM is gone. Preserve the
            # terminal result and publish a non-reusable VM state; Session will
            # synchronously close/confirm cleanup before returning it.
            self.begin_destroy()
            return result
        finally:
            if not stream_task.done():
                stream_task.cancel()
            await asyncio.gather(stream_task, return_exceptions=True)

    def _get_process_exit_task(self) -> asyncio.Task[int]:
        """Return the single VM-lifetime QEMU death notification task."""
        if self._process_exit_task is None:

            async def _wait_and_retire() -> int:
                exit_code = await self.process.wait()
                # Process death is a VM-lifetime state transition, not only an
                # execution-race signal. This also closes the post-terminal
                # window in which a dead VM could otherwise remain READY.
                self.begin_destroy()
                return exit_code

            self._process_exit_task = asyncio.create_task(
                _wait_and_retire(),
                name=f"qemu-exit-{self.vm_id}",
            )
        return self._process_exit_task

    # -------------------------------------------------------------------------
    # File I/O
    # -------------------------------------------------------------------------

    def _check_path(self, operation: str, path: str, *, may_be_empty: bool) -> None:
        """Refuse a path the guest protocol cannot carry, before any request is made.

        Raises:
            InvalidInputError: PATH_INVALID: `path` is empty (unless `may_be_empty`), holds a
                surrogate (no UTF-8 form), or is longer than MAX_FILE_PATH_LENGTH UTF-8 bytes
        """
        if not path and not may_be_empty:
            raise InvalidInputError(
                f"{operation} path must not be empty",
                code=ErrorCode.PATH_INVALID,
                context={"vm_id": self.vm_id, "path": path},
                hint=None,
                instance_id=None,
            )
        path_size = utf8_size(path)
        if path_size is None:  # no path in the context: a strict UTF-8 log writer fails on it
            raise InvalidInputError(
                f"{operation} path {NO_UTF8_FORM}",
                code=ErrorCode.PATH_INVALID,
                context={"vm_id": self.vm_id},
                hint=None,
                instance_id=None,
            )
        if path_size > constants.MAX_FILE_PATH_LENGTH:
            raise InvalidInputError(
                f"{operation} path is {path_size} UTF-8 bytes, exceeds {constants.MAX_FILE_PATH_LENGTH}",
                code=ErrorCode.PATH_INVALID,
                context={"vm_id": self.vm_id, "path_length": path_size},
                hint=None,
                instance_id=None,
            )

    async def write_file(self, path: str, content: IO[bytes], *, make_executable: bool) -> None:
        """Write a file to the sandbox via streaming zstd-compressed chunks.

        Protocol:
        1. Send the WriteFileRequest header (op_id; size: the bytes left in a seekable source,
           None for another source or one with no end to seek to)
        2. Stream-compress content chunk by chunk as file_chunk frames
        3. Send a file_end frame to finalize
        4. Await FileWriteAckMessage from guest

        Before file_end the guest sends nothing for a write but a terminal error (a path, I/O,
        space or protocol refusal, or a stall). The call looks for a reply before each 128 KB
        read and before file_end; at a reply it queues no more frames and no file_end (the
        frames already queued still go out).

        From the header to the end of the call, the home disk has no bandwidth limit
        (constants.DISK_BPS_LIMIT; its IOPS limits stay), for every writer in the VM. Each change
        is one QMP block_set_io_throttle, which starts a new burst; a failed one is logged, never
        raised (a failed lift leaves the limit on, a failed restore leaves it off).

        Content is read from the stream in 128 KB chunks, compressed
        incrementally with a shared ZstdCompressor, and sent immediately.
        The content is never read whole. Up to HOST_WRITE_QUEUE_DEPTH +
        HOST_WRITE_BATCH_FRAMES + 1 encoded chunks (about 13.5 MiB) wait to be
        sent; a file below about 10 MiB can be in memory whole, in its encoded
        form.

        Args:
            path: Relative path in sandbox (PATH_MAX 4096, NAME_MAX 255 per component)
            content: Readable binary stream (BytesIO for bytes, open file for Path); when the
                call raises (a cancel too), a seekable one is back at the position where the
                call found it (unless the seek back itself fails)
            make_executable: Set executable permission (0o755 vs 0o644)

        Raises:
            InvalidInputError: PATH_INVALID or GUEST_IO on validation or write failure
                (GUEST_IO also when the content does not fit in the free space of the home
                disk); ARGUMENT_INVALID when a seekable source has more than MAX_FILE_SIZE_BYTES
                after its position, or the source cannot be measured or read for a reason the
                caller can fix (local_path_error: a folder, no access), as for LOCAL_DISK below
            InternalError: GUEST_PROTOCOL on a protocol error or a wrong answer (also a reply
                other than an error before file_end)
            TransientError: GUEST_UNAVAILABLE on pre-dispatch timeout or communication failure;
                LOCAL_DISK when the source cannot be measured (its seek back fails: nothing is
                sent), or cannot be read after the header was sent (the channel closes, so the
                guest drops the write: it commits only on file_end): nothing was written;
                LOCAL_DISK when QEMU stopped the VM because the host disk is full (the VM is
                then non-reusable; a call in flight then raised OutcomeUnknownError)
            OutcomeUnknownError: GUEST_OUTCOME_UNKNOWN when the transport is lost
                after the header was dispatched, or the guest's acknowledgement names
                another path or byte count — the write may have landed
        """
        self._check_path("write_file", path, may_be_empty=False)
        self._check_host_disk()
        start, size = await _local_file_job(
            partial(_source_extent, content), failure=_SOURCE_FAILURE, vm_id=self.vm_id, path=path
        )
        # The host's only size check of a caller's stream; a Path gets here only when it grew
        # after Session's fstat check
        # TODO: One size rule, three codes: the host refuses a file above MAX_FILE_SIZE_BYTES with
        # ARGUMENT_INVALID (here and in Session for bytes and a Path), the guest with GUEST_IO for a
        # write and PATH_INVALID for a read.
        if size is not None and size > constants.MAX_FILE_SIZE_BYTES:
            raise InvalidInputError(
                f"Stream content is {size} bytes, exceeds {constants.MAX_FILE_SIZE_BYTES}",
                code=ErrorCode.ARGUMENT_INVALID,
                context={"vm_id": self.vm_id, "path": path},
                hint=None,
                instance_id=None,
            )
        try:
            await self._send_file(path, content, make_executable=make_executable, size=size)
        except BaseException:
            # Every failure, a cancel too: the same call can run again. A seek error never
            # replaces the call's error. A worker job: a backward seek of a compressed
            # stream reads it again; run_to_end ends the job also under a cancel.
            if start is not None:
                with contextlib.suppress(Exception):
                    await run_to_end(partial(content.seek, start))
            raise

    async def _send_file(self, path: str, content: IO[bytes], *, make_executable: bool, size: int | None) -> None:
        """The protocol of write_file (its docstring), with `size` in the header. It lifts the
        home disk's bandwidth limit after the header and sets it back at its end."""
        op_id = uuid4().hex
        op_queue: OperationInbox | None = None
        lifted = False  # set before the lift: a lift whose answer is lost may have taken effect
        try:
            await self.channel.connect(constants.GUEST_CONNECT_TIMEOUT_SECONDS)
            op_queue = self.channel.register_op(op_id, changes_state=True)  # write_file
            header = WriteFileRequest(op_id=op_id, path=path, make_executable=make_executable, size=size)
            await self.channel.enqueue_registered(op_queue, request_line(header))
            # The guest reads the header meanwhile: its refusal is often in the inbox before the
            # first chunk (the loop looks before each one). A failed lift does not fail the write:
            # it goes on at DISK_BPS_LIMIT.
            lifted = True
            if (failure := await self._set_home_disk_limits(_HOME_DISK_UPLOAD_LIMITS)) is not None:
                logger.warning("Home disk bandwidth limit not lifted", extra={"vm_id": self.vm_id, "error": failure})

            source_size = await self._send_content(op_queue, op_id=op_id, content=content, path=path)

            # This is the only guest-side commit signal.  Never place it in a
            # failure/cancellation cleanup path: disconnect makes the guest
            # discard its temporary prefix.
            end_frame = json.dumps({"action": "file_end", "op_id": op_id}).encode() + b"\n"
            await self.channel.enqueue_raw(end_frame)

            response = await asyncio.wait_for(op_queue.get(), timeout=constants.FILE_IO_TIMEOUT_SECONDS)
            if not isinstance(response, FileWriteAckMessage):
                raise self._write_reply_error(response, path=path)

            if response.path != path or response.bytes_written != source_size:
                raise _outcome_unknown(
                    f"VM {self.vm_id} write_file acknowledgement did not bind the requested content for '{path}'",
                    context={
                        "vm_id": self.vm_id,
                        "path": path,
                        "ack_path": response.path,
                        "source_bytes": source_size,
                        "ack_bytes_written": response.bytes_written,
                    },
                )

        except SandboxError:
            # Parsed terminal guest responses (their operation outcome is known
            # even though the response is an error) and unknown outcomes after
            # dispatch. CommunicationError is not a SandboxError: a transport
            # failure reaches the dispatch check below.
            raise
        except Exception as error:
            dispatched = op_queue is not None and op_queue.command_sent_at is not None
            deadline = (
                await self.deadline_diagnostics(operation="write_file") if isinstance(error, TimeoutError) else {}
            )
            if dispatched:
                raise _outcome_unknown(
                    f"VM {self.vm_id} write_file failed after dispatch for '{path}': {type(error).__name__}: {error}",
                    context={
                        "vm_id": self.vm_id,
                        "path": path,
                        "error_type": type(error).__name__,
                        **deadline,
                    },
                ) from error
            if isinstance(error, TimeoutError):
                raise self._guest_unavailable(
                    f"VM {self.vm_id} write_file timed out before dispatch for '{path}'",
                    context={"vm_id": self.vm_id, "path": path, **deadline},
                ) from error
            if isinstance(error, (OSError, CommunicationError)):
                raise self._guest_unavailable(
                    f"VM {self.vm_id} write_file communication failed before dispatch: {error}",
                    context={"vm_id": self.vm_id, "path": path},
                ) from error
            raise
        finally:
            self.channel.unregister_op(op_id)
            # On every path while the VM runs, a cancel and an unknown outcome too (their
            # session closes after this call returns); not on a VM whose end is known (a destroy
            # started, QEMU sent SHUTDOWN or exited)
            if (
                lifted
                and self.process.returncode is None
                and not self._ending()
                and (failure := await self._set_home_disk_limits(_HOME_DISK_LIMITS)) is not None
            ):
                logger.error("Home disk I/O limits not set back", extra={"vm_id": self.vm_id, "error": failure})

    async def _send_content(self, op_queue: OperationInbox, *, op_id: str, content: IO[bytes], path: str) -> int:
        """Stream `content` as the file_chunk frames of write_file `op_id`; returns the bytes read.

        Each 128 KB slice is read from the stream, compressed, and queued at once. Before each
        slice and before it returns, it takes a guest reply that is already routed (before
        file_end only an error comes) and raises its error (_write_reply_error), or raises the
        transport failure; it then reads and queues nothing more.
        """
        chunk_size = constants.FILE_TRANSFER_CHUNK_SIZE
        compressor = zstd.ZstdCompressor(level=constants.FILE_TRANSFER_ZSTD_LEVEL)
        source_size = 0

        # base64 and a hex op_id need no JSON escape: the frame is built as bytes, with no
        # json.dumps scan of the 175 KB text (342 -> 105 us per 128 KB chunk)
        frame_head = f'{{"action": "file_chunk", "op_id": "{op_id}", "data": "'.encode()

        # Keep each caller-owned read joined to this coroutine. A failed
        # enqueue or cancellation must not return while a thread still
        # touches the caller's stream.
        def _read_and_compress() -> tuple[bytes, int]:
            raw = content.read(chunk_size) or b""
            # At the proven source EOF (an empty read), the compressor's flush: its last data
            compressed = compressor.compress(raw) if raw else compressor.flush()
            if not compressed:
                return b"", len(raw)  # compressor buffered, no output yet
            # TODO: Binary framing would eliminate this base64 encode overhead (~33% wire bloat)
            return frame_head + binascii.b2a_base64(compressed, newline=False) + b'"}\n', len(raw)

        while True:
            # Before the read: a refusal the guest already sent wins over a later source error
            if (reply := op_queue.take_nowait()) is not None:
                raise self._write_reply_error(reply, path=path)
            try:
                frame, raw_size = await run_to_end(_read_and_compress)
            except OSError as e:
                # The local source failed after the header, before file_end. The guest
                # commits a write only on the file_end of its op_id, which this one never
                # gets, and drops the partial file when the channel closes: nothing was
                # written (RETRY), not an unknown outcome.
                with contextlib.suppress(OSError, RuntimeError):
                    await self.channel.close()
                raise _local_file_error(e, failure=_SOURCE_FAILURE, vm_id=self.vm_id, path=path) from e
            if frame:
                await self.channel.enqueue_raw(frame)
            if not raw_size:
                break  # the flush frame is queued
            source_size += raw_size
        if (reply := op_queue.take_nowait()) is not None:
            raise self._write_reply_error(reply, path=path)
        return source_size

    def _write_reply_error(self, reply: StreamingMessage, *, path: str) -> SandboxError:
        """The error of a write_file reply other than the FileWriteAck after file_end: the
        guest's error, else GUEST_PROTOCOL (an ack or any other reply before file_end too)."""
        if isinstance(reply, StreamingErrorMessage):
            return guest_error_to_exception(reply, self.vm_id, operation=f"write_file '{path}'")
        return InternalError(
            f"write_file unexpected response type: {type(reply).__name__}",
            code=ErrorCode.GUEST_PROTOCOL,
            context={"vm_id": self.vm_id, "path": path},
            hint=None,
            instance_id=None,
        )

    async def read_file(self, path: str, *, destination: Path | IO[bytes]) -> None:
        """Read a file from the sandbox via streaming zstd-compressed chunks.

        Protocol:
        1. Send ReadFileRequest (with op_id)
        2. Receive FileChunkResponseMessage messages (zstd-compressed)
        3. Receive FileReadCompleteMessage (end of stream)

        When *destination* is a ``Path``, chunks are written to a temp sibling
        (``<dest>.<op_id>.tmp``) and atomically renamed on success.
        When *destination* is an ``IO[bytes]``, chunks are written directly
        to the buffer at its current position; the caller retains ownership.

        Peak memory is bounded by the queue depth (OP_QUEUE_DEPTH messages, each from one
        line of at most STREAM_BUFFER_LIMIT; ~175 KB from this guest) and by one decompress
        step (FILE_TRANSFER_CHUNK_SIZE), not by the file size.

        Args:
            path: Relative path in sandbox (PATH_MAX 4096, NAME_MAX 255 per component)
            destination: Local file path or IO[bytes] buffer to stream into

        Raises:
            InvalidInputError: PATH_INVALID or GUEST_IO on validation failure or
                a file that is not found; ARGUMENT_INVALID when the caller can fix
                the local destination (local_path_error: no access, a read-only
                disk, a file in its path, a folder at it, a NUL byte, no file name)
            InternalError: GUEST_PROTOCOL on a protocol error or a wrong answer
            TransientError: GUEST_UNAVAILABLE on timeout or communication
                failure (reads are idempotent, so post-dispatch timeouts stay
                retryable); LOCAL_DISK when this host could not write the local
                destination (disk full, quota, I/O error, out of file handles);
                LOCAL_DISK when QEMU stopped the VM because the host disk is full (the VM
                is then non-reusable; a call in flight then raised OutcomeUnknownError)
            OutcomeUnknownError: GUEST_OUTCOME_UNKNOWN when the event transport
                is lost after dispatch (propagated from the inbox)
        """
        self._check_path("read_file", path, may_be_empty=False)
        self._check_host_disk()
        op_id = uuid4().hex
        try:
            if isinstance(destination, Path):
                await self._read_file_to_path(path, destination, op_id)
            else:
                await self._recv_file_chunks(path, op_id, destination)
        except TimeoutError as e:
            raise self._guest_unavailable(
                f"VM {self.vm_id} read_file timed out for '{path}'",
                context={"vm_id": self.vm_id, "path": path, **await self.deadline_diagnostics(operation="read_file")},
            ) from e
        except (OSError, CommunicationError) as e:
            raise self._guest_unavailable(
                f"VM {self.vm_id} read_file communication failed: {e}", context={"vm_id": self.vm_id, "path": path}
            ) from e
        finally:
            self.channel.unregister_op(op_id)

    async def _recv_file_chunks(self, path: str, op_id: str, sink: IO[bytes]) -> None:
        """Connect, send ReadFileRequest, and stream decompressed chunks into *sink*.

        Shared protocol implementation for both Path and IO[bytes] destinations.
        The caller is responsible for op unregistration and sink lifecycle.
        """
        await self.channel.connect(constants.GUEST_CONNECT_TIMEOUT_SECONDS)
        op_queue = self.channel.register_op(op_id, changes_state=False)  # read_file

        request = ReadFileRequest(op_id=op_id, path=path)
        await self.channel.enqueue_registered(op_queue, request_line(request))

        decompressor = zstd.ZstdDecompressor()
        received_size = 0
        while True:
            msg = await asyncio.wait_for(op_queue.get(), timeout=constants.FILE_IO_TIMEOUT_SECONDS)

            if isinstance(msg, FileChunkResponseMessage):
                # TODO: Binary framing would eliminate the base64 overhead (~33% wire bloat)
                data = msg.data  # decoded from base64 by the parse
                # Steps of at most one chunk: a message of a hostile guest can hold the blocks of
                # far more data than its own size (in a stream, a block of 128 KiB of zeros takes
                # 4 B: one line can decode to ~12 GiB)
                while True:
                    try:
                        decompressed = decompressor.decompress(data, max_length=constants.FILE_TRANSFER_CHUNK_SIZE)
                    except (zstd.ZstdError, EOFError) as e:  # a chunk dropped or repeated on the way: the stream breaks
                        raise CommunicationError(
                            f"read_file '{path}': the compressed stream broke: {e}", context=None
                        ) from e
                    if decompressor.eof and decompressor.unused_data:  # the guest sends one frame
                        raise CommunicationError(
                            f"read_file '{path}': the compressed stream broke: data after its frame end",
                            context=None,
                        )
                    received_size += len(decompressed)
                    # The guest checks the size at open only: a file that grows during the read passes it
                    if received_size > constants.MAX_FILE_SIZE_BYTES:
                        raise CommunicationError(
                            f"read_file '{path}': the guest sent more than {constants.MAX_FILE_SIZE_BYTES} bytes",
                            context=None,
                        )
                    await _local_file_job(
                        partial(_write_all_bytes, sink, decompressed),
                        failure=_DESTINATION_FAILURE,
                        vm_id=self.vm_id,
                        path=path,
                    )
                    if decompressor.eof or decompressor.needs_input:
                        break
                    data = b""
            elif isinstance(msg, FileReadCompleteMessage):
                if msg.path != path or msg.size != received_size:
                    raise CommunicationError(
                        f"read_file terminal metadata mismatch for '{path}': "
                        f"path={msg.path!r}, declared_size={msg.size}, received_size={received_size}",
                        context=None,
                    )
                if not decompressor.eof:  # the frame's last block lost on the way: the size can still match
                    raise CommunicationError(
                        f"read_file '{path}': the compressed stream broke: its frame did not end", context=None
                    )
                break
            elif isinstance(msg, StreamingErrorMessage):
                raise guest_error_to_exception(msg, self.vm_id, operation=f"read_file '{path}'")
            else:
                raise InternalError(
                    f"read_file unexpected message type: {type(msg).__name__}",
                    code=ErrorCode.GUEST_PROTOCOL,
                    context={"vm_id": self.vm_id, "path": path},
                    hint=None,
                    instance_id=None,
                )

    async def _read_file_to_path(self, path: str, destination: Path, op_id: str) -> None:
        """Stream into a temp sibling, then rename it over *destination*: readers never see a
        partial file. Temp path scoped by op_id (foo.bin -> foo.bin.<op_id>.tmp): concurrent
        reads of the same destination do not collide."""
        try:
            tmp_dest = destination.with_suffix(f"{destination.suffix}.{op_id}.tmp")
        except ValueError as e:  # no file name: "", ".", "/"
            raise _local_file_error(e, failure=_DESTINATION_FAILURE, vm_id=self.vm_id, path=path) from e
        opened: list[IO[bytes]] = []  # the worker job publishes the file: a cancel still closes it

        def open_tmp() -> None:
            destination.parent.mkdir(parents=True, exist_ok=True)
            opened.append(tmp_dest.open("wb"))

        def close_and_rename() -> None:
            opened[0].close()
            tmp_dest.rename(destination)

        def discard() -> None:  # its own error must not hide the failure it cleans up after
            with contextlib.suppress(OSError):
                for sink in opened:
                    sink.close()
            with contextlib.suppress(OSError, ValueError):  # ValueError: a NUL byte in the path
                tmp_dest.unlink(missing_ok=True)

        try:
            await _local_file_job(open_tmp, failure=_DESTINATION_FAILURE, vm_id=self.vm_id, path=path)
            await self._recv_file_chunks(path, op_id, opened[0])
            await _local_file_job(close_and_rename, failure=_DESTINATION_FAILURE, vm_id=self.vm_id, path=path)
        except BaseException:
            await run_to_end(discard)
            raise

    async def list_files(self, path: str) -> list[FileInfo]:
        """List files in a sandbox directory via guest agent.

        Args:
            path: Relative path (empty for sandbox root)

        Returns:
            List of FileInfo entries

        Raises:
            InvalidInputError: PATH_INVALID or GUEST_IO on validation failure
            InternalError: GUEST_PROTOCOL on a protocol error or a wrong answer
            TransientError: GUEST_UNAVAILABLE on timeout or communication failure;
                LOCAL_DISK when QEMU stopped the VM because the host disk is full (the VM
                is then non-reusable; a call in flight then raised OutcomeUnknownError)
            OutcomeUnknownError: GUEST_OUTCOME_UNKNOWN when the transport is lost after dispatch
        """
        self._check_path("list_files", path, may_be_empty=True)  # empty: the sandbox root
        self._check_host_disk()
        request = ListFilesRequest(path=path)

        try:
            await self.channel.connect(constants.GUEST_CONNECT_TIMEOUT_SECONDS)
            response = await self.channel.send_request(request, timeout=constants.FILE_IO_TIMEOUT_SECONDS)
        except TimeoutError as e:
            raise self._guest_unavailable(
                f"VM {self.vm_id} list_files timed out for '{path}'",
                context={"vm_id": self.vm_id, "path": path, **await self.deadline_diagnostics(operation="list_files")},
            ) from e
        except (OSError, CommunicationError) as e:
            # OutcomeUnknownError is a SandboxError, not a CommunicationError,
            # so post-dispatch unknown outcomes still propagate as themselves.
            raise self._guest_unavailable(
                f"VM {self.vm_id} list_files communication failed: {e}", context={"vm_id": self.vm_id, "path": path}
            ) from e

        if isinstance(response, StreamingErrorMessage):
            raise guest_error_to_exception(response, self.vm_id, operation=f"list_files '{path}'")

        if not isinstance(response, FileListMessage):
            raise InternalError(
                f"list_files unexpected response type: {type(response).__name__}",
                code=ErrorCode.GUEST_PROTOCOL,
                context={"vm_id": self.vm_id, "path": path},
                hint=None,
                instance_id=None,
            )

        return [FileInfo(name=e.name, is_dir=e.is_dir, size=e.size) for e in response.entries]

    def _ending(self) -> bool:
        """The VM ends: a destroy started, or QEMU sent SHUTDOWN."""
        return self._qemu_shut_down or self._state in (VmState.DESTROYING, VmState.DESTROYED)

    def begin_destroy(self) -> None:
        """Make the VM non-reusable while allowing cleanup retries (every state before
        DESTROYING may go to it: VALID_STATE_TRANSITIONS)."""
        if self._state not in (VmState.DESTROYING, VmState.DESTROYED):
            self._state = VmState.DESTROYING

    def release_cache_leases(self) -> None:
        """Release this VM's cache leases: call it only once QEMU's death is confirmed."""
        leases, self.cache_leases = self.cache_leases, ()
        for lease in leases:
            lease.release()

    async def confirm_destroyed(self) -> None:
        """Publish the terminal state only after process death is confirmed (and release
        the cache leases: QEMU no longer reads the entries)."""
        self.release_cache_leases()
        # Shield the VM-lifetime exit task from caller cancellation (a plain
        # await would cancel it), but absorb-then-re-raise the caller's own
        # cancellation instead of swallowing it: still publish DESTROYED, then
        # propagate the cancellation so structured cancellation observes it.
        cancellation: asyncio.CancelledError | None = None
        if self._process_exit_task is not None:
            cancellation = await await_settled(self._process_exit_task)
        # QEMU is gone: its event socket is closed or soon
        cancellation = await self._event_watch.stop() or cancellation
        self._state = VmState.DESTROYED
        if cancellation is not None:
            raise cancellation

    # -------------------------------------------------------------------------
    # QEMU events
    # -------------------------------------------------------------------------

    def start_event_watch(self) -> None:
        """Start reading the events of this VM's QEMU, once (QmpEventWatch). Call it right after
        the spawn.

        QEMU sends them on its event-only QMP monitor (workdir.qmp_events_socket; the
        command monitor serves one client at a time: a save holds one connection for its
        length, the diagnostics and write_file's home disk limits one short connection each). The
        watch ends when QEMU exits (socket EOF) or at confirm_destroyed. Only the home drive
        stops the VM on ENOSPC (werror=enospc); QEMU sends `nospace` only for such a drive,
        so an event with nospace true is the home disk.
        https://www.qemu.org/docs/master/interop/qemu-qmp-ref.html (BLOCK_IO_ERROR)
        """
        self._event_watch.start()

    async def _check_block_io_status(self, watch: QmpEventWatch) -> None:
        """At each event connection: stop the VM's operations when a drive already stopped on a
        full host disk (query-block io-status nospace): its BLOCK_IO_ERROR came before it."""
        response = await watch.query("query-block")
        drives = response.get("return")
        for drive in cast("list[Any]", drives) if isinstance(drives, list) else []:
            info = cast("dict[str, Any]", drive) if isinstance(drive, dict) else {}
            if info.get("io-status") == "nospace":
                self._stop_for_full_host_disk({"device": info.get("device") or info.get("qdev"), "operation": "write"})
                return

    async def _on_qmp_event(self, event: QmpEvent) -> None:
        """One event of the monitor: a BLOCK_IO_ERROR with nospace stops the VM's operations;
        a VSERPORT_CHANGE of a guest agent port can fail the operations in flight; SHUTDOWN
        marks the end of QEMU."""
        data = event.data
        port_id, is_open = data.get("id"), data.get("open")
        match event.name:
            case "BLOCK_IO_ERROR" if data.get("nospace") is True:
                self._stop_for_full_host_disk(data)
            case "VSERPORT_CHANGE" if port_id in constants.GUEST_PORT_IDS and isinstance(is_open, bool):
                self._on_guest_port_change(port_id=str(port_id), is_open=is_open, at=event.at)
            case "SHUTDOWN":
                self._qemu_shut_down = True
            case _:
                pass

    def _on_guest_port_change(self, *, port_id: str, is_open: bool, at: float) -> None:
        """A guest agent port changed at `at` (time.monotonic()). The agent opens its ports once
        and closes them only on a port error (then opens them again): the operations in
        flight then may get no answer, or run after the reopen if their bytes still waited
        on the host side. Fail each one that was sent before `at` now (OutcomeUnknownError:
        its outcome is unknown), not at its deadline. Bytes sent later wait in QEMU for
        the open port: those operations are not failed. A close that cannot be placed in
        time (a clock step, a stamp older than the watch's samples) has `at` = its read: the
        operations sent between the close and its read fail too, as their outcome is not
        known.

        QEMU sends at most one VSERPORT_CHANGE per port each second, the last state of
        that second, with the time of that change: a close and the open after it in the
        same second come as an open of a port that is open already. The first open of a
        port (boot, an L1 restore) fails nothing. Repeated changes in one second that end
        closed, then open, look like one close and one open: the calls sent between the
        hidden open and close end at their deadline.
        https://www.qemu.org/docs/master/interop/qemu-qmp-ref.html (VSERPORT_CHANGE)

        A close while the VM ends (a destroy started, QEMU sent SHUTDOWN) is expected: it
        fails nothing and logs at DEBUG. That end fails what it stops: a destroy closes
        the channel first, and the exit of QEMU fails the calls in flight. A guest
        poweroff that resets its devices can send its closes before SHUTDOWN: they log
        at ERROR.
        """
        was_open = self._guest_port_open.get(port_id, False)
        self._guest_port_open[port_id] = is_open
        if is_open and not was_open:
            return
        reason = f"VM {self.vm_id} guest agent closed its port {port_id}" + (" and opened it again" if is_open else "")
        if self._ending():
            logger.debug(
                f"{reason} while the VM ends",
                extra={"vm_id": self.vm_id, "port_id": port_id, "state": self._state.value},
            )
            return
        logger.error(reason, extra={"vm_id": self.vm_id, "port_id": port_id})
        self.channel.fail_operations_sent_before(reason, sent_before=at)

    def _stop_for_full_host_disk(self, event: dict[str, Any]) -> None:
        """QEMU paused the VM at a home disk write that found no space on the host disk.
        The guest never sees the error, but it can never run again: every operation in
        flight fails now (OutcomeUnknownError when it was sent), not at its deadline, and
        every later one raises at its start (_check_host_disk)."""
        if self._host_disk_full is not None:  # each failed request of the stop sends one event
            return
        self._host_disk_full = {
            "vm_id": self.vm_id,
            "home_disk": str(self.workdir.home_disk),
            "device": event.get("device"),
            "operation": event.get("operation"),
        }
        logger.error("Host disk full: QEMU paused the VM at a write to its home disk", extra=self._host_disk_full)
        self.channel.abort_operations(f"VM {self.vm_id} {_HOST_DISK_FULL}")

    @property
    def host_disk_full(self) -> bool:
        """QEMU paused this VM at a home disk write that found no space on the host disk:
        it can never run again (a warm pool never hands it out)."""
        return self._host_disk_full is not None

    def _check_host_disk(self) -> None:
        """Raise TransientError (LOCAL_DISK) when QEMU paused the VM because the host disk
        of its home disk is full; the VM is then non-reusable (a session closes)."""
        if self._host_disk_full is None:
            return
        self.begin_destroy()
        raise self._host_disk_full_error(self._host_disk_full)

    def _host_disk_full_error(self, context: dict[str, Any]) -> TransientError:
        return TransientError(
            f"VM {self.vm_id} {_HOST_DISK_FULL}",
            code=ErrorCode.LOCAL_DISK,
            context=dict(context),
            hint="Free space on the filesystem of home_disk_dir, then open a new session.",
            instance_id=None,
        )

    async def raise_if_host_disk_full(self) -> None:
        """For a guest that did not answer, or closed its port: raise TransientError
        (LOCAL_DISK) when QEMU paused the VM on a full host disk, also when the event
        has not reached the watch yet (QMP run state io-error: only the home drive
        stops on a write error, werror=enospc). Returns otherwise. One short QMP
        connection when no event came (DEADLINE_DIAGNOSTICS_TIMEOUT_SECONDS)."""
        if self._host_disk_full is None and await self._qmp_run_status() == "io-error":
            self._stop_for_full_host_disk({"device": None, "operation": "write"})
        self._check_host_disk()

    def _guest_unavailable(self, message: str, *, context: dict[str, Any]) -> TransientError:
        """The error of a call that failed before dispatch: TransientError LOCAL_DISK when
        QEMU paused the VM on a full host disk meanwhile (the stop failed the call before
        it was sent; the VM is non-reusable and a session closes), else GUEST_UNAVAILABLE."""
        if self._host_disk_full is not None:
            self.begin_destroy()
            return self._host_disk_full_error(self._host_disk_full)
        return TransientError(message, code=ErrorCode.GUEST_UNAVAILABLE, context=context, hint=None, instance_id=None)

    # -------------------------------------------------------------------------
    # Diagnostics
    # -------------------------------------------------------------------------

    def collect_diagnostics(self) -> QemuDiagnostics:
        """Collect crash diagnostics from this VM: console ring buffer, signal info, and host
        environment. Safe whether the process is alive or dead. Never reads the QEMU pipes:
        the drain task is their only reader (its lines are in the console ring buffer)."""
        console_log = "\n".join(self.console_lines) if self.console_lines else "(empty)"

        signal_name = ""
        rc = self.process.returncode
        if rc is not None and rc < 0:
            try:
                signal_name = signal.Signals(-rc).name
            except ValueError:
                signal_name = f"signal {-rc}"

        host_os = detect_host_os()

        return QemuDiagnostics(
            vm_id=self.vm_id,
            exit_code=rc,
            signal_name=signal_name,
            console_log=console_log,
            accel_type=self.accel_type.value,
            host_os=host_os.name.lower(),
        )

    async def deadline_diagnostics(self, *, operation: str) -> dict[str, Any]:
        """State of the guest and of QEMU when a host deadline expires, for the error context.

        A host deadline means that the guest sent no answer in time. These values tell a
        stalled guest from a slow one in one log: the console ring buffer (kernel and agent
        warnings, such as `[repl-timeout]`), the QEMU run state from QMP query-status, and
        the CPU time and threads of the QEMU processes (a halted guest uses no CPU). Also
        logged, with the end of the console. Bounded; never raises.
        """
        diag = self.collect_diagnostics()
        qemu_status = await self._qmp_run_status()
        cpu_seconds, threads = await asyncio.to_thread(self._qemu_cpu_usage)
        logger.error(
            "Host deadline expired\n  vm_id=%s operation=%s qemu_status=%s qemu_cpu_seconds=%s"
            " qemu_threads=%s accel=%s\n  console (end):\n%s",
            self.vm_id,
            operation,
            qemu_status,
            cpu_seconds,
            threads,
            diag.accel_type,
            diag.console_log[-constants.DEADLINE_LOG_CONSOLE_CHARS :],
        )
        return {
            **asdict(diag),
            "qemu_status": qemu_status,
            "qemu_cpu_seconds": cpu_seconds,
            "qemu_threads": threads,
        }

    async def _qmp_command(self, command: str, *, arguments: dict[str, Any] | None, timeout: float) -> dict[str, Any]:
        """QMP response to `command`, on one short connection (the command monitor serves one
        client at a time: none is kept open), bounded by `timeout`.

        Raises:
            OSError (TimeoutError too), ValueError, CommunicationError: no response
        """
        async with (
            asyncio.timeout(timeout),
            QmpClient.connect(
                self.qmp_socket,
                expected_uid=get_expected_socket_uid(self.use_qemu_vm_user),
                timeout=timeout,
                error_factory=OSError,
                id_prefix=command,
            ) as qmp,
        ):
            return await qmp.execute(command, arguments=arguments, timeout=timeout, on_event=None)

    async def _set_home_disk_limits(self, limits: dict[str, str | int]) -> str | None:
        """Set the home disk's I/O limits (block_set_io_throttle); returns why they were not
        set, or None. QEMU empties the limits' buckets at each call: a new burst starts."""
        try:
            response = await self._qmp_command(
                "block_set_io_throttle",
                arguments=limits,
                timeout=constants.DISK_LIMITS_QMP_TIMEOUT_SECONDS,
            )
        except (OSError, ValueError, CommunicationError) as error:  # TimeoutError too
            return f"{type(error).__name__}: {error}"
        return None if "error" not in response else str(response["error"])

    async def _qmp_run_status(self) -> str:
        """QEMU run state from QMP query-status ("running", "paused", "internal-error",
        "guest-panicked", ...), or "unavailable (<reason>)". One short QMP connection,
        bounded by DEADLINE_DIAGNOSTICS_TIMEOUT_SECONDS."""
        try:
            response = await self._qmp_command(
                "query-status",
                arguments=None,
                timeout=constants.DEADLINE_DIAGNOSTICS_TIMEOUT_SECONDS,
            )
        except (OSError, ValueError, CommunicationError) as error:  # TimeoutError too
            return f"unavailable ({type(error).__name__}: {error})"
        result = response.get("return")
        if not isinstance(result, dict):
            return f"unavailable (QMP error: {response.get('error')})"
        return str(cast("dict[str, Any]", result).get("status"))

    def _qemu_cpu_usage(self) -> tuple[float | None, int | None]:
        """CPU seconds (user + system) and threads of the QEMU process and its children
        (sudo wraps QEMU when it runs as qemu-vm), or (None, None). Blocking (psutil)."""
        root = self.process.psutil_proc
        if not isinstance(root, psutil.Process):  # None: psutil never saw the process
            return None, None
        cpu_seconds = 0.0
        threads = 0
        try:
            for proc in (root, *root.children(recursive=True)):
                with proc.oneshot():
                    times = proc.cpu_times()
                    cpu_seconds += times.user + times.system
                    threads += proc.num_threads()
        except psutil.Error:  # exited, or another user's process (no access)
            return None, None
        return round(cpu_seconds, 3), threads

    # -------------------------------------------------------------------------
    # Guest readiness
    # -------------------------------------------------------------------------

    async def wait_for_guest(self, timeout: float) -> None:  # noqa: PLR0915
        """Wait for guest agent using event-driven racing.

        Races QEMU process death monitor against guest readiness checks with retry logic.

        Args:
            timeout: Maximum wait time in seconds

        Raises:
            TransientError: QEMU_CRASHED when the QEMU process died during boot;
                LOCAL_DISK at once when QEMU paused the VM because the host disk is full
            ConfigError: HOST_DEPENDENCY at once when this process may not connect to
                the guest sockets (no retry: the socket mode or the groups must change)
            InternalError: GUEST_PROTOCOL at once when the guest answers a ping with a
                frame this release cannot read (or, after a reconnection, with another reply)
            TimeoutError: Guest not ready within timeout
        """

        async def monitor_process_death() -> NoReturn:
            """Monitor QEMU process death - kernel-notified, instant. Always raises."""
            await asyncio.shield(self._get_process_exit_task())
            diag = self.collect_diagnostics()

            # macOS HVF: exit code 0 during boot = error (retry)
            if diag.host_os == "macos" and diag.exit_code == 0:
                logger.warning(
                    "QEMU exited with code 0 during boot on macOS (will retry)\n  vm_id=%s",
                    diag.vm_id,
                )
                raise _crashed("QEMU process exited during boot (macOS clean exit)", context=asdict(diag))

            # TCG: exit code 0 during boot = guest reboot/panic
            if diag.accel_type == "tcg" and diag.exit_code == 0:
                logger.warning(
                    "QEMU TCG exited with code 0 during boot (will retry)\n  vm_id=%s host_os=%s\n  console:\n%s",
                    diag.vm_id,
                    diag.host_os,
                    diag.console_log[-2000:],
                )
                raise _crashed("QEMU TCG exited with code 0 during boot (guest reboot/panic)", context=asdict(diag))

            # General crash. The console (QEMU stderr, kernel, init) goes in the context,
            # never the message: str(error) is one line.
            logger.error(
                "QEMU process exited unexpectedly\n  vm_id=%s exit_code=%s signal=%s\n  console:\n%s",
                diag.vm_id,
                diag.exit_code,
                diag.signal_name,
                diag.console_log,
            )
            signal_part = f", {diag.signal_name}" if diag.signal_name else ""
            raise _crashed(
                f"QEMU process died during boot (exit code {diag.exit_code}{signal_part})", context=asdict(diag)
            )

        async def check_guest_ready() -> None:
            """Single guest readiness check attempt."""
            # A full host disk paused the VM (tiny-init formats the home disk): LOCAL_DISK at
            # once, not a retry until the boot deadline (TransientError is not retried here)
            self._check_host_disk()
            await self.channel.connect(timeout_seconds=1)
            response = await self.channel.send_request(
                PingRequest(host_entropy=None), timeout=constants.GUEST_REQUEST_TIMEOUT_SECONDS
            )
            if not isinstance(response, PongMessage):
                raise RuntimeError(f"Guest ping returned unexpected type: {type(response)}")

            logger.info("Guest agent ready", extra={"vm_id": self.vm_id, "version": response.version})

        # Race with retry logic (tenacity exponential backoff with full jitter)
        death_task: asyncio.Task[NoReturn] | None = None
        guest_task: asyncio.Task[None] | None = None
        # Store CM reference to check .expired() — CancelledError from child
        # tasks (guest_task) escapes asyncio.timeout() because the conversion
        # to TimeoutError only applies to the current task's cancellation.
        timeout_cm = asyncio.timeout(timeout)
        try:
            async with timeout_cm:
                death_task = asyncio.create_task(monitor_process_death())

                # Pre-connect to chardev sockets to trigger QEMU's poll registration.
                # Without this, QEMU may not add sockets to its poll set until after
                # guest opens virtio-serial ports, causing reads to return EOF.
                # See: https://bugs.launchpad.net/qemu/+bug/1224444 (virtio-mmio socket race)
                #
                # A 5 ms attempt. When QEMU makes the sockets (sudo path) they are rarely
                # ready this early; inherited listeners (no sudo) take the connect at once.
                # The retry loop below connects when this attempt failed (exponential
                # backoff), then pings.
                try:
                    await self.channel.connect(timeout_seconds=0.005)
                    logger.debug("Pre-connected to guest channel sockets", extra={"vm_id": self.vm_id})
                except (OSError, CommunicationError, OutcomeUnknownError) as e:  # TimeoutError too
                    # Expected - sockets may not be ready yet, retry loop will handle
                    logger.debug("Pre-connect to sockets deferred", extra={"vm_id": self.vm_id, "reason": str(e)})

                # Retry with exponential backoff + full jitter
                async for attempt in AsyncRetrying(
                    retry=retry_if_exception_type(
                        (
                            OSError,  # TimeoutError too
                            RuntimeError,
                            CommunicationError,
                            OutcomeUnknownError,
                        )
                    ),
                    # Waits of 5 to 50 ms between attempts (full jitter): a short cap,
                    # so the next attempt soon follows a guest that becomes ready
                    wait=wait_random_exponential(multiplier=0.02, min=0.005, max=0.05),
                ):
                    with attempt:
                        guest_task = asyncio.create_task(check_guest_ready())

                        # Race: first one wins
                        done, _pending = await asyncio.wait(
                            {death_task, guest_task},
                            return_when=asyncio.FIRST_COMPLETED,
                        )

                        # Check which completed
                        if death_task in done:
                            # QEMU died - cancel guest and retrieve exception
                            guest_task.cancel()
                            # Suppress ALL exceptions - we're about to re-raise QEMU_CRASHED from death_task.
                            with contextlib.suppress(BaseException):
                                await guest_task
                            await death_task  # Re-raise QEMU_CRASHED (monitor_process_death never returns)

                        # Guest task completed - check result (raises if failed, triggering retry)
                        # Wrap CancelledError from guest_task: the child task can be
                        # cancelled by gvproxy/socket failures or Python 3.14 asyncio
                        # internals. Convert to RuntimeError so tenacity retries it
                        # instead of letting it escape asyncio.timeout() uncaught
                        try:
                            await guest_task
                        except asyncio.CancelledError:
                            raise RuntimeError("Guest readiness check cancelled") from None

        except asyncio.CancelledError:
            # CancelledError from child tasks (guest_task) escapes asyncio.timeout()
            # because the CancelledError→TimeoutError conversion only applies to
            # the current task's cancellation, not child task cancellations.
            # Check if the timeout expired to distinguish from external cancellation.
            if timeout_cm.expired():
                raise TimeoutError(f"Guest agent not ready after {timeout}s") from None
            raise  # Genuine external cancellation — propagate as-is

        except TimeoutError:
            raise TimeoutError(f"Guest agent not ready after {timeout}s") from None

        finally:
            # Each task ends before this call (gather retrieves their errors); a cancel of the
            # caller while they end is raised once they ended, never lost
            tasks = [task for task in (death_task, guest_task) if task is not None]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
