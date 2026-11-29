"""Minimal 4+4 memory manager: pure data structures plus pure functions.

This module is the ND-050 implementation of the manager designed in
``reports/ND-049-minimal-manager-design.md`` (§1 data structures and invariants I1-I5,
§2 cold-start fill table, §3 three modes, §4 the ninth-write worked example, §5 layout
decision, §6 action space ``|A_t| = 1 + 4C``, §7 reader interface and the ``keep_mask``
contract).  Contract-level facts come from
``reports/ND-049-M1-integration-temporal-contract.md`` (C1-0 / C1 / C2).

Design constraints honoured here (do not "improve" them without a new design round):

* **Pure data structure, no parameters.**  No ``nn.Module``, no registered buffer, no
  predictor, no learned scorer, no rollout.  The manager never enters ``state_dict`` and
  never participates in backpropagation (design §0 conclusion 5 and §3, contrasted with
  the ``nn.Module`` blocks listed in ``source/eeg_fm/model.py:26-32``).
* **Never executed.**  ND-050 writes code and cases only; nothing in this file has been
  imported, run or profiled.  See ``reports/ND-050-implementation.md``.
* **No in-place writes into graph-carrying tensors.**  Every write path goes through
  ``torch.gather`` / ``torch.where`` / ``torch.cat`` and produces new tensors; ``roll_``,
  ``values[:, -1] = ...`` and friends are never used on ``values`` (contract C1-0 in
  ``reports/ND-049-M1-integration-temporal-contract.md`` §5.0, invariant I5 in design §1).
  ``torch.no_grad()`` is deliberately absent from this file: the manager must not mask a
  stray in-place write against an autograd-tracked tensor.
* **No imports from this repository.**  The test harness loads this file by path through
  ``importlib.util.spec_from_file_location`` because ``eeg_fm/__init__.py`` imports
  ``model`` -> ``fast_backbone`` -> ``mamba_ssm``, which is unavailable in a pure-CPU
  environment.  Only ``torch`` and the standard library are imported.

Layout (design §5): compact re-packing with tail alignment.  Each row (``eb = B * C``) is
a group of ``capacity`` slots; the valid entries are contiguous at the tail
(positions ``capacity - length .. capacity - 1``) in oldest -> newest order.  With that
layout ``source/eeg_fm/modules/memory_context.py:66`` (``values[:, -memory_bank.length :]``)
reads the reader set with zero changes, and when ``length == capacity`` the first
``old_capacity`` positions are always ``H`` while the last ``recent_capacity`` positions
are always ``R``.  ``R`` is always newer than ``H``, so the compact order is ``H ++ R``
and **not** ``R ++ H`` (design §7, last paragraph of that section).

The mapping from implementation points to design sections / source line numbers lives in
``reports/ND-050-implementation.md``.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import torch


SLOT_ID_STRIDE = 1_000_000
"""Stride of the composite slot identity: ``slot_id = channel_id * SLOT_ID_STRIDE + gen_write``.

Design §1 defines ``slot_id`` as the global permanent identity of one summary (int32 there;
int64 here for headroom) and ``gen_write`` as the 1-based write index of that summary, which
restarts at 1 for every channel.  The stride is far above any per-window write count
(300 writes per window, ``source/eeg_fm/model.py:105-109``), so the channel component and
the ``gen_write`` component never overlap and ``slot_id // SLOT_ID_STRIDE`` is exactly the
channel.  A ``slot_id`` of ``0`` means "empty slot" (``gen_write == 0``).
"""

DEFAULT_CAPACITY = 8
"""Total slots per row: ``source/eeg_fm/config.py:33`` (``memory_bank_size = 8``)."""

DEFAULT_RECENT_CAPACITY = 4
"""Size of ``R``, the protected recent window (design §1, invariant I1)."""

DEFAULT_OLD_CAPACITY = 4
"""Size of ``H``, the old window that absorbs evictions (design §1, §6)."""

DEFAULT_WRITE_EVERY_N_STEPS = 4
"""Write period in chunks: ``source/eeg_fm/config.py:34`` (``write_every_n_steps = 4``).

Consequently write ``k`` happens at chunk ``4 * k - 1`` (``source/eeg_fm/streaming.py:68``),
which is the ``gen_chunk`` rule of design §1.
"""

SNAPSHOT_VERSION = "nd050-minimal-manager-v1"
"""Tag stored inside :meth:`MemoryManager.snapshot` dictionaries."""

_DTYPE_BY_NAME = {
    "torch.float32": torch.float32,
    "float32": torch.float32,
    "torch.float64": torch.float64,
    "float64": torch.float64,
    "torch.float16": torch.float16,
    "float16": torch.float16,
    "torch.bfloat16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
}
"""Snapshot stores the dtype as ``str`` because ``torch.dtype`` objects are not accepted by
``torch.load(..., weights_only=True)``; this table maps the string back."""


class RunMode(str, enum.Enum):
    """The three run modes of design §3.

    ``FIFO_DEGENERATE``
        ``R4/H4`` structure with ``a0`` chosen for every row.  Delivered main path: it must
        degrade to the current ``FIFO8`` behaviour bit for bit (design §0 conclusion 2, §8 V4).
    ``FIFO_REFERENCE``
        Independent, deliberately naive diagnostic reference (python lists per row, ring
        push then drop the oldest member).  It does **not** reuse the eviction branch of
        :func:`apply_step`; agreement between the two is itself the cross-check.
    ``ORACLE_EVICT``
        Diagnostic mode: the caller passes the eviction position explicitly; ``action=None``
        is an error (design §3, "脚本化动作序列").
    """

    FIFO_DEGENERATE = "fifo_degenerate"
    FIFO_REFERENCE = "fifo_reference"
    ORACLE_EVICT = "oracle_evict"


# --------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------


def _coerce_mode(mode: Union[str, RunMode]) -> RunMode:
    """Normalise ``mode`` to :class:`RunMode`.

    Parameters
    ----------
    mode:
        A :class:`RunMode` member or its string value (``"fifo_degenerate"``,
        ``"fifo_reference"``, ``"oracle_evict"``).

    Returns
    -------
    RunMode

    Raises
    ------
    ValueError
        If ``mode`` is neither a member nor one of the three legal strings.
    """
    if isinstance(mode, RunMode):
        return mode
    if isinstance(mode, str):
        try:
            return RunMode(mode)
        except ValueError as exc:  # pragma: no cover - message only
            raise ValueError(
                f"未知模式 {mode!r}；合法取值 {[m.value for m in RunMode]}（设计 §3）"
            ) from exc
    raise ValueError(f"模式必须是 RunMode 或 str，收到 {type(mode).__name__}（设计 §3）")


def _as_index_tensor(
    value: Union[torch.Tensor, List[int], Tuple[int, ...]],
    shape: Tuple[int, ...],
    name: str,
    device: torch.device,
) -> torch.Tensor:
    """Convert ``value`` into an ``int64`` tensor of exactly ``shape``.

    Parameters
    ----------
    value:
        Tensor or nested integer sequence.
    shape:
        Required shape, e.g. ``(eb, capacity)``.
    name:
        Field name used in error messages.
    device:
        Target device; the result is guaranteed to live there.

    Returns
    -------
    torch.Tensor
        ``int64`` tensor with ``shape``, on ``device``.

    Raises
    ------
    ValueError
        If the value is floating point or the shape does not match.  Silent reshapes are
        forbidden because every index tensor in this module is row-aligned (``[eb, ...]``).
    """
    tensor = torch.as_tensor(value, device=device)
    if tensor.is_floating_point() or tensor.is_complex():
        raise ValueError(f"{name} 必须是整数张量，收到 dtype={tensor.dtype}")
    if tensor.dtype != torch.int64:
        tensor = tensor.to(torch.int64)
    if tuple(tensor.shape) != tuple(shape):
        raise ValueError(f"{name} 形状 {tuple(tensor.shape)} != 期望 {tuple(shape)}")
    return tensor


def _normalize_available(
    available: Optional[torch.Tensor],
    num_rows: int,
    device: torch.device,
    num_channels: Optional[int] = None,
) -> torch.Tensor:
    """Normalise an availability mask to ``bool [num_rows]`` (``True`` = row may write).

    ``available`` may be given per row (``[eb]``), per channel (``[C]``, expanded over the
    batch with the row order ``r = b * C + c`` used by
    ``source/eeg_fm/model.py:84-88``), or as a single bool broadcast to all rows.
    ``None`` means "all rows available".

    A ``False`` row is a missing / padding channel: it must not write, must not advance
    ``writes`` or ``H``, must not fabricate history, and its window must stay bitwise
    identical (design §2 closing table; ``source/eeg_fm/state.py:10-13``).

    Raises
    ------
    ValueError
        If the tensor length matches neither the row count nor the channel count.
    """
    if available is None:
        return torch.ones(num_rows, dtype=torch.bool, device=device)
    tensor = torch.as_tensor(available, device=device).to(torch.bool).reshape(-1)
    if tensor.numel() == num_rows:
        return tensor
    if tensor.numel() == 1:
        return tensor.expand(num_rows)
    if num_channels is not None and tensor.numel() == num_channels:
        reps = num_rows // num_channels
        return tensor.reshape(1, num_channels).expand(reps, num_channels).reshape(-1)
    raise ValueError(
        f"available 长度 {tensor.numel()} 既不等于行数 {num_rows}"
        f"{'' if num_channels is None else f' 也不等于通道数 {num_channels}'}"
    )


def _prepare_summary(
    new_summary: Union[torch.Tensor, List[float]],
    num_rows: int,
    slow_dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Normalise one step's new summaries to ``[eb, slow_dim]``.

    Accepts ``[slow_dim]`` (broadcast to every row), ``[1, slow_dim]`` (same), or
    ``[eb, slow_dim]``.  A float tensor must already have ``dtype`` and live on ``device``;
    silent dtype promotion inside ``torch.where`` would desynchronise ``values`` from the
    rest of the model, so mismatches are rejected here (design §1 ``value`` row).

    Raises
    ------
    ValueError
        On wrong rank, wrong trailing dimension, or mismatched dtype / device.
    """
    if not torch.is_tensor(new_summary):
        return torch.as_tensor(new_summary, device=device, dtype=dtype).reshape(num_rows, slow_dim)
    if new_summary.device != device:
        raise ValueError(f"new_summary 在 {new_summary.device}，槽在 {device}")
    if new_summary.dtype != dtype:
        raise ValueError(f"new_summary dtype {new_summary.dtype} != 槽 dtype {dtype}")
    if new_summary.dim() == 1:
        if new_summary.numel() != slow_dim:
            raise ValueError(f"new_summary 长度 {new_summary.numel()} != slow_dim {slow_dim}")
        return new_summary.reshape(1, slow_dim).expand(num_rows, slow_dim)
    if new_summary.dim() == 2:
        if new_summary.size(1) != slow_dim:
            raise ValueError(f"new_summary 第二维 {new_summary.size(1)} != slow_dim {slow_dim}")
        if new_summary.size(0) == num_rows:
            return new_summary
        if new_summary.size(0) == 1:
            return new_summary.expand(num_rows, slow_dim)
        raise ValueError(f"new_summary 行数 {new_summary.size(0)} != 行数 eb {num_rows}")
    raise ValueError(f"new_summary 必须 1 维或 2 维，收到 {new_summary.dim()} 维")


def _decision_source_table(
    capacity: int, old_capacity: int, device: torch.device
) -> torch.Tensor:
    """Source-position table for the "5 choose 4" decision, one row per eviction position.

    Row ``a`` describes the new window for ``action a``: the first ``old_capacity`` entries
    are the candidate positions ``0 .. old_capacity`` with position ``a`` removed (order
    preserved), then the surviving old tail ``old_capacity + 1 .. capacity - 1`` moves down
    by one position, and the last entry is a placeholder that the appended summary
    overwrites.  Candidate position ``a`` *is* ``candidates[a]`` because the candidate
    sequence is ``[H oldest, ..., H newest, c]`` laid out at positions
    ``0 .. old_capacity`` (design §4 / §7 pseudocode, contract §6).

    Returns
    -------
    torch.Tensor
        ``int64 [old_capacity + 1, capacity]`` on ``device``.
    """
    rows: List[List[int]] = []
    candidate_positions = list(range(old_capacity + 1))
    for evict_position in candidate_positions:
        kept = [pos for pos in candidate_positions if pos != evict_position]
        tail = list(range(old_capacity + 1, capacity))
        rows.append(kept + tail + [capacity - 1])
    return torch.tensor(rows, dtype=torch.int64, device=device)


def keep_mask_from_slot_index(
    slot_index: torch.Tensor,
    capacity: int = DEFAULT_CAPACITY,
    num_summaries: Optional[int] = None,
) -> torch.Tensor:
    """Degenerate (FIFO8) training-side reader mask derived from ``slot_index`` only.

    This is the closed-form comparison arm for V4-3 / V16: it reproduces
    ``source/eeg_fm/modules/memory_context.py:44-47``,

    ``valid = (arange(memory) <= slot) & (arange(memory) > slot - capacity)``,

    where ``slot`` is the Slow scan position of the current step.  It is **not** the mask
    used by the strategy: that one is :meth:`MemoryManager.build_keep_mask` and it can drop
    a middle summary.  ``slot_index`` stays channel-independent (contract §0 conclusion 6);
    do not feed strategy indices into it, or ``source/eeg_fm/model.py:169-171`` gathers the
    wrong Slow row.

    Parameters
    ----------
    slot_index:
        ``int64 [S]`` with ``(t + 1) // n - 1`` (``source/eeg_fm/model.py:72-75``); values
        ``-1`` for ``t < n - 1``.  Negative entries produce all-``False`` rows, matching
        ``has_memory = (slot_index >= 0)`` at ``memory_context.py:47``.
    capacity:
        Reader capacity, 8 by default (``source/eeg_fm/config.py:33``).
    num_summaries:
        Number of columns ``J``.  ``None`` means ``max(slot_index) + 1``.

    Returns
    -------
    torch.Tensor
        ``bool [S, J]`` constant tensor (no ``grad_fn``; both operands are integer or bool).
    """
    if capacity < 1:
        raise ValueError(f"capacity 必须 >= 1，收到 {capacity}")
    slots = slot_index.to(torch.int64).reshape(-1)
    steps = int(slots.numel())
    if num_summaries is None:
        num_summaries = int(slots.max().item()) + 1 if steps > 0 else 0
    total = int(num_summaries)
    if total < 0:
        raise ValueError(f"num_summaries 必须 >= 0，收到 {total}")
    column = torch.arange(total, dtype=torch.int64, device=slots.device).view(1, total)
    slot = slots.view(steps, 1)
    return (column <= slot) & (column > slot - capacity)


# --------------------------------------------------------------------------------------
# slot container
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class MemorySlots:
    """Immutable snapshot of every channel's slot arena (design §1 tensor layout).

    One row per ``(batch item, channel)`` with ``eb = batch_size * num_channels`` and row
    order ``r = b * C + c`` (the order produced by
    ``source/eeg_fm/model.py:84-88``; see §"风险" item 3 of
    ``reports/ND-050-implementation.md`` for the unverified assumption behind it).

    Fields (all freshly allocated, never mutated in place after construction):

    ``values`` : ``float [eb, capacity, slow_dim]``
        Summary vectors, tail-aligned compact layout: valid entries occupy positions
        ``capacity - length .. capacity - 1``, oldest -> newest.  Unused leading positions
        are exact zeros.  This is the tensor ``memory_context.py:66`` slices.
    ``gen_write`` : ``int64 [eb, capacity]``
        1-based write index of each slot, ``0`` = empty.  Per channel it starts at 1 and is
        strictly increasing along the positions (invariant I4 in design §1).
    ``slot_id`` : ``int64 [eb, capacity]``
        ``channel * SLOT_ID_STRIDE + gen_write`` (``0`` for empty slots).  Identity is
        decoupled from position: re-packing moves slots but never renames them (§1 last
        paragraph).
    ``gen_chunk`` : ``int64 [eb, capacity]``
        Index of the chunk that produced the summary, ``4 * gen_write - 1``
        (``source/eeg_fm/streaming.py:68``); ``0`` for empty slots.
    ``age`` : ``int64 [eb, capacity]``
        ``writes - gen_write`` in write counts (1 write = 4 chunks = 2 s @256 Hz,
        ``source/eeg_fm/config.py:8-9,34``); ``0`` for empty slots.  Derived, never stored
        independently: it is recomputed from ``writes`` and ``gen_write`` on construction.
    ``length`` : ``int64 [eb]``
        ``min(writes, capacity)`` (invariant I2).  Derived on construction.
    ``writes`` : ``int64 [eb]``
        Number of writes this row has accepted (``N_write`` of contract C1).
    ``channel`` : ``int64 [eb]``
        Row -> channel map, ``arange(eb) % num_channels``.
    ``recording_id`` : ``int``
        Record boundary marker; :meth:`MemoryManager.reset` clears everything on change
        (design §8 V6).

    Structural extensions over the field list in the task card (documented in
    ``reports/ND-050-implementation.md`` §"偏离与理由"): ``recent_capacity`` and
    ``old_capacity`` are stored so that :func:`apply_step` can locate ``H`` / ``R`` /
    ``c`` without an extra argument, and ``eq`` is disabled because dataclass' generated
    ``__eq__`` would compare tensors and raise "Boolean value of Tensor is ambiguous".

    ``is_old`` is **not** stored: it is derived from the position (design §1: "派生 flag
    不入存储"), see :meth:`is_old`.
    """

    values: torch.Tensor
    gen_write: torch.Tensor
    slot_id: torch.Tensor
    gen_chunk: torch.Tensor
    age: torch.Tensor
    length: torch.Tensor
    writes: torch.Tensor
    channel: torch.Tensor
    recording_id: int
    recent_capacity: int
    old_capacity: int

    def __init__(
        self,
        num_channels: int,
        *,
        capacity: int = DEFAULT_CAPACITY,
        slow_dim: int = 192,
        batch_size: int = 1,
        device: Optional[Union[torch.device, str]] = None,
        dtype: torch.dtype = torch.float32,
        recording_id: int = 0,
        recent_capacity: int = DEFAULT_RECENT_CAPACITY,
        old_capacity: int = DEFAULT_OLD_CAPACITY,
        values: Optional[torch.Tensor] = None,
        gen_write: Optional[torch.Tensor] = None,
        slot_id: Optional[torch.Tensor] = None,
        gen_chunk: Optional[torch.Tensor] = None,
        writes: Optional[torch.Tensor] = None,
    ) -> None:
        """Allocate an empty arena, or wrap already-built tensors.

        Parameters
        ----------
        num_channels, batch_size:
            ``C`` and ``B``; the row count is ``eb = B * C``.  ``slow_dim`` defaults to
            ``192`` (``source/eeg_fm/config.py:18``) and is ignored when ``values`` is given.
        capacity, recent_capacity, old_capacity:
            ``8 / 4 / 4`` by default (``config.py:33`` = ``8``; design §1 splits it into
            ``R = 4`` and ``H = 4``).  ``recent_capacity + old_capacity`` must equal
            ``capacity``, otherwise the "5 choose 4" decision cannot rebuild a full window.
        device, dtype:
            Where the tensors live and their float dtype; both are overridden by the
            tensors themselves when ``values`` / ``gen_write`` are supplied.
        recording_id:
            Record boundary marker (design §8 V6).
        values, gen_write, slot_id, gen_chunk, writes:
            Pre-built state (used by :func:`apply_step` and
            :meth:`MemoryManager.restore`).  ``length`` and ``age`` are always recomputed
            from ``writes`` / ``gen_write`` so that I2 and the age relation have a single
            source of truth; ``slot_id`` / ``gen_chunk`` are derived from ``gen_write`` and
            ``channel`` when omitted.

        Raises
        ------
        ValueError
            On inconsistent capacities, shapes, dtypes, or a ``gen_write`` outside
            ``[0, writes]``.
        """
        num_channels = int(num_channels)
        batch_size = int(batch_size)
        capacity = int(capacity)
        recent_capacity = int(recent_capacity)
        old_capacity = int(old_capacity)
        if num_channels < 1 or batch_size < 1:
            raise ValueError(f"num_channels/batch_size 必须 >= 1，收到 {num_channels}/{batch_size}")
        if recent_capacity < 1 or old_capacity < 1:
            raise ValueError(
                f"recent_capacity/old_capacity 必须 >= 1，收到 {recent_capacity}/{old_capacity}"
            )
        if recent_capacity + old_capacity != capacity:
            raise ValueError(
                f"recent_capacity({recent_capacity}) + old_capacity({old_capacity}) "
                f"!= capacity({capacity})：5 选 4 之后窗口无法拼回满额（设计 §6）"
            )
        rows = batch_size * num_channels
        dev = torch.device(device) if device is not None else torch.device("cpu")

        if values is None:
            values = torch.zeros((rows, capacity, int(slow_dim)), device=dev, dtype=dtype)
        else:
            if values.dim() != 3:
                raise ValueError(f"values 必须是 3 维 [eb, capacity, slow_dim]，收到 {values.dim()} 维")
            if values.size(0) != rows or values.size(1) != capacity:
                raise ValueError(
                    f"values 形状 {tuple(values.shape)} 与 eb={rows} / capacity={capacity} 不符"
                )
            if not values.is_floating_point():
                raise ValueError(f"values 必须是浮点张量，收到 dtype={values.dtype}")
            dev = values.device
            dtype = values.dtype
            slow_dim = int(values.size(2))

        dim = int(slow_dim)
        if gen_write is None:
            gen_write = torch.zeros((rows, capacity), dtype=torch.int64, device=dev)
        else:
            gen_write = _as_index_tensor(gen_write, (rows, capacity), "gen_write", dev)
            if bool((gen_write < 0).any()):
                raise ValueError("gen_write 必须 >= 0（0 = 空槽，设计 §1）")

        channel = (
            torch.arange(rows, dtype=torch.int64, device=dev) % num_channels
        )
        if writes is None:
            writes = torch.zeros((rows,), dtype=torch.int64, device=dev)
        else:
            writes = _as_index_tensor(writes, (rows,), "writes", dev)
            if bool((writes < 0).any()):
                raise ValueError("writes 必须 >= 0")
        if bool((gen_write > writes.unsqueeze(1)).any()):
            raise ValueError(
                "gen_write 大于该行的 writes：槽的写序号不可能超过已写次数（设计 §1）"
            )

        if slot_id is None:
            slot_id = torch.where(
                gen_write > 0,
                channel.unsqueeze(1) * SLOT_ID_STRIDE + gen_write,
                torch.zeros_like(gen_write),
            )
        else:
            slot_id = _as_index_tensor(slot_id, (rows, capacity), "slot_id", dev)
        if gen_chunk is None:
            gen_chunk = torch.where(
                gen_write > 0,
                gen_write * DEFAULT_WRITE_EVERY_N_STEPS - 1,
                torch.zeros_like(gen_write),
            )
        else:
            gen_chunk = _as_index_tensor(gen_chunk, (rows, capacity), "gen_chunk", dev)

        length = torch.clamp(writes, max=capacity)
        age = torch.where(
            gen_write > 0,
            writes.unsqueeze(1) - gen_write,
            torch.zeros_like(gen_write),
        )

        object.__setattr__(self, "values", values)
        object.__setattr__(self, "gen_write", gen_write)
        object.__setattr__(self, "slot_id", slot_id)
        object.__setattr__(self, "gen_chunk", gen_chunk)
        object.__setattr__(self, "age", age)
        object.__setattr__(self, "length", length)
        object.__setattr__(self, "writes", writes)
        object.__setattr__(self, "channel", channel)
        object.__setattr__(self, "recording_id", int(recording_id))
        object.__setattr__(self, "recent_capacity", recent_capacity)
        object.__setattr__(self, "old_capacity", old_capacity)

    # -- derived views --------------------------------------------------------------

    @property
    def capacity(self) -> int:
        """Total slots per row (``values.size(1)``)."""
        return int(self.values.size(1))

    @property
    def slow_dim(self) -> int:
        """Summary width ``d`` (``values.size(2)``), 192 in the real configuration."""
        return int(self.values.size(2))

    @property
    def num_rows(self) -> int:
        """Row count ``eb = B * C``."""
        return int(self.values.size(0))

    @property
    def num_channels(self) -> int:
        """Channel count ``C``, recovered from the row -> channel map."""
        if self.num_rows == 0:
            return 1
        return int(self.channel.max().item()) + 1

    @property
    def batch_size(self) -> int:
        """Batch size ``B = eb // C``."""
        return self.num_rows // max(self.num_channels, 1)

    @property
    def device(self) -> torch.device:
        """Device of every tensor in the structure."""
        return self.values.device

    @property
    def dtype(self) -> torch.dtype:
        """Float dtype of ``values``."""
        return self.values.dtype

    def valid(self) -> torch.Tensor:
        """Occupancy mask.

        Returns
        -------
        torch.Tensor
            ``bool [eb, capacity]``, ``True`` where ``gen_write > 0``.
        """
        return self.gen_write > 0

    def is_old(self, recent_capacity: Optional[int] = None) -> torch.Tensor:
        """``is_old`` flag derived from the position, never stored (design §1).

        ``is_old = valid & (position < capacity - recent_capacity)``: with the default
        ``capacity=8`` / ``recent=4`` that is ``position < 4``, i.e. the ``H`` half.

        Parameters
        ----------
        recent_capacity:
            Override for the ``R`` width; defaults to the value stored on this structure.

        Returns
        -------
        torch.Tensor
            ``bool [eb, capacity]``.
        """
        recent = int(self.recent_capacity if recent_capacity is None else recent_capacity)
        position = torch.arange(self.capacity, dtype=torch.int64, device=self.device)
        return self.valid() & (position.view(1, self.capacity) < self.capacity - recent)


@dataclass(frozen=True, eq=False)
class StepResult:
    """Immutable result of one write step (design §7 ``apply`` return value).

    All index tensors are ``int64`` and all masks are ``bool``; no float tensor is returned,
    so nothing here can enter a computation graph (design §0 conclusion 6).  ``eq`` is
    disabled for the same reason as on :class:`MemorySlots`.

    Fields
    ------
    ``write_index`` : ``int64 [eb]``
        ``gen_write`` of the summary written by this step, ``0`` for rows that did not
        write (missing / padding channel).
    ``reader_order`` : ``int64 [eb, capacity]``
        Reader set in physical position order, i.e. oldest -> newest, with leading zeros
        for the not-yet-filled head of the arena (the same left padding as the physical
        layout; ``0`` = empty).  It equals the new ``gen_write`` tensor by construction.
    ``reader_slot_ids`` : ``int64 [eb, capacity]``
        ``slot_id`` of the same positions.
    ``keep_mask_row`` : ``bool [eb, capacity]``
        ``True`` where the slot is inside this step's reader set (i.e. occupied).  For
        ``eb == 1`` this is the ``[capacity]`` row of the streaming reader.
    ``evicted`` : ``Optional[int64 [eb]]``
        ``None`` when no row evicted anything this step; otherwise the ``gen_write`` of the
        evicted summary per row and ``0`` for rows that did not evict.
    ``h_set`` : ``int64 [eb, old_capacity]``
        The physical ``H`` slice ``gen_write[:, :old_capacity]`` (oldest -> newest, leading
        zeros while ``H`` is still filling).  This is a slice of the layout, not a
        separately maintained list.
    ``r_set`` : ``int64 [eb, recent_capacity]``
        The physical ``R`` slice ``gen_write[:, capacity - recent_capacity:]``.
    ``candidate_ids`` : ``int64 [eb, old_capacity + 1]``
        ``slot_id`` of ``[H oldest, ..., H newest, c]`` for rows that executed the decision,
        ``0`` elsewhere (design §4 candidate order, contract §6).  This is the
        ``candidate_ids`` field of the diagnostic receipt in
        ``reports/ND-049-bounded-run-proposal.md`` §4.
    ``candidate_gen_write`` : ``int64 [eb, old_capacity + 1]``
        The same candidate sequence expressed as ``gen_write`` (the notation used by the
        §4 table, where the ninth write yields ``[1, 2, 3, 4, 5]``).
    ``action_ids`` : ``int64 [eb]``
        Eviction position ``0 .. old_capacity`` actually executed by each row; ``0`` for
        rows that did not decide.
    ``decided`` : ``bool [eb]``
        Whether the row executed the "5 choose 4" decision this step (``k >= 9`` and the
        row is available; design §2).
    """

    write_index: torch.Tensor
    reader_order: torch.Tensor
    reader_slot_ids: torch.Tensor
    keep_mask_row: torch.Tensor
    evicted: Optional[torch.Tensor]
    h_set: torch.Tensor
    r_set: torch.Tensor
    candidate_ids: torch.Tensor
    candidate_gen_write: torch.Tensor
    action_ids: torch.Tensor
    decided: torch.Tensor


# --------------------------------------------------------------------------------------
# pure step function
# --------------------------------------------------------------------------------------


def apply_step(
    slots: MemorySlots,
    write_index: int,
    new_summary: Union[torch.Tensor, List[float]],
    action_ids: torch.Tensor,
    available: Optional[torch.Tensor] = None,
) -> Tuple[MemorySlots, StepResult]:
    """Write one summary per row, run the eviction decision, and return new state.

    This is the ``apply`` of design §7: a pure function.  The input ``slots`` is never
    touched; the returned :class:`MemorySlots` shares no storage with it (contract C1-0 /
    §7.3(c)).

    Algorithm (design §2 timeline, §4 worked example):

    * ``length < capacity`` (cold start, no eviction pressure): the window shifts one
      position towards index 0 and the new summary lands in the last position; ``length``
      grows by one.  This is the same operation sequence as
      ``source/eeg_fm/modules/memory_bank.py:22-26`` (``roll(-1)`` + tail write).
    * ``length == capacity`` (``k >= 9``): ``R_old`` is positions ``4..7`` and ``H_old``
      positions ``0..3``; the new summary enters ``R`` so the oldest ``R`` member ``c``
      (position ``old_capacity``, ``gen_write = k - 4``) is pushed out.  Candidates are
      positions ``0 .. old_capacity`` = ``[H oldest, ..., H newest, c]``; ``action_ids``
      indexes that sequence directly, exactly one candidate is dropped, the surviving
      ``old_capacity`` entries become the new ``H``, positions ``old_capacity + 1 ..
      capacity - 1`` become ``H ++ R``'s new ``R`` (oldest first) and the new summary is
      appended.  ``a0`` is therefore bitwise ``FIFO8`` (drop the oldest, ``s_{k-8}``).
    * A row with ``available=False`` writes nothing: its window, ``writes``, ``length`` and
      ``H`` are bitwise unchanged and it reports ``evicted = 0``, ``decided = False``,
      ``action_ids = 0`` (design §2 closing table).

    All rows share one ``gather`` path: for every row a source-position index of length
    ``capacity`` selects the surviving entries and the appended value overwrites the last
    position (frozen rows append their own current last value, which expresses "unchanged"
    through the same path).  No in-place write is performed on any input tensor.

    Parameters
    ----------
    slots:
        Current arena, ``[eb, capacity, slow_dim]`` plus metadata (see :class:`MemorySlots`).
    write_index:
        Global 1-based write ordinal ``k`` of this step (design §2: ``k = t/n + 1``).  It is
        validated against the per-row counters: a row may lag (missing channel) but never
        exceed it.  Per-row identities use ``writes + 1`` so that a channel that missed
        writes keeps a dense ``gen_write`` sequence.
    new_summary:
        ``[eb, slow_dim]`` (or ``[slow_dim]`` / ``[1, slow_dim]`` broadcast) float tensor.
    action_ids:
        ``int64 [eb]`` eviction position in ``0 .. old_capacity``; ``0`` = ``a0`` (FIFO).
        Rows that cannot decide (``.length < capacity`` or ``available=False``) must pass
        ``0``; anything else raises instead of silently degrading (design §8 V14).
    available:
        Optional ``bool [eb]`` (or ``[C]`` / scalar) row availability mask.

    Returns
    -------
    Tuple[MemorySlots, StepResult]
        Fresh slots and the step receipt.

    Raises
    ------
    ValueError
        ``write_index < 1``; ``action_ids`` out of range; a non-zero action for a row that
        cannot decide (empty ``H`` / cold start / unavailable channel); a summary whose
        dtype, device or shape disagrees with the arena; a row whose ``writes`` would
        exceed ``write_index``.
    """
    write_index = int(write_index)
    if write_index < 1:
        raise ValueError(f"write_index 必须 >= 1（1-based，设计 §2），收到 {write_index}")

    capacity = slots.capacity
    old_capacity = slots.old_capacity
    recent_capacity = slots.recent_capacity
    rows = slots.num_rows
    dim = slots.slow_dim
    device = slots.device

    summary = _prepare_summary(new_summary, rows, dim, device, slots.dtype)
    active = _normalize_available(
        available, rows, device, num_channels=slots.num_channels
    )

    act = _as_index_tensor(
        torch.as_tensor(action_ids, device=device).reshape(-1), (rows,), "action_ids", device
    )
    out_of_range = (act < 0) | (act > old_capacity)
    if bool(out_of_range.any()):
        bad_rows = out_of_range.nonzero(as_tuple=False).reshape(-1).tolist()
        raise ValueError(
            f"行 {bad_rows} 的淘汰位越界：合法范围 0..{old_capacity}"
            f"（候选序列 = H({old_capacity}) + c，设计 §4 / 契约 C2）"
        )

    can_decide = active & (slots.length == capacity)
    blocked = (act != 0) & ~can_decide
    if bool(blocked.any()):
        bad_rows = blocked.nonzero(as_tuple=False).reshape(-1).tolist()
        raise ValueError(
            f"行 {bad_rows} 请求了非默认淘汰位，但本步无法执行 5 选 4 决策"
            f"（length < capacity 即 H 未满，或通道缺失）：设计 §2 只允许 k >= 9 且"
            f" available=True 的行执行动作，禁止静默降级为 a0"
        )

    # ---- source positions ---------------------------------------------------------
    positions = torch.arange(capacity, dtype=torch.int64, device=device)
    identity_src = positions
    grow_src = torch.cat(
        [torch.arange(1, capacity, dtype=torch.int64, device=device), positions[-1:]], dim=0
    )
    table = _decision_source_table(capacity, old_capacity, device)

    source = identity_src.unsqueeze(0).expand(rows, capacity).clone()
    source = torch.where(active.unsqueeze(1), grow_src.unsqueeze(0).expand(rows, capacity), source)
    decide_src = table.index_select(0, act.clamp(min=0, max=old_capacity))
    source = torch.where(can_decide.unsqueeze(1), decide_src, source)

    # ---- gather survivors and append ---------------------------------------------
    gathered_values = torch.gather(
        slots.values, 1, source.unsqueeze(-1).expand(rows, capacity, dim)
    )
    gathered_gen_write = torch.gather(slots.gen_write, 1, source)

    last_position = positions == capacity - 1
    append_value = torch.where(
        active.unsqueeze(1), summary, slots.values[:, capacity - 1, :]
    )
    appended_gen_write = torch.where(
        active, slots.writes + 1, slots.gen_write[:, capacity - 1]
    )

    new_values = torch.where(
        last_position.view(1, capacity, 1),
        append_value.unsqueeze(1).expand(rows, capacity, dim),
        gathered_values,
    )
    new_gen_write = torch.where(
        last_position.view(1, capacity),
        appended_gen_write.unsqueeze(1).expand(rows, capacity),
        gathered_gen_write,
    )
    new_writes = torch.where(active, slots.writes + 1, slots.writes)

    if bool((new_writes > write_index).any()):
        raise ValueError(
            f"行 writes 超过 write_index={write_index}：write_index 与每行已写次数不一致"
            f"（缺失通道的行只能落后，不能超前）"
        )

    new_slots = MemorySlots(
        slots.num_channels,
        capacity=capacity,
        slow_dim=dim,
        batch_size=slots.batch_size,
        device=device,
        dtype=slots.dtype,
        recording_id=slots.recording_id,
        recent_capacity=recent_capacity,
        old_capacity=old_capacity,
        values=new_values,
        gen_write=new_gen_write,
        writes=new_writes,
    )

    # ---- receipt -----------------------------------------------------------------
    zeros_rows = torch.zeros(rows, dtype=torch.int64, device=device)
    if bool(can_decide.any()):
        evicted_gen = torch.gather(
            slots.gen_write, 1, act.clamp(min=0, max=old_capacity).unsqueeze(1)
        ).squeeze(1)
        evicted: Optional[torch.Tensor] = torch.where(can_decide, evicted_gen, zeros_rows)
    else:
        evicted = None

    candidate_width = old_capacity + 1
    candidate_ids = torch.where(
        can_decide.unsqueeze(1),
        slots.slot_id[:, :candidate_width],
        torch.zeros((rows, candidate_width), dtype=torch.int64, device=device),
    )
    candidate_gen_write = torch.where(
        can_decide.unsqueeze(1),
        slots.gen_write[:, :candidate_width],
        torch.zeros((rows, candidate_width), dtype=torch.int64, device=device),
    )
    written = torch.where(active, new_gen_write[:, capacity - 1], zeros_rows)

    result = StepResult(
        write_index=written,
        reader_order=new_gen_write,
        reader_slot_ids=new_slots.slot_id,
        keep_mask_row=new_gen_write > 0,
        evicted=evicted,
        h_set=new_gen_write[:, :old_capacity],
        r_set=new_gen_write[:, capacity - recent_capacity :],
        candidate_ids=candidate_ids,
        candidate_gen_write=candidate_gen_write,
        action_ids=torch.where(can_decide, act, zeros_rows),
        decided=can_decide,
    )
    return new_slots, result


# --------------------------------------------------------------------------------------
# manager
# --------------------------------------------------------------------------------------


class MemoryManager:
    """Stateful wrapper around :class:`MemorySlots` for one run (design §3, §7).

    The manager owns the arena, the per-row write counters and the eviction clock
    ``evict_step[eb, J]`` (``0`` = never evicted, otherwise the write ordinal ``k`` that
    evicted that ``gen_write``) used to build the training-side ``keep_mask``.  It owns no
    parameters, registers no buffer and never appears in ``state_dict`` (design §0
    conclusion 5).  It implements **no** predictor, **no** learned scorer and **no** rollout
    (design §3 last paragraph).

    Typical streaming use (``source/eeg_fm/streaming.py:74`` then ``:79``)::

        result = manager.step(k, mk)                       # write, choose a0 (FIFO)
        values, length, slot_ids, ages = manager.reader_view()
        # memory_context.forward(h, SequenceBuffer(values, length))  -- zero changes

    Typical training-side use: run the manager over all write steps with the chosen actions,
    then :meth:`build_keep_mask` for the whole window.
    """

    def __init__(
        self,
        num_channels: int,
        *,
        capacity: int = DEFAULT_CAPACITY,
        recent_capacity: int = DEFAULT_RECENT_CAPACITY,
        old_capacity: int = DEFAULT_OLD_CAPACITY,
        slow_dim: int = 192,
        batch_size: int = 1,
        device: Optional[Union[torch.device, str]] = None,
        dtype: torch.dtype = torch.float32,
        num_writes: int = 300,
        recording_id: int = 0,
    ) -> None:
        """Build an empty arena for ``num_channels`` channels and ``batch_size`` items.

        Parameters
        ----------
        num_channels:
            ``C``; 2 for ``sleepedf`` / ``chbmit_2ch`` (``finetune/dataset_specs.py:56,79``),
            15 for ``chbmit`` (``dataset_specs.py:67``).
        capacity, recent_capacity, old_capacity:
            ``8 / 4 / 4`` (``source/eeg_fm/config.py:33``; design §1).  The split must sum to
            ``capacity``.
        slow_dim:
            Summary width, 192 (``config.py:18``).
        batch_size:
            ``B``; the arena has ``eb = B * C`` rows.
        device, dtype:
            Where the tensors live and their float dtype.
        num_writes:
            Number of write steps to be tracked by ``evict_step``; 300 for a 1200-chunk
            window (``source/eeg_fm/model.py:105-109``, ``reports/ND-048.md:98``).  A write
            ordinal above this width raises instead of silently dropping mask history.
        recording_id:
            Record boundary marker (design §8 V6).

        Raises
        ------
        ValueError
            On non-positive sizes or a capacity split that does not sum to ``capacity``.
        """
        num_channels = int(num_channels)
        batch_size = int(batch_size)
        capacity = int(capacity)
        recent_capacity = int(recent_capacity)
        old_capacity = int(old_capacity)
        num_writes = int(num_writes)
        if num_channels < 1 or batch_size < 1 or num_writes < 1:
            raise ValueError(
                f"num_channels/batch_size/num_writes 必须 >= 1，"
                f"收到 {num_channels}/{batch_size}/{num_writes}"
            )
        if recent_capacity < 1 or old_capacity < 1:
            raise ValueError(
                f"recent_capacity/old_capacity 必须 >= 1，收到 {recent_capacity}/{old_capacity}"
            )
        if recent_capacity + old_capacity != capacity:
            raise ValueError(
                f"recent_capacity({recent_capacity}) + old_capacity({old_capacity}) "
                f"!= capacity({capacity})（设计 §1 / §6）"
            )

        self._num_channels = num_channels
        self._batch_size = batch_size
        self._num_rows = num_channels * batch_size
        self._capacity = capacity
        self._recent_capacity = recent_capacity
        self._old_capacity = old_capacity
        self._slow_dim = int(slow_dim)
        self._dtype = dtype
        self._device = torch.device(device) if device is not None else torch.device("cpu")
        self._num_writes = num_writes
        self._evict_step = torch.zeros(
            (self._num_rows, num_writes), dtype=torch.int64, device=self._device
        )
        self._slots = MemorySlots(
            self._num_channels,
            capacity=self._capacity,
            slow_dim=self._slow_dim,
            batch_size=self._batch_size,
            device=self._device,
            dtype=self._dtype,
            recording_id=int(recording_id),
            recent_capacity=self._recent_capacity,
            old_capacity=self._old_capacity,
        )

    # -- read-only properties -------------------------------------------------------

    @property
    def slots(self) -> MemorySlots:
        """Current immutable arena (never mutate it; every step returns a new one)."""
        return self._slots

    @property
    def num_channels(self) -> int:
        """``C``."""
        return self._num_channels

    @property
    def batch_size(self) -> int:
        """``B``."""
        return self._batch_size

    @property
    def num_rows(self) -> int:
        """``eb = B * C``."""
        return self._num_rows

    @property
    def capacity(self) -> int:
        """Total slots per row (8)."""
        return self._capacity

    @property
    def recent_capacity(self) -> int:
        """``R`` width (4)."""
        return self._recent_capacity

    @property
    def old_capacity(self) -> int:
        """``H`` width (4)."""
        return self._old_capacity

    @property
    def slow_dim(self) -> int:
        """Summary width (192)."""
        return self._slow_dim

    @property
    def num_writes(self) -> int:
        """Tracked write-step budget (300)."""
        return self._num_writes

    @property
    def device(self) -> torch.device:
        """Device of every tensor."""
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        """Float dtype of the summaries."""
        return self._dtype

    @property
    def evict_step(self) -> torch.Tensor:
        """Eviction clock, ``int64 [eb, num_writes]`` (``0`` = never evicted).

        A clone is returned so callers cannot mutate the manager's bookkeeping; the
        training-side ``keep_mask`` is derived from it in :meth:`build_keep_mask`.
        """
        return self._evict_step.clone()

    # -- action space ---------------------------------------------------------------

    def _channel_available(self, available: Optional[torch.Tensor]) -> torch.Tensor:
        """Per-channel availability, ``bool [C]`` (``True`` only if every row is available).

        Streaming and diagnostics use ``B = 1``, where a channel owns exactly one row and
        this is precisely the per-channel mask of design §2's closing table.

        Raises
        ------
        ValueError
            If ``available`` matches neither ``[eb]``, ``[C]`` nor a scalar.
        """
        if available is None:
            return torch.ones(self._num_channels, dtype=torch.bool, device=self._device)
        rows = _normalize_available(
            available,
            self._num_rows,
            self._device,
            num_channels=self._num_channels,
        )
        return rows.view(self._batch_size, self._num_channels).all(dim=0)

    def action_space_size(self, available: Optional[torch.Tensor] = None) -> int:
        """Size of the action set, ``1 + 4 * C_avail`` (contract C2, design §6).

        Parameters
        ----------
        available:
            Optional availability mask; channels that are entirely unavailable lose their
            four alternative actions, so the space is recorded as ``1 + 4 * C_avail``
            instead of being silently truncated.

        Returns
        -------
        int
            ``9`` for ``C = 2``, ``61`` for ``C = 15``, ``1 + 4 * C_avail`` otherwise.
            ``5^C`` (the full cartesian product) is explicitly excluded by contract §6.
        """
        return 1 + 4 * int(self._channel_available(available).sum().item())

    def resolve_action(
        self, action_id: int, available: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Map a global action id to per-row eviction positions.

        Global ids (contract C2 / design §6): ``0`` = ``a0`` for every row (FIFO, the
        default); ``1 .. 4C`` = channel ``(id - 1) // 4`` with eviction position
        ``1 + (id - 1) % 4``.  At most one channel deviates from ``a0`` per step, which is
        why ``|A_t| = 1 + 4C`` and not ``5^C``.

        Parameters
        ----------
        action_id:
            Python ``int`` in ``0 .. 4C``.
        available:
            Optional availability mask; a channel whose rows are unavailable has no
            alternative action (design §2 closing table).

        Returns
        -------
        torch.Tensor
            ``int64 [eb]`` eviction positions in ``0 .. 4``.

        Raises
        ------
        ValueError
            For a non-``int`` argument, an id outside ``0 .. 4C``, or an id pointing at an
            unavailable channel — never a silent fallback to ``a0`` (design §8 V14).
        """
        if isinstance(action_id, bool) or not isinstance(action_id, int):
            raise ValueError(
                f"action_id 必须是 int（全局动作 id），收到 {type(action_id).__name__}"
            )
        upper = 4 * self._num_channels
        if action_id < 0 or action_id > upper:
            raise ValueError(
                f"动作 id {action_id} 越界：合法范围 0..{upper}（|A_t| = 1 + 4C，"
                f"契约 C2 / 设计 §6；C={self._num_channels}）"
            )
        if action_id == 0:
            return torch.zeros(self._num_rows, dtype=torch.int64, device=self._device)
        channel = (action_id - 1) // 4
        eviction_position = 1 + (action_id - 1) % 4
        channel_available = self._channel_available(available)
        if not bool(channel_available[channel].item()):
            raise ValueError(
                f"通道 {channel} 不可用（缺失 / padding），其 4 个替代动作不可用；"
                f"实际动作空间为 1 + 4*C_avail = {self.action_space_size(available)}"
                f"（设计 §2 末段 / §6）"
            )
        channels = torch.arange(self._num_rows, dtype=torch.int64, device=self._device)
        channels = channels % self._num_channels
        return torch.where(
            channels == channel,
            torch.full_like(channels, eviction_position),
            torch.zeros_like(channels),
        )

    def _normalize_action(
        self, action: Union[int, torch.Tensor, List[int], Tuple[int, ...]],
        available: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Accept either a global action id or per-row eviction positions.

        * ``int`` (or a 1-element tensor / sequence): a global id, routed through
          :meth:`resolve_action`.
        * tensor / sequence of length ``eb``: per-row eviction positions in ``0 .. 4``,
          validated here and not only downstream: every entry must lie in ``0 .. 4``, a
          channel that is unavailable may not deviate from ``a0``, at most one
          available channel may deviate from FIFO ``a0``, and that deviating channel must
          use one single eviction position across all its rows（全局动作对同一通道只给一个
          淘汰位）(contract C2: ``|A_t| = 1 + 4C``, never ``5^C``).  :func:`apply_step`
          keeps its own downstream availability check.
        """
        if torch.is_tensor(action) or isinstance(action, (list, tuple)):
            tensor = torch.as_tensor(action, device=self._device).reshape(-1)
            if tensor.is_floating_point():
                raise ValueError("action 张量必须是整数（逐行淘汰位 0..4 或全局 id）")
            if tensor.numel() == self._num_rows:
                action_rows = tensor.to(torch.int64)
                if bool((action_rows < 0).any()) or bool((action_rows > 4).any()):
                    raise ValueError(
                        f"逐行淘汰位必须在 0..4，收到 min={int(action_rows.min())} "
                        f"max={int(action_rows.max())}"
                    )
                channel_of_row = torch.arange(
                    self._num_rows, dtype=torch.int64, device=self._device
                ) % self._num_channels
                avail = self._channel_available(available)
                deviating = [
                    c
                    for c in range(self._num_channels)
                    if bool((action_rows[channel_of_row == c] != 0).any())
                ]
                for c in deviating:
                    if not bool(avail[c]):
                        raise ValueError(
                            f"通道 {c} 不可用，不能有偏离 FIFO 的动作（设计 §2 收尾表）"
                        )
                if len(deviating) > 1:
                    raise ValueError(
                        f"逐行动作有 {len(deviating)} 个通道偏离 FIFO {deviating}，"
                        f"契约 C2 允许最多 1 个（|A_t| = 1 + 4C，而非 5^C；"
                        f"C={self._num_channels}）"
                    )
                for c in deviating:
                    channel_rows = action_rows[channel_of_row == c]
                    if bool((channel_rows != channel_rows[0]).any()):
                        raise ValueError(
                            f"通道 {c} 内多行给了不同淘汰位 {channel_rows.tolist()}："
                            f"全局动作 a_t 对同一通道只能给出同一个淘汰位，"
                            f"该组合不在 A_t 内（|A_t| = 1 + 4C）"
                        )
                return action_rows
            if tensor.numel() == 1:
                return self.resolve_action(int(tensor.item()), available)
            raise ValueError(
                f"action 长度 {tensor.numel()} 既不等于行数 {self._num_rows} 也不等于 1"
            )
        if isinstance(action, bool) or not isinstance(action, int):
            raise ValueError(
                f"action 必须是 int / [eb] int64 张量，收到 {type(action).__name__}"
            )
        return self.resolve_action(int(action), available)

    # -- stepping -------------------------------------------------------------------

    def step(
        self,
        write_index: int,
        new_summary: Union[torch.Tensor, List[float]],
        mode: Union[str, RunMode] = RunMode.FIFO_DEGENERATE,
        action: Optional[Union[int, torch.Tensor, List[int], Tuple[int, ...]]] = None,
        available: Optional[torch.Tensor] = None,
    ) -> StepResult:
        """Write the summaries of one write step and apply the eviction decision.

        Parameters
        ----------
        write_index:
            Global 1-based write ordinal ``k`` (``k = t / n + 1``; the write happens at
            chunk ``n * k - 1``, ``source/eeg_fm/streaming.py:68``).
        new_summary:
            ``[eb, slow_dim]`` float tensor (``[slow_dim]`` / ``[1, slow_dim]`` are
            broadcast), the raw ``MemoryWriter`` output (contract C1-0: the bank stores the
            writer's original summary).
        mode:
            :class:`RunMode` or its string value; default ``FIFO_DEGENERATE`` — the delivered
            main path, bitwise equal to ``FIFO8`` (design §0 conclusion 2, §8 V4).
        action:
            ``None`` for ``fifo_degenerate`` / ``fifo_reference`` (they accept no action);
            mandatory for ``oracle_evict``.  Either a global id in ``0 .. 4C`` (see
            :meth:`resolve_action`) or an ``int64 [eb]`` tensor of per-row eviction
            positions in ``0 .. 4`` for pure-function tests.
        available:
            Optional availability mask (``[eb]``, ``[C]`` or scalar).  ``False`` rows skip
            the write entirely and keep their window bitwise unchanged (design §2).

        Returns
        -------
        StepResult
            The step receipt (see :class:`StepResult`).

        Raises
        ------
        ValueError
            Unknown mode; an action supplied to a mode that does not take one; a missing
            action for ``oracle_evict``; or any error raised by :func:`apply_step`
            (out-of-range eviction position, eviction on a row with an empty ``H``, forcing
            an action on an unavailable channel).  On any error the manager state is left
            untouched: the new arena is only installed after ``apply_step`` returns.
        """
        run_mode = _coerce_mode(mode)
        write_index = int(write_index)

        if run_mode is RunMode.FIFO_REFERENCE:
            if action is not None:
                raise ValueError(
                    "fifo_reference 是独立实现的退化参考路径（恒 FIFO），不接受 action"
                    "（设计 §3）"
                )
            return self._reference_step(write_index, new_summary, available)

        if run_mode is RunMode.FIFO_DEGENERATE:
            if action is not None:
                raise ValueError(
                    "fifo_degenerate 恒选 a0，不接受 action；需要显式动作请使用 "
                    "RunMode.ORACLE_EVICT（设计 §3）"
                )
            action_ids = torch.zeros(self._num_rows, dtype=torch.int64, device=self._device)
        else:
            if action is None:
                raise ValueError(
                    "oracle_evict 必须显式给出 action（脚本化动作序列，设计 §3）"
                )
            action_ids = self._normalize_action(action, available)

        new_slots, result = apply_step(
            self._slots, write_index, new_summary, action_ids, available
        )
        self._record_evictions(result.evicted, write_index)
        self._slots = new_slots
        return result

    def _reference_step(
        self,
        write_index: int,
        new_summary: Union[torch.Tensor, List[float]],
        available: Optional[torch.Tensor],
    ) -> StepResult:
        """Independent FIFO reference implementation of one write step (design §3).

        Deliberately naive and structurally different from :func:`apply_step`: the arena is
        flattened into a python list of ``gen_write`` members per row, the new member is
        appended, and if the list overflows only the oldest member is dropped (ring buffer
        semantics).  The window is then rebuilt with ``torch.stack`` (no ``gather``, no
        position table), so agreement with the degenerate path is a genuine cross-check
        rather than the same code twice.

        Raises
        ------
        ValueError
            If the row's ``writes`` would exceed ``write_index``.
        """
        write_index = int(write_index)
        if write_index < 1:
            raise ValueError(f"write_index 必须 >= 1（1-based，设计 §2），收到 {write_index}")
        slots = self._slots
        capacity = slots.capacity
        rows = slots.num_rows
        dim = slots.slow_dim
        device = slots.device
        summary = _prepare_summary(new_summary, rows, dim, device, slots.dtype)
        active = _normalize_available(
            available, rows, device, num_channels=self._num_channels
        )

        gen_write_rows = slots.gen_write.tolist()
        write_rows = slots.writes.tolist()
        zero_value = torch.zeros(dim, device=device, dtype=slots.dtype)
        stacked_values: List[torch.Tensor] = []
        stacked_gen_write: List[List[int]] = []
        new_write_counts: List[int] = []
        evicted_values: List[int] = []

        for row in range(rows):
            members = [
                (position, gen_write_rows[row][position])
                for position in range(capacity)
                if gen_write_rows[row][position] > 0
            ]
            values = [slots.values[row, position] for position, _ in members]
            gens = [gen for _, gen in members]
            evicted = 0
            if bool(active[row].item()):
                gens.append(write_rows[row] + 1)
                values.append(summary[row])
                write_after = write_rows[row] + 1
                if len(gens) > capacity:
                    evicted = gens.pop(0)
                    values.pop(0)
                if write_after > write_index:
                    raise ValueError(
                        f"行 {row} 的 writes={write_after} 超过 write_index={write_index}"
                    )
            else:
                write_after = write_rows[row]
            pad = capacity - len(gens)
            stacked_values.append(torch.stack([zero_value] * pad + values, dim=0))
            stacked_gen_write.append([0] * pad + gens)
            new_write_counts.append(write_after)
            evicted_values.append(evicted)

        new_values = torch.stack(stacked_values, dim=0)
        new_gen_write = torch.tensor(stacked_gen_write, dtype=torch.int64, device=device)
        new_writes = torch.tensor(new_write_counts, dtype=torch.int64, device=device)
        new_slots = MemorySlots(
            self._num_channels,
            capacity=capacity,
            slow_dim=dim,
            batch_size=self._batch_size,
            device=device,
            dtype=slots.dtype,
            recording_id=slots.recording_id,
            recent_capacity=self._recent_capacity,
            old_capacity=self._old_capacity,
            values=new_values,
            gen_write=new_gen_write,
            writes=new_writes,
        )

        zeros_rows = torch.zeros(rows, dtype=torch.int64, device=device)
        evicted_tensor = torch.tensor(evicted_values, dtype=torch.int64, device=device)
        evicted_out: Optional[torch.Tensor]
        if bool((evicted_tensor > 0).any()):
            evicted_out = evicted_tensor
        else:
            evicted_out = None
        candidate_width = self._old_capacity + 1
        result = StepResult(
            write_index=torch.where(active, new_gen_write[:, capacity - 1], zeros_rows),
            reader_order=new_gen_write,
            reader_slot_ids=new_slots.slot_id,
            keep_mask_row=new_gen_write > 0,
            evicted=evicted_out,
            h_set=new_gen_write[:, : self._old_capacity],
            r_set=new_gen_write[:, capacity - self._recent_capacity :],
            candidate_ids=torch.zeros((rows, candidate_width), dtype=torch.int64, device=device),
            candidate_gen_write=torch.zeros(
                (rows, candidate_width), dtype=torch.int64, device=device
            ),
            action_ids=torch.zeros(rows, dtype=torch.int64, device=device),
            decided=torch.zeros(rows, dtype=torch.bool, device=device),
        )
        self._record_evictions(evicted_out, write_index)
        self._slots = new_slots
        return result

    def _record_evictions(
        self, evicted: Optional[torch.Tensor], write_index: int
    ) -> None:
        """Stamp the eviction clock for the slots evicted by this write step.

        ``evict_step[row, gen_write - 1] = write_index`` for every row that evicted.  The
        clock is only needed by :meth:`build_keep_mask`, and it is written functionally (a
        clone is modified and swapped in), so a failed step can never leave a half-updated
        clock behind.

        Raises
        ------
        ValueError
            If an evicted ``gen_write`` is outside the tracked ``num_writes`` width.
        """
        if evicted is None:
            return
        mask = evicted > 0
        if not bool(mask.any()):
            return
        clock = self._evict_step.clone()
        rows = mask.nonzero(as_tuple=False).reshape(-1)
        gens = evicted.index_select(0, rows)
        if bool((gens > self._num_writes).any()):
            raise ValueError(
                f"被淘汰的 gen_write 超出 evict_step 宽度 num_writes={self._num_writes}："
                f"无法为 keep_mask 记账（构造时把 num_writes 设成窗口写次数）"
            )
        clock[rows, gens - 1] = write_index
        self._evict_step = clock

    # -- readers --------------------------------------------------------------------

    def reader_view(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reader triple of design §7 ``reader_view``, shared by streaming and training.

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
            ``(values [eb, capacity, slow_dim], length [eb], slot_ids [eb, capacity],
            ages [eb, capacity])``.  ``values`` is already compact and tail aligned, so the
            streaming reader ``memory_context.py:66`` can use ``values[:, -length:]``
            unchanged; ``slot_ids`` / ``ages`` are what a training-side mask builder needs.
            Every returned tensor is a clone: mutating a returned view cannot corrupt the
            arena (branch isolation, design §8 V8).
        """
        return (
            self._slots.values.clone(),
            self._slots.length.clone(),
            self._slots.slot_id.clone(),
            self._slots.age.clone(),
        )

    def slot_index(
        self, num_steps: int, write_every_n_steps: int = DEFAULT_WRITE_EVERY_N_STEPS
    ) -> torch.Tensor:
        """Analytic Slow scan position ``(t + 1) // n - 1``.

        Mirrors ``source/eeg_fm/model.py:72-75`` exactly and stays **channel independent**:
        it says which Slow row to gather, not which summaries the reader sees (contract §0
        conclusion 6).  Never feed strategy indices into it.

        Parameters
        ----------
        num_steps:
            ``S``, the number of chunks in the window (1200 for ``L=20``).
        write_every_n_steps:
            ``n``, the write period in chunks (4).

        Returns
        -------
        torch.Tensor
            ``int64 [S]`` on the manager device, ``-1`` for ``t < n - 1``.

        Raises
        ------
        ValueError
            If ``num_steps`` or ``write_every_n_steps`` is not positive.
        """
        num_steps = int(num_steps)
        period = int(write_every_n_steps)
        if num_steps < 0:
            raise ValueError(f"num_steps 必须 >= 0，收到 {num_steps}")
        if period < 1:
            raise ValueError(f"write_every_n_steps 必须 >= 1，收到 {period}")
        steps = torch.arange(num_steps, dtype=torch.int64, device=self._device)
        return (steps + 1) // period - 1

    def build_keep_mask(
        self, num_steps: int = 1200, write_every_n_steps: int = DEFAULT_WRITE_EVERY_N_STEPS
    ) -> torch.Tensor:
        """Training-side reader mask ``bool [eb, S, J]`` (design §7 construction contract).

        ``keep_mask[c, t, j]`` is ``True`` when summary ``j + 1`` (``gen_write``, 1-based) is
        inside the reader set of row ``c`` at chunk ``t``.  Construction (design §7)::

            slot_index[t] = (t + 1) // n - 1      # [S], channel independent
            k[t]          = slot_index[t] + 1     # writes visible at t
            j             = 1 .. J                # gen_write
            keep[., t, j] = (j <= k[t]) & ((evict_step[j] == 0) | (evict_step[j] > k[t]))

        Consequences: ``t in {0, 1, 2}`` are all ``False`` (``has_memory =
        (slot_index >= 0)`` at ``memory_context.py:47``), and for ``t >= 3`` the number of
        ``True`` entries per row is exactly ``min((t + 1) // 4, 8)`` — the reader cardinality
        is fixed by ``min(writes, capacity)``, not by the policy (design §0 conclusion 1).

        Rows are **independent**: every row carries its own ``evict_step`` line, because
        contract A allows different channels to hold different ``H`` sets and the mask lines
        up with the ``[B*C, S, D]`` rows of ``fast_states``.  Broadcasting ``evict_step`` as
        ``[eb, 1, J]`` against ``[1, S, 1]`` is deliberate: every channel row decides
        visibility and survival independently.

        The mask is a constant tensor: ``dtype == torch.bool``, ``requires_grad == False``,
        ``grad_fn is None`` (design §0 conclusion 6).  At ``B*C = 2`` it is
        ``2 * 1200 * 300 = 720000`` elements = 720000 B = 703.125 KiB.

        Because ``slot_index`` is channel independent, this construction is only valid when
        every row has consumed the analytic number of writes.  A row that lags (missing /
        padding channel) makes the analytic clock disagree with that row's history, so a
        ``ValueError`` is raised instead of silently returning a wrong mask.

        Parameters
        ----------
        num_steps:
            ``S``, chunk count of the window (1200).
        write_every_n_steps:
            ``n`` (4).

        Returns
        -------
        torch.Tensor
            ``bool [eb, S, S // n]``.

        Raises
        ------
        ValueError
            ``S // n < 1``; ``S // n`` above the tracked ``num_writes``; or any row whose
            ``writes`` differs from ``S // n`` ("missing channels do not support mask
            construction").
        """
        num_steps = int(num_steps)
        period = int(write_every_n_steps)
        if num_steps < 1:
            raise ValueError(f"num_steps 必须 >= 1，收到 {num_steps}")
        if period < 1:
            raise ValueError(f"write_every_n_steps 必须 >= 1，收到 {period}")
        total_summaries = num_steps // period
        if total_summaries < 1:
            raise ValueError(
                f"num_steps({num_steps}) // write_every_n_steps({period}) = 0：窗口内没有写步"
            )
        if total_summaries > self._num_writes:
            raise ValueError(
                f"num_steps//n = {total_summaries} 超过构造时登记的 num_writes="
                f"{self._num_writes}：evict_step 无法记录全部淘汰，请提高 num_writes"
            )
        writes = self._slots.writes
        lagging = (writes != total_summaries).nonzero(as_tuple=False).reshape(-1).tolist()
        if lagging:
            raise ValueError(
                f"行 {lagging} 的 writes 与解析写次数 {total_summaries} 不一致"
                f"（= num_steps // write_every_n_steps）：缺失通道 / padding 短窗不支持 "
                f"mask 构造，因为 slot_index 是通道无关的解析量（契约 §0 结论 6）；"
                f"请按短窗实际写次数截断 num_steps 后再构造"
            )

        slot_index = self.slot_index(num_steps, period)
        visible = slot_index + 1
        columns = torch.arange(1, total_summaries + 1, dtype=torch.int64, device=self._device)
        clock = self._evict_step[:, :total_summaries].unsqueeze(1)   # [eb, 1, J]
        alive = (clock == 0) | (clock > visible.view(1, num_steps, 1))
        in_range = columns.view(1, 1, total_summaries) <= visible.view(1, num_steps, 1)
        mask = in_range & alive
        expected = (self.num_rows, num_steps, total_summaries)
        if tuple(mask.shape) != expected:
            raise ValueError(f"keep_mask 形状 {tuple(mask.shape)} != 期望 {expected}")
        if mask.dtype is not torch.bool or mask.requires_grad or mask.grad_fn is not None:
            raise ValueError("keep_mask 必须是 bool 常量张量（requires_grad=False、grad_fn=None）")
        return mask

    # -- lifecycle -------------------------------------------------------------------

    def reset(self, recording_id: int = 0) -> None:
        """Clear every slot and the eviction clock, e.g. at a record boundary.

        After ``reset``: ``length == 0``, ``writes == 0``, no ``gen_write`` / ``slot_id``
        leftovers, ``R`` / ``H`` empty and ``evict_step`` all zero (design §8 V6: crossing a
        recording must not leak state, ``finetune/dataset.py:156-188`` groups windows by
        recording).  ``gen_write`` restarts from 1 on the next write.

        Parameters
        ----------
        recording_id:
            New record marker stored on the fresh arena.
        """
        self._slots = MemorySlots(
            self._num_channels,
            capacity=self._capacity,
            slow_dim=self._slow_dim,
            batch_size=self._batch_size,
            device=self._device,
            dtype=self._dtype,
            recording_id=int(recording_id),
            recent_capacity=self._recent_capacity,
            old_capacity=self._old_capacity,
        )
        self._evict_step = torch.zeros(
            (self._num_rows, self._num_writes), dtype=torch.int64, device=self._device
        )

    def snapshot(self) -> Dict[str, Union[torch.Tensor, int, str]]:
        """Serialisable state: plain ``dict`` of tensors, ints and strings.

        Deliberately a **plain dict**, not a dataclass: ``torch.save`` on a dict followed by
        ``torch.load(..., weights_only=True)`` works, while a custom class would need the
        class to be importable and unpickleable under the restricted loader.  Tensors are
        ``detach().clone()`` copies, so a snapshot neither shares storage with the live
        arena nor pins an autograd graph; the summaries are constants by contract
        (contract C1-0: a restored snapshot must not rebuild or alter summaries).

        Returns
        -------
        Dict[str, Union[torch.Tensor, int, str]]
            Keys: ``version``, ``recording_id``, ``num_channels``, ``batch_size``,
            ``capacity``, ``recent_capacity``, ``old_capacity``, ``slow_dim``,
            ``num_writes``, ``dtype`` (string), ``values``, ``gen_write``, ``slot_id``,
            ``gen_chunk``, ``writes``, ``channel``, ``evict_step``.
        """
        return {
            "version": SNAPSHOT_VERSION,
            "recording_id": int(self._slots.recording_id),
            "num_channels": int(self._num_channels),
            "batch_size": int(self._batch_size),
            "capacity": int(self._capacity),
            "recent_capacity": int(self._recent_capacity),
            "old_capacity": int(self._old_capacity),
            "slow_dim": int(self._slow_dim),
            "num_writes": int(self._num_writes),
            "dtype": str(self._dtype),
            "values": self._slots.values.detach().clone(),
            "gen_write": self._slots.gen_write.clone(),
            "slot_id": self._slots.slot_id.clone(),
            "gen_chunk": self._slots.gen_chunk.clone(),
            "writes": self._slots.writes.clone(),
            "channel": self._slots.channel.clone(),
            "evict_step": self._evict_step.clone(),
        }

    def restore(self, snapshot: Dict[str, Union[torch.Tensor, int, str]]) -> None:
        """Restore from a :meth:`snapshot` dictionary (in place, deep copy).

        The restored arena shares no storage with the snapshot: every tensor is copied again
        on the way in, so two managers restored from the same snapshot are independent
        (design §8 V7 / V8; contract §7.3(c)).

        Parameters
        ----------
        snapshot:
            Dictionary produced by :meth:`snapshot` (possibly after a
            ``torch.save``/``torch.load`` round trip).

        Raises
        ------
        ValueError
            Missing key, unknown ``version`` string, or a tensor whose shape / dtype does
            not match the declared geometry.
        """
        required = (
            "num_channels", "batch_size", "capacity", "recent_capacity", "old_capacity",
            "slow_dim", "num_writes", "values", "gen_write", "slot_id", "gen_chunk",
            "writes", "channel", "evict_step",
        )
        missing = [key for key in required if key not in snapshot]
        if missing:
            raise ValueError(f"snapshot 缺少字段 {missing}")
        version = snapshot.get("version")
        if version is not None and str(version) != SNAPSHOT_VERSION:
            raise ValueError(f"snapshot 版本 {version!r} 与本模块 {SNAPSHOT_VERSION!r} 不符")

        num_channels = int(snapshot["num_channels"])
        batch_size = int(snapshot["batch_size"])
        capacity = int(snapshot["capacity"])
        recent_capacity = int(snapshot["recent_capacity"])
        old_capacity = int(snapshot["old_capacity"])
        slow_dim = int(snapshot["slow_dim"])
        num_writes = int(snapshot["num_writes"])
        device = torch.device(self._device)
        dtype_name = snapshot.get("dtype")
        dtype = self._dtype
        if dtype_name is not None:
            key = str(dtype_name)
            if key not in _DTYPE_BY_NAME:
                raise ValueError(f"snapshot 里的 dtype {key!r} 不受支持")
            dtype = _DTYPE_BY_NAME[key]

        values = snapshot["values"]
        if not torch.is_tensor(values):
            raise ValueError("snapshot['values'] 必须是 tensor")
        values = values.detach().to(device=device, dtype=dtype).clone()
        expected_rows = num_channels * batch_size
        if tuple(values.shape) != (expected_rows, capacity, slow_dim):
            raise ValueError(
                f"snapshot values 形状 {tuple(values.shape)} != "
                f"{(expected_rows, capacity, slow_dim)}"
            )
        gen_write = _as_index_tensor(
            snapshot["gen_write"], (expected_rows, capacity), "gen_write", device
        ).clone()
        slot_id = _as_index_tensor(
            snapshot["slot_id"], (expected_rows, capacity), "slot_id", device
        ).clone()
        gen_chunk = _as_index_tensor(
            snapshot["gen_chunk"], (expected_rows, capacity), "gen_chunk", device
        ).clone()
        writes = _as_index_tensor(snapshot["writes"], (expected_rows,), "writes", device).clone()
        evict_step = _as_index_tensor(
            snapshot["evict_step"], (expected_rows, num_writes), "evict_step", device
        ).clone()

        self._num_channels = num_channels
        self._batch_size = batch_size
        self._num_rows = expected_rows
        self._capacity = capacity
        self._recent_capacity = recent_capacity
        self._old_capacity = old_capacity
        self._slow_dim = slow_dim
        self._dtype = dtype
        self._device = device
        self._num_writes = num_writes
        self._slots = MemorySlots(
            num_channels,
            capacity=capacity,
            slow_dim=slow_dim,
            batch_size=batch_size,
            device=device,
            dtype=dtype,
            recording_id=int(snapshot.get("recording_id", 0)),
            recent_capacity=recent_capacity,
            old_capacity=old_capacity,
            values=values,
            gen_write=gen_write,
            slot_id=slot_id,
            gen_chunk=gen_chunk,
            writes=writes,
        )
        self._evict_step = evict_step

    def clone(self) -> "MemoryManager":
        """Deep, independent copy (design §8 V7 / V8 branch isolation).

        Implemented as :meth:`snapshot` + :meth:`restore`, so no tensor is shared with the
        original — mutating one branch can never change the other.

        Returns
        -------
        MemoryManager
            A manager with identical configuration and bitwise identical state.
        """
        twin = MemoryManager(
            self._num_channels,
            capacity=self._capacity,
            recent_capacity=self._recent_capacity,
            old_capacity=self._old_capacity,
            slow_dim=self._slow_dim,
            batch_size=self._batch_size,
            device=self._device,
            dtype=self._dtype,
            num_writes=self._num_writes,
            recording_id=int(self._slots.recording_id),
        )
        twin.restore(self.snapshot())
        return twin

    # -- validation -----------------------------------------------------------------

    def validate(self) -> List[str]:
        """Check invariants I1-I5 on the current arena.

        Checked (design §1 table):

        * **I1** — ``R`` is exactly the most recent ``min(length, recent_capacity)``
          summaries: their ``gen_write`` are ``writes, writes - 1, ...``.
        * **I2** — occupied slots are contiguous at the tail and
          ``count(valid) == min(writes, capacity) == length``.
        * **I3** — the ``H`` slab and the ``R`` slab are disjoint (position-derived) and no
          ``gen_write`` repeats inside a row.
        * **I4** — per row ``slot_id == channel * SLOT_ID_STRIDE + gen_write``,
          ``gen_write`` strictly increases along the positions, and ``slot_id`` is unique
          inside the row.  (Uniqueness is per row: with ``B > 1`` two batch items of the same
          channel share ``slot_id`` values by design, because they are different records.)
        * **I5** — no residual ``c`` / ``candidate`` field survives a step; the candidate
          sequence only exists inside :func:`apply_step`'s return value.
        * Derived fields — ``age == writes - gen_write``, ``gen_chunk == 4 * gen_write - 1``,
          empty slots have ``age / slot_id / gen_chunk == 0``.

        ``N_slow == N_write`` from contract §5.1 is **not** checkable here: the manager never
        runs the Slow backbone (design §7 ``validate`` mentions it; the counting point is
        ``source/eeg_fm/streaming.py:72``).

        Returns
        -------
        List[str]
            Human-readable violations, empty when the arena is consistent.
        """
        problems: List[str] = []
        slots = self._slots
        capacity = slots.capacity
        recent = slots.recent_capacity
        old_capacity = slots.old_capacity

        if tuple(slots.values.shape) != (self._num_rows, capacity, self._slow_dim):
            problems.append(
                f"values 形状 {tuple(slots.values.shape)} != "
                f"{(self._num_rows, capacity, self._slow_dim)}"
            )
        for name in ("gen_write", "slot_id", "gen_chunk", "age", "length", "writes", "channel"):
            tensor = getattr(slots, name)
            if tensor.dtype != torch.int64:
                problems.append(f"{name}.dtype = {tensor.dtype} != torch.int64")
        for attribute in ("c", "candidate", "candidates", "is_candidate"):
            if hasattr(slots, attribute):
                problems.append(
                    f"I5 违反：槽结构残留字段 {attribute!r}；c 只在一次 apply 内存在（设计 §1）"
                )

        gen_write = slots.gen_write.tolist()
        slot_id = slots.slot_id.tolist()
        gen_chunk = slots.gen_chunk.tolist()
        age = slots.age.tolist()
        writes = slots.writes.tolist()
        length = slots.length.tolist()
        channel = slots.channel.tolist()

        for row in range(self._num_rows):
            row_gen = gen_write[row]
            row_slot = slot_id[row]
            occupied = [index for index, value in enumerate(row_gen) if value > 0]
            expected_occupied = list(range(capacity - len(occupied), capacity))
            if occupied != expected_occupied:
                problems.append(
                    f"I2 行 {row}: valid 槽位 {occupied} 不连续靠尾（期望 {expected_occupied}）"
                )
            if len(occupied) != min(writes[row], capacity):
                problems.append(
                    f"I2 行 {row}: count(valid)={len(occupied)} != "
                    f"min(writes={writes[row]}, capacity={capacity})"
                )
            if length[row] != min(writes[row], capacity):
                problems.append(
                    f"I2 行 {row}: length={length[row]} != min(writes={writes[row]}, "
                    f"capacity={capacity})"
                )
            for position in range(capacity - 1):
                if row_gen[position] > row_gen[position + 1]:
                    problems.append(
                        f"I4 行 {row}: gen_write 未随位置递增 {row_gen}（位置与身份必须解耦但保序）"
                    )
                    break

            occupied_gen = [value for value in row_gen if value > 0]
            if len(set(occupied_gen)) != len(occupied_gen):
                problems.append(f"I4 行 {row}: gen_write 重复 {occupied_gen}")
            if any(
                current <= previous
                for previous, current in zip(occupied_gen, occupied_gen[1:])
            ):
                problems.append(
                    f"I4 行 {row}: 有效槽的 gen_write 未严格递增 {occupied_gen}"
                )

            recent_count = min(len(occupied_gen), recent)
            if recent_count:
                expected_recent = list(
                    range(writes[row] - recent_count + 1, writes[row] + 1)
                )
                if occupied_gen[-recent_count:] != expected_recent:
                    problems.append(
                        f"I1 行 {row}: R={occupied_gen[-recent_count:]} 不等于最近 "
                        f"{recent_count} 条 {expected_recent}"
                    )
            old_positions = [
                position for position in occupied if position < capacity - recent
            ]
            recent_positions = [
                position for position in occupied if position >= capacity - recent
            ]
            if set(old_positions) & set(recent_positions):
                problems.append(f"I3 行 {row}: H 槽位与 R 槽位相交")
            if len(old_positions) > old_capacity:
                problems.append(
                    f"H 行 {row}: |H|={len(old_positions)} > old_capacity={old_capacity}"
                )
            if len(recent_positions) > recent:
                problems.append(f"R 行 {row}: |R|={len(recent_positions)} > recent_capacity={recent}")

            if channel[row] != row % self._num_channels:
                problems.append(
                    f"channel 行 {row}: {channel[row]} != row % C = {row % self._num_channels}"
                )

            seen_ids = set()
            for position in range(capacity):
                value = row_gen[position]
                if value == 0:
                    if age[row][position] != 0:
                        problems.append(f"age 行 {row} 槽 {position}: 空槽 age != 0")
                    if row_slot[position] != 0:
                        problems.append(f"slot_id 行 {row} 槽 {position}: 空槽 != 0")
                    if gen_chunk[row][position] != 0:
                        problems.append(f"gen_chunk 行 {row} 槽 {position}: 空槽 != 0")
                    continue
                expected_slot = channel[row] * SLOT_ID_STRIDE + value
                if row_slot[position] != expected_slot:
                    problems.append(
                        f"I4 行 {row} 槽 {position}: slot_id={row_slot[position]} != "
                        f"channel*STRIDE+gen_write={expected_slot}"
                    )
                if row_slot[position] in seen_ids:
                    problems.append(f"I4 行 {row}: slot_id {row_slot[position]} 行内重复")
                seen_ids.add(row_slot[position])
                if age[row][position] != writes[row] - value:
                    problems.append(
                        f"age 行 {row} 槽 {position}: {age[row][position]} != "
                        f"writes({writes[row]}) - gen_write({value})"
                    )
                expected_chunk = value * DEFAULT_WRITE_EVERY_N_STEPS - 1
                if gen_chunk[row][position] != expected_chunk:
                    problems.append(
                        f"gen_chunk 行 {row} 槽 {position}: {gen_chunk[row][position]} != "
                        f"4*gen_write-1 = {expected_chunk}"
                    )
        return problems


__all__ = [
    "DEFAULT_CAPACITY",
    "DEFAULT_OLD_CAPACITY",
    "DEFAULT_RECENT_CAPACITY",
    "DEFAULT_WRITE_EVERY_N_STEPS",
    "MemoryManager",
    "MemorySlots",
    "RunMode",
    "SLOT_ID_STRIDE",
    "SNAPSHOT_VERSION",
    "StepResult",
    "apply_step",
    "keep_mask_from_slot_index",
]
