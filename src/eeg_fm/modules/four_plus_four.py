"""Causal R4/H4 retention for the window reader and the streaming reader."""

import torch

from eeg_fm.modules.memory_manager import DEFAULT_WRITE_EVERY_N_STEPS, MemorySlots, apply_step


class FourPlusFour:
    """A fixed eviction schedule. An unspecified write always evicts the oldest slot."""

    def __init__(self, actions=None):
        self.actions = dict(actions or {})
        for write, action in self.actions.items():
            if type(write) is not int or write < 1 or type(action) is not int or action < 0:
                raise ValueError("Expected positive write ordinals and nonnegative action IDs")

    @classmethod
    def from_config(cls, config):
        if config.memory_retention == "fifo":
            return None
        return cls(config.retention_actions)

    def empty(self, config, batch, channels, device, dtype):
        if config.memory_bank_size != 8 or config.write_every_n_steps != DEFAULT_WRITE_EVERY_N_STEPS:
            raise ValueError("R4/H4 requires eight slots and a four-chunk write period")
        if any(action > 4 * channels for action in self.actions.values()):
            raise ValueError("The scheduled eviction addresses an unknown channel")
        return MemorySlots(batch_size=batch, num_channels=channels, slow_dim=config.slow_dim,
                           device=device, dtype=dtype)

    def advance(self, slots, write, summary, available):
        # Global action zero is FIFO. A positive ID picks one channel and one of
        # four alternative eviction positions. apply_step checks occupancy/availability.
        code = self.actions.get(write, 0)
        positions = torch.zeros_like(slots.channel)
        if code:
            channel, position = divmod(code - 1, 4)
            positions = (slots.channel == channel).long() * (position + 1)
        updated, _ = apply_step(slots, write, summary, positions, available)
        return updated

    @torch.no_grad()
    def sequence_mask(self, config, tokens, slot_index, batch, channels, available):
        # Only the discrete read set is detached. The reader projects the original
        # graph-carrying Writer tokens. Static missing channels keep empty arenas.
        rows, writes, _ = tokens.shape
        slots = self.empty(config, batch, channels, tokens.device, tokens.dtype)
        orders = []
        for write, summary in enumerate(tokens.unbind(1), start=1):
            slots = self.advance(slots, write, summary, available)
            orders.append(slots.gen_write)
        # Column zero absorbs left-padding IDs. Row zero represents pre-write chunks.
        visible = torch.zeros(rows, writes + 1, writes + 1, device=tokens.device, dtype=torch.bool)
        if orders:
            visible[:, 1:].scatter_(2, torch.stack(orders, dim=1), True)
        return visible[:, :, 1:].index_select(1, slot_index + 1)
