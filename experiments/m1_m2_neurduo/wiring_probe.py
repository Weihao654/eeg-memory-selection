"""A single frozen train window through SeqModel and StreamRunner with zero optimizer steps."""

import time
from dataclasses import replace
from unittest.mock import patch


def require(ok, explanation):
    if not ok:
        raise RuntimeError(explanation)


def expected_ids(torch, scripted):
    # Independent list oracle. IDs are one-based; zero means a left-padding slot.
    arena = [[], []]
    orders = []
    for t in range(1200):
        if (t+1) % 4 == 0:
            k = (t+1) // 4
            for channel, row in enumerate(arena):
                if len(row) == 8:
                    row.pop(4 if scripted and channel == 0 and k == 9 else 0)
                row.append(k)
        orders.append([[0]*(8-len(row)) + row for row in arena])
    return torch.tensor(orders).transpose(0,1)


def window_pass(torch, model, x, policy, orders):
    bb = model.base.backbone
    bb.memory_policy = policy
    model.train().requires_grad_(True)
    model.zero_grad(set_to_none=True)
    torch.manual_seed(0)
    captures = {}
    slow = bb.slow_backbone.forward_sequence
    reader = bb.memory_context.forward_sequence

    def observe_slow(tokens):
        require("writer" not in captures and tokens.shape == (2,300,192), "one Slow scan of 300 new summaries")
        captures["writer"] = tokens.detach().cpu()
        captures["pointer"] = tokens.data_ptr()
        return slow(tokens)

    def observe_reader(fast, tokens, slot, capacity, keep_mask=None):
        require(captures["pointer"] == tokens.data_ptr(), "different Writer tensors for Slow and reader")
        ref = torch.zeros(2,1200,301, dtype=torch.bool)
        ref.scatter_(2, orders, True)
        if policy is None:
            ids = torch.arange(300, device=slot.device)
            visible = ((ids <= slot[:,None]) & (ids > slot[:,None]-capacity)).expand(2,-1,-1)
        else:
            require(keep_mask is not None and not keep_mask.requires_grad, "missing discrete mask")
            visible = keep_mask
        require(torch.equal(visible.cpu(), ref[:,:,1:]), "sequence read sets disagree with chronology")
        result = reader(fast, tokens, slot, capacity, keep_mask)
        captures["context"] = result.detach().cpu()
        return result

    def observe_readout(_module, _args, output):
        captures["fused"] = output.detach().cpu()

    with patch.object(bb.slow_backbone, "forward_sequence", observe_slow), \
         patch.object(bb.memory_context, "forward_sequence", observe_reader), \
         bb.readout.register_forward_hook(observe_readout):
        logits = model(x, valid_mask=torch.ones(1,20,device=x.device,dtype=torch.bool))
        require(logits.shape == (1,20,5), "SeqModel logits geometry")
        # A fixed scalar objective tests end-to-end differentiation without opening labels.
        target = torch.linspace(-1, 1, logits.numel(), device=x.device).reshape_as(logits)
        loss = (logits - target).square().mean()
        require(bool(loss.isfinite()), "nonfinite diagnostic objective")
        loss.backward()
    grads = {n:p.grad.detach().cpu() for n,p in model.named_parameters() if p.grad is not None}
    require(all(torch.isfinite(g).all() for g in grads.values()), "nonfinite gradients")
    for name in ("memory_writer", "slow_backbone", "memory_context", "fast_backbone", "classifier.proj", "context.out"):
        require(any(name in n and g.abs().max() > 0 for n,g in grads.items()), "no gradient at " + name)
    captures.update(logits=logits.detach().cpu(), loss=loss.item(), grads=grads)
    model.zero_grad(set_to_none=True)
    return captures


def stream_pass(torch, model, chunks, policy, orders, fused):
    from eeg_fm.modules.memory_manager import SLOT_ID_STRIDE
    from eeg_fm.streaming import StreamRunner
    bb = model.eval().base.backbone
    bb.memory_policy = policy
    st = StreamRunner(bb, model.base._metadata(1, chunks.device), 2, device=chunks.device)
    outputs = []
    summaries = []
    slow_step = bb.slow_backbone.forward_step
    writer = bb.memory_writer
    written = []

    def note_writer(_module, _args, output):
        written.append(output)

    def note_slow(token, state):
        require(len(written) == 1 and written.pop() is token, "Slow must consume each fresh Writer result once")
        summaries.append(token.detach().clone())
        return slow_step(token, state)

    with writer.register_forward_hook(note_writer), patch.object(bb.slow_backbone, "forward_step", note_slow):
        for t in range(chunks.shape[1]):
            outputs.append(st.step(chunks[:,t]))
            ids = orders[:,t]
            if policy is not None:
                actual = st.bank.gen_write.cpu()
                require(torch.equal(actual, ids), "per-chunk streaming read set")
                valid = ids > 0
                ch = torch.arange(2)[:,None].expand_as(ids)
                require(torch.equal(st.bank.slot_id.cpu()[valid], (ch*SLOT_ID_STRIDE+ids)[valid]), "slot identity")
                require(torch.equal(st.bank.gen_chunk.cpu()[valid], (4*ids-1)[valid]), "birth timestamp")
                require(torch.equal(st.bank.age.cpu()[valid], ((t+1)//4-ids)[valid]), "retained age")
                require(torch.equal(st.bank.length.cpu(), valid.sum(-1)), "per-channel occupancy")
            if summaries:
                raw = torch.stack(summaries, 1)
                row, pos = (ids > 0).nonzero(as_tuple=True)
                ref = raw[row,ids[row,pos]-1]
                require(torch.equal(st.bank.values[row,pos], ref), "a retained raw Writer summary changed")
    require(not written and len(summaries) == chunks.shape[1]//4, "stream Slow write count")
    output = torch.stack(outputs,1).cpu()
    delta = (output - fused[:,:output.size(1)]).abs()
    rel = (delta.max() / fused[:,:output.size(1)].abs().max()).item()
    require(rel < 1e-4, f"stream vs full scan relative max {rel} >= 1e-4")
    persistent = st.state_bytes()
    st.reset()
    require(st.t == 0 and st.slow_out is None and not st.bank.values.any(), "record reset retained history")
    for block in (*st.fast_state.layer_states, *st.slow_state.layer_states):
        require(not block.conv_state.any() and not block.ssm_state.any(), "record reset retained Mamba state")
    if policy is not None:
        require(not st.bank.gen_write.any() and not st.bank.length.any(), "record reset retained IDs")
    require(not st.queue.values.any(), "record reset retained Writer queue")
    return output, torch.stack(summaries,1).cpu(), dict(chunks=output.size(1), slow_writes=len(summaries),
              relative_max=rel, max_abs=delta.max().item(), state_bytes=persistent, reset=True)


def run(core, torch, np, model, data, window, record):
    from eeg_fm.modules.four_plus_four import FourPlusFour
    store = core.SegStore(str(data))
    rec, start = window["recording"], window["cache_row_start"]
    meta = store.meta(rec)
    require(window["side"] == "train" and window["n_valid"] == 20 and window["pad"] == 0
            and not window["cross_gap"], "frozen full train window")
    require(meta["epoch_idx"][start:start+20].tolist() == window["orig_epoch_idx"]
            and meta["contiguous_run"][start:start+20].tolist() == window["run_ids"]
            and not np.any(meta["gap_before_seconds"][start+1:start+20]), "live chronology")
    units = store.load_units(rec, start, 20)
    require(units.shape == (20,2,7680) and np.isfinite(units).all(), "actual waveform geometry")
    x = torch.as_tensor(units, device="cuda")[None,:]
    # Use the same normalization on CUDA as tokens_continuous. One 30 s stream
    # prefix covers cold start, the ninth write, and the later eviction of saved history.
    chunks = core._normalize_units(torch, model.base, x[0,:1]).unsqueeze(0)
    reference = None
    result = {}
    for name, mode, actions in (("fifo8","fifo",()), ("r4h4_fifo","r4h4",()), ("r4h4_script","r4h4",((9,4),))):
        cfg = replace(model.base.backbone.config, memory_retention=mode, retention_actions=actions)
        policy = FourPlusFour.from_config(cfg)
        start_time = time.monotonic()
        orders = expected_ids(torch, name == "r4h4_script")
        seq = window_pass(torch, model, x, policy, orders)
        record("sequence_complete", dict(mode=name, loss=seq["loss"], gradient_tensors=len(seq["grads"]),
                                        sequence_chunks=1200, slow_scan_calls=1, new_summaries=300))
        stream, raw_stream, metrics = stream_pass(torch, model, chunks, policy, orders, seq["fused"])
        metrics.update(sequence_chunks=1200, new_summaries=300, slow_scan_calls=1,
                       loss=seq["loss"], gradient_tensors=len(seq["grads"]), write9_readset=orders[:,35].tolist())
        if reference is None:
            reference = seq, stream, raw_stream
        else:
            base, base_stream, base_raw = reference
            require(torch.equal(base["writer"], seq["writer"]) and torch.equal(base_raw, raw_stream),
                    "retention action changed the sequence sent to Slow")
            require(base["grads"].keys() == seq["grads"].keys(), "gradient coverage changed")
            if name == "r4h4_fifo":
                for key in ("context","fused","logits"):
                    require(torch.equal(base[key],seq[key]), key + " FIFO bitwise equality")
                require(base["loss"] == seq["loss"] and torch.equal(base_stream,stream), "FIFO loss or stream")
                worst = 0.
                for key, a in base["grads"].items():
                    b = seq["grads"][key]
                    torch.testing.assert_close(a,b,atol=2e-5,rtol=1e-3,msg="FIFO gradient " + key)
                    worst = max(worst, (a-b).abs().max().item())
                metrics.update(fifo_output_bitwise=True, fifo_stream_bitwise=True, max_gradient_difference=worst)
            else:
                require(torch.equal(base["context"][:,:35], seq["context"][:,:35])
                        and torch.equal(base_stream[:,:35],stream[:,:35]), "effect before write 9")
                for key in ("context","fused","logits"):
                    diff = (base[key]-seq[key]).abs().max().item()
                    require(diff > 0, "script failed to change " + key)
                    metrics[key+"_max_change"] = diff
                require((base_stream-stream).abs().max() > 0, "script failed to change streaming output")
        metrics["elapsed_seconds"] = round(time.monotonic()-start_time,3)
        record("mode_complete", dict(mode=name, **metrics))
        result[name] = metrics
    return result
