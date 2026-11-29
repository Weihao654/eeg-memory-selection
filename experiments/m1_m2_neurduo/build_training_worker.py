"""Materialize the isolated M1-2 worker from the verified ND-055 source."""

import hashlib
import sys
from pathlib import Path


BASE_SHA256 = "d63a07c7e803ee96f29e2a6bf042b073adaae76bbe06b8ae50c7801875207132"


def render(original):
    if hashlib.sha256(original).hexdigest() != BASE_SHA256:
        raise ValueError("Unexpected ND-055 worker identity")
    source = original.decode("utf-8").replace("\r\n", "\n")
    old = "    logits=model(x,mask);counts['train_forward']+=1;assert bool(torch.isfinite(logits).all())"
    new = "    loss, components=training_loss(model,trainer.criterion,x,y,mask,data);counts['train_forward']+=1"
    # Replay and regular training use the same objective. Validation still calls SeqModel.forward.
    edits = [
        (" from eeg_fm.finetune.trainer import Trainer",
         " from eeg_fm.finetune.trainer import Trainer\n"
         " from training_objective import training_loss"),
        (" trainer=Trainer(params,", """ model.attach_forecast_auxiliary()
 calibration_path=reference_root/'m1-calibration.json'
 if sha(calibration_path)!=CFG['m1_calibration_sha256']:
  raise RuntimeError('M1-2 calibration SHA256 mismatch')
 calibration=load(calibration_path)
 if calibration['shared_parameter_sha256']!=handoff['initial_parameter_sha256']:
  raise RuntimeError('M1-2 calibration initialization mismatch')
 model.forecast_auxiliary.set_calibration(calibration['target_mean'],calibration['target_std'],calibration['weight'])
 trainer=Trainer(params,"""),
        ("  model.load_state_dict(restored['model'],strict=True);",
         "  if restored['config']['m1_calibration_sha256']!=CFG['m1_calibration_sha256']:\n"
         "   raise RuntimeError('M1-2 resume calibration mismatch')\n"
         "  model.load_state_dict(restored['model'],strict=True);"),
        ("'context.out.weight']\n", "'context.out.weight','forecast_auxiliary.out.weight']\n"),
        (" " + old, " " + new),
        (old, new),
        ("loss=trainer.criterion(logits.reshape(-1,5),y.reshape(-1));assert bool(torch.isfinite(loss));(loss*micro_weight(n,denom)).backward();",
         "assert bool(torch.isfinite(loss));(loss*micro_weight(n,denom)).backward();"),
        (";del data,x,y,mask,logits,loss", ";del data,x,y,mask,loss"),
    ]
    for i, (before, after) in enumerate(edits):
        # A first replacement removes the indented replay line from the next match.
        expected = 2 if i in (6, 7) else 1
        if source.count(before) != expected:
            raise ValueError(f"Worker integration anchor {i} changed")
        source = source.replace(before, after)
    compile(source, "worker.py", "exec")
    return source.encode("utf-8")


if __name__ == "__main__":
    base, worker = map(Path, sys.argv[1:])
    result = render(base.read_bytes())
    with worker.open("xb") as output:
        output.write(result)
    print(hashlib.sha256(result).hexdigest())
