"""Full-epoch extension of ND035: unchanged model/update, weighted bounded loop."""
from support import *
import time,sys,random,shutil,traceback,subprocess
T0=time.monotonic();SCOPE=float(os.environ['ND036_START_MONO']);HARD_MONO=float(os.environ['ND036_DEADLINE_MONO']);HARD_WALL=float(os.environ['ND036_DEADLINE_WALL'])
CFG=load(R/'config.json');SOFT_RESERVE=CFG['save_reserve_seconds']
phase='imports';epoch=0;cursor=0;global_step=0;actual_steps=0;best=None;chain=[];history=[];order=[];order_rng=None;trainer=None;torch=None;model=None
in_group=False;step_pending=False;val_cursor=0;pred=None;counts=dict(train_forward=0,train_backward=0,val_forward=0,val_attempts=0,test_calls=0)
epoch_accum=dict(valid=0,pad=0,loss_sum=0.,train_load_seconds=0.);checkpoint_seconds=0.;status='RUNNING';exitcode=1;forecast_alert=False
def remaining():return min(HARD_MONO-time.monotonic(),HARD_WALL-time.time())
def guard():
 if remaining()<=SOFT_RESERVE:raise BudgetStop('Saving reserve before original30h deadline')
 if (R/'STOP').exists():raise BudgetStop('Explicit STOP file; no automatic resume')
class BudgetStop(Exception):pass
def event(kind,**kw):
 row=dict(time=now(),kind=kind,epoch=epoch,global_step=global_step,elapsed_scope=time.monotonic()-SCOPE,**kw)
 with (L/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
 if kind!='UPDATE':print(json.dumps(row,ensure_ascii=False),flush=True)
def progress():
 save(R/'progress.json',dict(time=now(),status=status,phase=phase,epoch=epoch,committed_cursor=cursor,global_step=global_step,actual_optimizer_steps=actual_steps,
  in_accumulation=in_group,optimizer_pending=step_pending,val_cursor=val_cursor,completed_epochs=len(history),best=best,counts=counts,remaining_seconds=remaining(),
  elapsed_scope_seconds=time.monotonic()-SCOPE,deadline_epoch=HARD_WALL))
def notify(kind,**kw):
 with (R/'notifications.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(dict(time=now(),kind=kind,**kw),ensure_ascii=False,allow_nan=False)+'\n')
def snapshot(label='GROUP_BOUNDARY',gradients=False):
 return dict(identity='SLEEPEDF_RANDOM_SMALL_FOLD0_RECORDING_BRIDGE',config=CFG,model=model.state_dict(),optimizer=trainer.optimizer.state_dict(),scheduler=trainer.scheduler.state_dict(),
  epoch=epoch,phase=phase,committed_cursor=cursor,global_step=global_step,actual_optimizer_steps=actual_steps,epoch_order=order,epoch_accumulators=epoch_accum,
  rng_python=random.getstate(),rng_numpy=np.random.get_state(),rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all(),shuffle_rng=order_rng.get_state(),
  best=best,selection_chain=chain,completed_epoch_history=history,val_cursor=val_cursor,validation_status='COMPLETE' if phase=='epoch_complete' else 'PARTIAL' if phase=='validation' else 'NOT_STARTED',
  validation_prediction_file=f'val-e{epoch:02d}.npz' if phase=='epoch_complete' else f'partial-val-e{epoch:02d}.npz' if phase=='validation' else None,
  counts=counts,accumulation_in_progress=in_group,optimizer_commit_unknown=step_pending,state_label=label,automatic_resume_authorized=False,
  partial_gradients={n:p.grad for n,p in model.named_parameters() if p.grad is not None} if gradients else None)
def checkpoint(improved=False,label='GROUP_BOUNDARY'):
 global checkpoint_seconds
 start=time.monotonic()
 if remaining()<5:raise BudgetStop('Insufficient original deadline to start checkpoint')
 if shutil.disk_usage(ROOT).free<256*1024**2:raise OSError('Insufficient space for checkpoint atomic temp')
 assert not in_group and not step_pending
 publish(R/'latest.pt',lambda tmp:torch.save(snapshot(label),tmp));digest=sha(R/'latest.pt')
 side=dict(time=now(),file='latest.pt',sha256=digest,bytes=(R/'latest.pt').stat().st_size,epoch=epoch,phase=phase,cursor=cursor,global_step=global_step,best=best,
  validation_status='COMPLETE' if phase=='epoch_complete' else 'PARTIAL' if phase=='validation' else 'NOT_STARTED',state_label=label,not_restore_replayed=True)
 save(R/'latest.json',side)
 if improved:
  publish(R/'best.pt',lambda tmp:shutil.copyfile(R/'latest.pt',tmp));save(R/'best.json',dict(side,file='best.pt',selection_metric='val_kappa',tie='earlier_epoch'))
 checkpoint_seconds+=time.monotonic()-start
def save_partial_predictions():
 if pred is not None:np.savez(R/f'partial-val-e{epoch:02d}.npz',**pred)
try:
 import numpy as np,scipy,torch
 from types import SimpleNamespace
 from sklearn.metrics import confusion_matrix,precision_recall_fscore_support,f1_score,cohen_kappa_score
 sys.path.insert(0,str(E));from math_contract import micro_weight
 sys.path.insert(0,str(E));from data_loader import NativeWindowLoader
 sys.path.insert(0,str(ROOT/'src'))
 from eeg_fm.finetune.net_eegfm import Model,load_model_config
 from eeg_fm.finetune.net_seq import SeqModel
 from eeg_fm.finetune.trainer import Trainer
 def no_load(*a,**kw):raise RuntimeError('This is a fresh random run: checkpoint loading forbidden')
 torch.load=no_load
 torch.set_num_threads(2);random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
 torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest')
 torch.cuda.init();torch.cuda.reset_peak_memory_stats();guard()
 save(R/'worker-start.json',dict(time=now(),pid=os.getpid(),ppid=os.getppid(),boot_id=pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
  start_ticks=pathlib.Path('/proc/self/stat').read_text().split()[21],scope_start_monotonic=SCOPE,deadline_epoch=HARD_WALL,deadline_local=datetime.datetime.fromtimestamp(HARD_WALL,datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
  initialization='FRESH RANDOM seed0; checkpoint loads0'))
 save(R/'environment.json',dict(time=now(),python=sys.version,executable=sys.executable,torch=torch.__version__,numpy=np.__version__,scipy=scipy.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
  gpu=torch.cuda.get_device_name(0),device_properties=str(torch.cuda.get_device_properties(0)),memory_free_total=torch.cuda.mem_get_info(),deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
  cudnn_deterministic=True,TF32=False,AMP=False,threads=torch.get_num_threads(),bitwise_determinism_guaranteed=False))
 train=NativeWindowLoader(window_policy='recording-bridge',fold=0,split='train');val=NativeWindowLoader(window_policy='recording-bridge',fold=0,split='val')
 train_ids=sorted(train.allowed);val_ids=sorted(val.allowed);assert len(train_ids)==6947 and len(val_ids)==778 and not set(train_ids)&set(val_ids)
 save(R/'source-reference.json',dict(index_file=train.index_path.name,index_sha256=sha(train.index_path),fold_references_file=train.references_path.name,train_ids=train_ids,val_ids=val_ids,
  note='window record/subject/night/cache_row/orig_epoch_idx/onset/run_ids/gaps/cross_gap fixed by indexed metadata; each epoch order maps here',test_loader_instantiated=False))
 save(R/'val-source-map.json',[val.windows[i] for i in val_ids])
 order_rng=np.random.RandomState(0)
 class LengthOnly:
  def __len__(self):return 6947
 class ForbiddenEvaluator:
  def get_metrics_for_seq2seq(self,*a,**kw):raise RuntimeError('No unbounded official evaluator/test entry')
 params=SimpleNamespace(channels=['Fpz','Pz'],seg_sec=30,context_len=20,model_config=load_model_config(pretrain_config=str(ROOT/'configs/neurduo_small.json')),
  cont_normalize='window',use_pretrained_weights=False,foundation_dir='',num_of_classes=5,dropout=.1,readout_budget=12000,dataset='sleepedf',task='seq2seq',ckpt_path=None,resume=False,
  label_smoothing=.1,batch_size=160,lr=1e-4,weight_decay=.05,grad_accum=8,epochs=20,warmup_epochs=3,clip_value=1.)
 model=SeqModel(Model(params),params);trainer=Trainer(params,{'train':LengthOnly(),'val':None,'test':None},model);trainer.val_eval=ForbiddenEvaluator();trainer.test_eval=ForbiddenEvaluator()
 assert trainer.scheduler.state_dict()['_milestones']==[2607]
 named=dict(model.named_parameters());sentinels=[next(n for n,p in named.items() if 'signal_patch_encoder' in n and p.ndim>1),'context.out.weight']
 def step_hook(*a):
  global actual_steps
  actual_steps+=1
 trainer.optimizer.register_step_post_hook(step_hook)
 init_seconds=time.monotonic()-T0;save(R/'model-identity.json',dict(parameters=sum(p.numel() for p in model.parameters()),sentinels=sentinels,gradient_checkpointing=model.base.cfg.use_gradient_checkpointing,init_seconds=init_seconds,
  optimizer_defaults=trainer.optimizer.defaults,initial_scheduler=trainer.scheduler.state_dict(),pretrained=False,checkpoint_loads=0))
 phase='ready';progress();event('REAL_START_CONFIRMED',deadline_epoch=HARD_WALL,parameters=sum(p.numel() for p in model.parameters()));notify('REAL_START_CONFIRMED',owner='owner.json',progress='progress.json',deadline_epoch=HARD_WALL)
 trainer.optimizer.zero_grad()
 for epoch in range(1,21):
  guard();epoch_start=time.monotonic();phase='train';cursor=0;val_cursor=0;pred=None
  order=order_rng.permutation(train_ids).tolist();np.save(R/f'order-e{epoch:02d}.npy',np.asarray(order,np.int64));assert len(set(order))==6947
  epoch_accum=dict(valid=0,pad=0,loss_sum=0.,train_load_seconds=0.);model.train();torch.cuda.synchronize();train_start=time.monotonic();epoch_step_start=global_step;train_gap=0
  while cursor<len(order):
   guard();ids=order[cursor:cursor+8];ns=[train.windows[i]['n_valid'] for i in ids];denom=sum(ns);assert denom>0
   in_group=True;group_start=time.monotonic();group_loss=0.;used_lr=[g['lr'] for g in trainer.optimizer.param_groups]
   for wid,n in zip(ids,ns):
    t=time.monotonic();data=train.batch([wid]);epoch_accum['train_load_seconds']+=time.monotonic()-t
    assert data['X'].shape==(1,20,2,7680) and np.isfinite(data['X']).all() and int(data['mask'].sum())==n
    assert np.array_equal(data['mask'],data['y']!=-100) and not np.any(data['X'][~data['mask']])
    x=torch.from_numpy(data['X']).cuda();y=torch.from_numpy(data['y']).cuda();mask=torch.from_numpy(data['mask']).cuda()
    logits=model(x,mask);counts['train_forward']+=1;assert bool(torch.isfinite(logits).all())
    loss=trainer.criterion(logits.reshape(-1,5),y.reshape(-1));assert bool(torch.isfinite(loss));(loss*micro_weight(n,denom)).backward();counts['train_backward']+=1
    group_loss+=float(loss.detach())*n/denom;train_gap+=int(train.windows[wid]['cross_gap']);del data,x,y,mask,logits,loss
   grads=[p.grad for p in model.parameters() if p.grad is not None];norms=torch.stack(torch._foreach_norm(grads));assert bool(torch.isfinite(norms).all());gradnorm=float(norms.norm());assert math.isfinite(gradnorm)
   observe=(global_step%50==0 or len(ids)<8);before={n:named[n].detach().clone() for n in sentinels} if observe else {}
   grad_sentinel={n:float(named[n].grad.norm()) for n in sentinels} if observe else {}
   in_group=False;step_pending=True;trainer._optimizer_step();assert actual_steps==global_step+1 and not getattr(trainer,'_n_skipped',0)
   global_step+=1;cursor+=len(ids);step_pending=False
   assert bool(torch.isfinite(torch.stack(torch._foreach_norm(list(model.parameters())))).all())
   deltas={n:float((named[n].detach()-before[n]).abs().max()) for n in before}
   epoch_accum['valid']+=denom;epoch_accum['pad']+=len(ids)*20-denom;epoch_accum['loss_sum']+=group_loss*denom
   torch.cuda.synchronize()
   row=dict(time=now(),epoch=epoch,global_step=global_step,cursor=cursor,sequences=len(ids),valid=denom,pad=len(ids)*20-denom,weighted_loss=group_loss,grad_norm=gradnorm,
    used_lr=used_lr,next_lr=[g['lr'] for g in trainer.optimizer.param_groups],scheduler_last_epoch=trainer.scheduler.last_epoch,finite=True,seconds=time.monotonic()-group_start,
    sentinel_grad=grad_sentinel,sentinel_parameter_max_abs_delta=deltas,optimizer_steps={n:float(trainer.optimizer.state[named[n]]['step']) for n in before})
   with (R/'updates.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
   if global_step%250==0:checkpoint(label='COMMITTED_TRAIN_BOUNDARY')
   if global_step%10==0 or cursor==6947:progress()
  torch.cuda.synchronize();train_seconds=time.monotonic()-train_start
  assert cursor==6947 and global_step-epoch_step_start==869 and epoch_accum['valid']==137800 and epoch_accum['pad']==1140
  assert row['sequences']==3 # real final group, actual denominator already used
  phase='train_complete';checkpoint(label='TRAIN_COMPLETE_BEFORE_ONLY_VALIDATION');guard()
  phase='validation';counts['val_attempts']+=1;assert counts['val_attempts']==epoch
  pred=dict(window_indices=np.asarray(val_ids,np.int64),y_true=np.full((778,20),-100,np.int64),y_pred=np.full((778,20),-100,np.int64),prob=np.zeros((778,20,5),np.float32),valid=np.zeros((778,20),bool),written=np.zeros(778,bool))
  model.eval();torch.cuda.synchronize();val_start=time.monotonic();seen=set();val_pad=0;val_load=0.
  with torch.inference_mode():
   for vi,wid in enumerate(val_ids):
    guard();t=time.monotonic();data=val.batch([wid]);val_load+=time.monotonic()-t
    keep=data['mask'][0];assert np.array_equal(keep,data['y'][0]!=-100)
    logits=model(torch.from_numpy(data['X']).cuda(),torch.from_numpy(data['mask']).cuda());counts['val_forward']+=1;assert bool(torch.isfinite(logits).all())
    prob=torch.softmax(logits,dim=-1)[0].cpu().numpy();assert np.isfinite(prob[keep]).all() and np.allclose(prob[keep].sum(-1),1,atol=1e-6)
    pred['y_true'][vi]=data['y'][0];pred['valid'][vi]=keep;pred['prob'][vi,keep]=prob[keep];pred['y_pred'][vi,keep]=prob[keep].argmax(-1);pred['written'][vi]=True
    for j,idx in enumerate(val.windows[wid]['orig_epoch_idx']):
     key=(val.windows[wid]['recording'],idx);assert key not in seen;seen.add(key)
    val_cursor=vi+1;val_pad+=20-int(keep.sum())
    if val_cursor%50==0:progress()
    del data,logits,prob
  torch.cuda.synchronize();val_seconds=time.monotonic()-val_start;assert val_cursor==778 and len(seen)==15415 and val_pad==145 and pred['written'].all()
  truth=pred['y_true'][pred['valid']];guess=pred['y_pred'][pred['valid']];p,r,f,s=precision_recall_fscore_support(truth,guess,labels=list(range(5)),zero_division=0)
  metric=dict(time=now(),epoch=epoch,global_step=global_step,validation='COMPLETE',accuracy=float((truth==guess).mean()),macro_f1=float(f1_score(truth,guess,labels=list(range(5)),average='macro',zero_division=0)),
   val_kappa=float(cohen_kappa_score(truth,guess,labels=list(range(5)))),confusion_matrix=confusion_matrix(truth,guess,labels=list(range(5))).tolist(),
   per_class=[dict(label=i,name=['W','N1','N2','N3','REM'][i],support=int(s[i]),precision=float(p[i]),recall=float(r[i]),f1=float(f[i])) for i in range(5)],
   predicted_class_counts=np.bincount(guess,minlength=5).tolist(),valid=15415,pad=145,windows=778,train_valid=137800,train_pad=1140,train_windows=6947,updates_this_epoch=869,
   tail_sequences=row['sequences'],tail_valid=row['valid'],training_loss=epoch_accum['loss_sum']/epoch_accum['valid'],train_seconds=train_seconds,train_load_seconds=epoch_accum['train_load_seconds'],
   validation_seconds=val_seconds,validation_load_seconds=val_load,train_cross_gap_windows=train_gap,val_cross_gap_windows=sum(int(val.windows[i]['cross_gap']) for i in val_ids),
   peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),test_calls=0)
  assert all(math.isfinite(metric[k]) for k in ['accuracy','macro_f1','val_kappa','training_loss'])
  np.savez(R/f'val-e{epoch:02d}.npz',**pred);save(R/f'metrics-e{epoch:02d}.json',metric)
  improved=select(metric['val_kappa'],epoch,best)
  if improved:best=dict(epoch=epoch,val_kappa=metric['val_kappa'],macro_f1=metric['macro_f1'],global_step=global_step,metrics_file=f'metrics-e{epoch:02d}.json',predictions=f'val-e{epoch:02d}.npz')
  chain.append(dict(epoch=epoch,score=metric['val_kappa'],improved=improved,best_epoch=best['epoch'],tie='earlier_epoch'));history.append(metric)
  phase='epoch_complete';checkpoint(improved,label='COMPLETE_EPOCH_AND_VALIDATION');metric['epoch_wall_seconds']=time.monotonic()-epoch_start;save(R/f'metrics-e{epoch:02d}.json',metric)
  save(R/'history.json',history);save(R/'selection-chain.json',chain);progress();event('EPOCH_COMPLETE',metrics=f'metrics-e{epoch:02d}.json',best_epoch=best['epoch'],epoch_wall_seconds=metric['epoch_wall_seconds'])
  if epoch==1:notify('FIRST_EPOCH_COMPLETE',metrics='metrics-e01.json',latest='latest.json',best='best.json',epoch_wall_seconds=metric['epoch_wall_seconds'],estimated_remaining_seconds=19*metric['epoch_wall_seconds'])
  recent=sum(x['epoch_wall_seconds'] for x in history[-3:])/len(history[-3:]);risk=(20-epoch)*recent>remaining()-SOFT_RESERVE
  if risk and not forecast_alert:notify('DEADLINE_RISK',completed_epochs=epoch,projected_remaining_seconds=(20-epoch)*recent,remaining_budget_seconds=remaining());forecast_alert=True
  from nd036_report import generate
  if epoch==1:generate('RUNNING_AFTER_FIRST_EPOCH')
 status='COMPLETED_20_EPOCHS_PENDING_WORK_REVIEW';exitcode=0
except BaseException as exc:
 status='PARTIAL_BUDGET_OR_STOP' if isinstance(exc,BudgetStop) else 'FAILED_STOPPED';exitcode=0 if isinstance(exc,BudgetStop) else 1
 save(R/'failure-or-stop.json',dict(time=now(),status=status,error=repr(exc),traceback=traceback.format_exc(),epoch=epoch,phase=phase,cursor=cursor,global_step=global_step,actual_optimizer_steps=actual_steps,in_accumulation=in_group,optimizer_commit_unknown=step_pending))
 try:
  if trainer is not None and remaining()>5:
   save_partial_predictions()
   if isinstance(exc,BudgetStop) and not in_group and not step_pending:checkpoint(label='EXPLICIT_PARTIAL_BUDGET_BOUNDARY')
   else:
    publish(R/'failure-state.pt',lambda tmp:torch.save(snapshot('FAILURE_FORENSIC_NOT_RESUME_QUALIFIED',gradients=True),tmp))
 except Exception:save(R/'failure-save-error.json',dict(time=now(),traceback=traceback.format_exc()))
 traceback.print_exc()
finally:
 try:
  progress();save(R/'summary.json',dict(time=now(),status=status,completed_epochs=len(history),current_epoch=epoch,phase=phase,cursor=cursor,global_step=global_step,actual_optimizer_steps=actual_steps,
   best=best,selection_metric='val_kappa',counts=counts,scope_wall_seconds=time.monotonic()-SCOPE,worker_wall_seconds=time.monotonic()-T0,deadline_epoch=HARD_WALL,remaining_seconds=remaining(),
   checkpoint_seconds=checkpoint_seconds,peak_allocated_bytes=torch.cuda.max_memory_allocated() if torch is not None and torch.cuda.is_initialized() else None,peak_reserved_bytes=torch.cuda.max_memory_reserved() if torch is not None and torch.cuda.is_initialized() else None,
   checkpoint_loads=0,test_calls=0,automatic_restart=False))
  from nd036_report import generate
  generate(status);event('STOPPED',status=status);notify('FINAL_STOPPED',status=status,report='report.md',summary='summary.json')
 except Exception:traceback.print_exc();exitcode=1
sys.exit(exitcode)
