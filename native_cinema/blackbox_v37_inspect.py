"""Validate recorded tensor files; report only observed statistics, not video quality."""
import argparse,hashlib,json,pathlib
import torch
from safetensors.torch import load_file

def inspect(path):
 p=pathlib.Path(path); events=[json.loads(l) for l in (p/'manifest.jsonl').read_text(encoding='utf8').splitlines()]; assert events[0]['event']=='start'; result={'metadata':events[0],'snapshots':[],'finish':events[-1] if events[-1]['event']=='finish' else None}; last=None
 for e in events:
  if e['event']!='snapshot':continue
  fn=p/e['file'];assert fn.resolve().parent==p.resolve();raw=fn.read_bytes();assert len(raw)==e['bytes'] and hashlib.sha256(raw).hexdigest()==e['sha256'];d=load_file(str(fn));assert set(d)==set(e['tensors'])
  for k,v in d.items():assert list(v.shape)==e['tensors'][k]['shape'] and str(v.dtype)==e['tensors'][k]['dtype'] and bool(torch.isfinite(v).all())
  row={'label':e['label'],'bytes':e['bytes'],'verified':True}
  if 'prediction_video' in d:
   v=d['prediction_video'].float();x=d['solver_state_video'].float();row['prediction_state_rms']=float((v-x).square().mean().sqrt())
   if last is not None:row['prediction_change_rms']=float((v-last).square().mean().sqrt())
   last=v
  result['snapshots'].append(row)
 return result
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('run');args=a.parse_args();print(json.dumps(inspect(args.run),indent=2))
