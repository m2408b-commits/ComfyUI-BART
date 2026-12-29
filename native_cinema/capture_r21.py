"""One-shot raw video prediction recorder for R16. No correction or graph edits.
Only enabled by an explicit marker in the custom-node root. No audio or prompt.
"""
from pathlib import Path
import json,logging,os,uuid,zipfile,shutil,math
import numpy as np
LOG=logging.getLogger(__name__)
MARKER='BART_CAPTURE_R21_ONCE.txt'
LIMIT=384*1024**2
MAX_CALLS=32
class Capture:
    def __init__(self,path,meta,budget=LIMIT):
        self.path=Path(path);self.temp=self.path.with_suffix('.zip.part')
        self.meta=dict(meta);self.budget=int(budget);self.used=0;self.records=[]
        self.z=zipfile.ZipFile(self.temp,'x',compression=zipfile.ZIP_STORED,allowZip64=True)
    def write_array(self,name,array):
        a=np.asarray(array)
        if a.ndim!=5 or a.shape[0]!=1 or a.shape[1]!=24 or a.dtype!=np.float32 or not np.isfinite(a).all():
            raise ValueError('unsupported/nonfinite video prediction')
        if self.used+a.nbytes+4096>self.budget:raise ValueError('capture byte limit')
        with self.z.open(name+'.npy','w',force_zip64=True) as f:np.lib.format.write_array(f,np.ascontiguousarray(a),allow_pickle=False)
        self.used+=a.nbytes+4096
    def add(self,raw,sigma):
        if len(self.records)>=MAX_CALLS:raise ValueError('capture call limit')
        i=len(self.records)+1
        self.write_array(f'video_{i:03d}',np.asarray(raw)[None])
        try:s=float(sigma)
        except (ValueError,TypeError):s=None
        if s is not None and not math.isfinite(s):s=None
        self.records.append(dict(call=i,sigma=s,shape=list(raw.shape)))
    def finish(self,final=None):
        if not self.records:raise ValueError('no raw predictions')
        if final is not None:self.write_array('final_video_latent',final)
        self.meta.update(records=self.records,video_prediction_dtype='float32',final_video_latent=final is not None,
                         raw_prediction_count=len(self.records),notes='Raw post-CFG video before L05 correction. No audio or prompt. Same sample as supplied candidate video; decoded frame mapping still needs validation. No new inference.')
        self.z.writestr('metadata.json',json.dumps(self.meta,ensure_ascii=False,allow_nan=False,indent=2))
        self.z.close();os.replace(self.temp,self.path)
        print(f'[BART R21 CAPTURE] SAVED {self.path} calls={len(self.records)}',flush=True)
    def abort(self):
        try:self.z.close()
        finally:self.temp.unlink(missing_ok=True)

def begin(meta,root=None,output=None):
    """Claim one marker atomically. Ordinary renders never create files."""
    root=Path(root) if root is not None else Path(__file__).resolve().parents[1]
    marker=root/MARKER
    if not marker.is_file():return None
    if meta.get('clip_index')!=1 or not meta.get('cap',0)>0:
        print('[BART R21 CAPTURE] armed; requires clip 1 and positive L05 strength',flush=True);return None
    tag=uuid.uuid4().hex[:12];used=root/(MARKER+'.used-'+tag)
    try:os.replace(marker,used)
    except FileNotFoundError:return None
    try:
        if output is None:
            import folder_paths
            output=Path(folder_paths.get_output_directory())/'BART_R21_CAPTURE'
        output=Path(output);output.mkdir(parents=True,exist_ok=True)
        if shutil.disk_usage(output).free<LIMIT+64*1024**2:raise OSError('insufficient free disk for capture')
        cap=Capture(output/f'BART_R21_CAPTURE_{tag}.zip',dict(meta,capture_id=tag,schema=1))
        print(f'[BART R21 CAPTURE] ARMED {tag}; passive only',flush=True)
        return cap
    except Exception as exc:
        LOG.warning('[BART R21 CAPTURE] skipped: %s',exc)
        return None
