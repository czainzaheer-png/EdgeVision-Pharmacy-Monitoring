from pathlib import Path
import hashlib,zipfile,tempfile,os,shutil
from src.activity_model import ROOT,HASHES,verify
def install(downloads=None):
    dest=ROOT/'model.safetensors'
    if dest.exists():
        verify()
        return True
    verify(configs_only=True)
    downloads=downloads or Path.home()/'Downloads'
    if not downloads.is_dir(): return False
    def copy(src):
        with tempfile.NamedTemporaryFile(dir=ROOT,delete=False) as out:
            tmp=Path(out.name)
        try:
            with tmp.open('wb') as out:
                shutil.copyfileobj(src,out,1024*1024)
            with tmp.open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=HASHES[dest.name]: return False
            if not dest.exists(): tmp.rename(dest)
            verify()
            return True
        finally:
            tmp.unlink(missing_ok=True)
    for p in downloads.iterdir():
        if not p.is_file(): continue
        if p.match('model*.safetensors') and p.stat().st_size==1215520848:
            with p.open('rb') as src:
                if copy(src): return True
        elif p.suffix.lower()=='.zip' and p.name.lower().startswith(('drive-download','edgevision_v1_backup')) and zipfile.is_zipfile(p):
            with zipfile.ZipFile(p) as z:
                for item in z.infolist():
                    if Path(item.filename).name==dest.name and item.file_size==1215520848:
                        with z.open(item) as src:
                            if copy(src): return True
    return False
if __name__=='__main__':
    print('V1 verified' if install() else 'V1 weights missing or incomplete. Person detection only.')
