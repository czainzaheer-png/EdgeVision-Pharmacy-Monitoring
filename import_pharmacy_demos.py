"""Copy a bounded number of existing local pharmacy project recordings without overwriting."""
from pathlib import Path
import shutil
import os
import hashlib
import math
from fractions import Fraction
import av

ROOT=Path(__file__).resolve().parent

def fingerprint(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def candidates(root):
    # Do not scan the whole computer, virtual environments, or unrelated directories.
    if not root.is_dir():return
    for current,dirs,files in os.walk(root):
        relative=Path(current).relative_to(root)
        dirs[:]=[d for d in dirs if not d.startswith('.') and d.lower() not in ('venv','node_modules','models','__pycache__','runtime','reports','build','dist','evidence')]
        if len(relative.parts)>=4:dirs[:]=[]
        for f in files:
            p=Path(current)/f
            if p.suffix.lower() in ('.mp4','.webm','.avi','.mov','.mkv') and p.stat().st_size<=100*1024*1024:
                yield p

def convert_excerpt(src, dst):
    """Make a silent, browser-compatible 25-second excerpt; preserve the original."""
    temp=dst.with_name(dst.stem+'.partial.mp4')
    try:
        with av.open(str(src)) as video, av.open(str(temp),'w',format='mp4',options={'movflags':'+faststart'}) as out:
            track=video.streams.video[0]
            ratio=min(1.,720/max(track.width,track.height))
            w,h=max(2,round(track.width*ratio/2)*2),max(2,round(track.height*ratio/2)*2)
            target=out.add_stream('libx264',rate=12)
            target.width,target.height,target.pix_fmt=w,h,'yuv420p'
            target.options={'preset':'ultrafast','crf':'23'}
            first=None;next_t=0.;count=0;last_pts=-1
            for f in video.decode(track):
                if f.time is None:continue
                if first is None:first=f.time
                t=f.time-first
                if t>=25:break
                if t+1e-6<next_t:continue
                next_t=(math.floor(t*12+1e-6)+1)/12
                frame=f.reformat(width=w,height=h,format='yuv420p')
                frame.pts=max(last_pts+1,round(t*12))
                last_pts=frame.pts
                frame.time_base=Fraction(1,12)
                for packet in target.encode(frame):out.mux(packet)
                count+=1
                if count>=300:break
            for packet in target.encode():out.mux(packet)
            if not count:raise ValueError('No decodable frames')
        temp.replace(dst)
    finally:
        temp.unlink(missing_ok=True)

def main():
    dest=ROOT/'Demo Videos';dest.mkdir(exist_ok=True)
    roots=[ROOT.parent/'Pharmacy-Monitoring',ROOT.parent/'EdgeVision-Upload']
    hashes=set()
    for p in dest.glob('*'):
        if p.is_file() and p.suffix.lower() in ('.mp4','.webm'):
            hashes.add(fingerprint(p))
    copied=0
    for folder in roots:
        for p in candidates(folder) or ():
            if copied>=4:return copied
            try:
                if folder.name=='EdgeVision-Upload' and 'pharmacy' not in str(p.relative_to(folder)).lower():continue
                with av.open(str(p)) as container:
                    if not container.streams.video:continue
                    # Only copy browser-compatible recordings.
                    codec=container.streams.video[0].codec_context.name
                    compatible=(p.suffix.lower()=='.mp4' and codec in ('h264','av1')) or (p.suffix.lower()=='.webm' and codec in ('vp8','vp9','av1'))
                digest=fingerprint(p)
                if digest in hashes:continue
                target=dest/('Pharmacy local - '+p.stem+' - '+digest[:7]+(p.suffix.lower() if compatible else ' - excerpt.mp4'))
                if target.exists():continue
                if compatible:shutil.copy2(p,target)
                else:convert_excerpt(p,target)
                hashes.add(digest)
                copied+=1
                print('Added local pharmacy-project sample:',target.name,flush=True)
            except (OSError,ValueError,av.error.FFmpegError) as exc:
                print('Skipped',p.name,':',exc,flush=True)
    if not copied:
        print('No additional compatible pharmacy-project recordings found (existing, duplicates, or absent). See Pharmacy-footage-sources.txt.',flush=True)
    return copied

if __name__=='__main__':main()
