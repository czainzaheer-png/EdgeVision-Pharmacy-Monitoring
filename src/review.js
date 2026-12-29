export default function({parentElement:root,data:initial}) {
  const find=s=>root.querySelector(s),video=find('video')
  if(!video||!initial)return
  if(root.__evCleanup)root.__evCleanup()
  let d=initial, rows=[], people=[], alerts=[], latestRow=null, busy=false, stopped=false, lastResult='', lastPeople='', lastRequest=-1, started=false
  const put=(s,v)=>{let el=find(s);if(el&&el.textContent!==String(v))el.textContent=String(v)}
  const time=t=>{if(!Number.isFinite(t)||t<0)return '—';let n=Math.floor(t*100+1e-6);return String(Math.floor(n/6000)).padStart(2,'0')+':'+String(Math.floor(n/100)%60).padStart(2,'0')+'.'+String(n%100).padStart(2,'0')}
  const percent=x=>Number.isFinite(x)?(100*x).toFixed(1)+'%':'—'
  function at(items,t,key='start'){let l=0,h=items.length;while(l<h){let m=(l+h)>>1;if(items[m][key]<=t)l=m+1;else h=m}return items[l-1]||null}
  const origin=r=>r?.origin==='saved'?'Archived model result':r?.origin==='local-cache'?'Saved local inference':'Local model result'
  if(video.getAttribute('src')!==d.url){video.src=d.url;video.muted=true}
  function tryStart(){
    if(started||!video.paused||!video.getAttribute('src'))return
    if(d.mode==='synchronized'&&d.status!=='Complete')return
    if(waitingBuffer())return
    started=true
    video.play().catch(()=>{put('#play-hint','Press Play to start the recording. Analysis is automatic.')})
  }
  function waitingBuffer(){
    const target=Math.min(d.buffer_seconds||0,d.duration||Infinity)
    return !started&&d.mode==='auto'&&target>0&&(d.scan_through||0)<target&&!['Complete','Stopped','Unavailable'].includes(d.status)
  }
  video.onerror=()=>put('#error','Playback failed. Use an H.264 MP4 or WebM.')
  const send=async(force=false,person_only=false)=>{
    if(!d.endpoint||stopped)return
    let t=video.currentTime
    if(!Number.isFinite(t))return
    if(!force&&Math.floor(t/2)===lastRequest)return
    if(!person_only)lastRequest=Math.floor(t/2)
    try{
      const resp=await fetch(d.endpoint,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({time:t,force,person_only})})
      if(!resp.ok)throw new Error()
      if(force){put('#detail','Priority moment requested · '+time(t));await poll()}
    }catch{put('#error','Cannot reach local analysis service. Retry shortly.')}
  }
  find('#jump').onclick=()=>{if(latestRow)video.currentTime=latestRow.start}
  function sync(){
    const t=video.currentTime, tt=t===video.duration&&t>0?t-.00001:t
    put('#clock','Playhead '+time(t));put('#video-duration','Duration '+time(video.duration))
    const p=at(people,t+.08,'time'), valid=p&&t-p.time<2.15&&t-p.time>=-.08
    put('#people-count',valid?p.count:'—')
    put('#people-sample',valid?'Sample '+time(p.time)+' · Peak '+Math.max(...people.map(x=>x.count)):'No count at this moment')
    put('#people-detail',d.people_status==='Unavailable'?d.people_detail:(d.people_status||'Queued')+' · sampled every 2s')
    const boxes=find('#boxes'), show=valid&&Math.abs(t-p.time)<.55
    let sz=video.getBoundingClientRect(), scale=Math.min(sz.width/(video.videoWidth||1),sz.height/(video.videoHeight||1)),w=video.videoWidth*scale,h=video.videoHeight*scale,ox=(sz.width-w)/2,oy=(sz.height-h)/2
    let pk=JSON.stringify([show?p:null,w,h])
    if(pk!==lastPeople){
      lastPeople=pk;boxes.replaceChildren()
      if(show&&w>0&&h>0)for(let [l,u,r,b,score] of p.boxes){
        const e=document.createElement('div');e.className='ev-person-box'
        Object.assign(e.style,{left:(ox+l*w)+'px',top:(oy+u*h)+'px',width:((r-l)*w)+'px',height:((b-u)*h)+'px'})
        const n=document.createElement('b');n.textContent='Person '+percent(score);e.append(n);boxes.append(e)
      }
    }
    const rr=at(rows,tt),current=rr&&tt<rr.end?rr:null
    const r=current||latestRow
    const synced=!!current
    put('#activity-heading',synced?'Current video moment':r?'Latest analyzed moment':'Current video moment')
    put('#sync-status',synced?'Synchronized to playhead':r?'Playback is ahead of model · shown result is timestamped':'Waiting for first automatic model result')
    let key=JSON.stringify([r,synced,d.status,d.mode])
    if(lastResult===key)return
    lastResult=key
    let label=r?.label||(d.status==='Unavailable'?'Model unavailable':d.status==='Stopped'?'Analysis stopped':'Awaiting analysis')
    put('#activity',label);find('#activity').dataset.kind=label==='Normal'?'normal':r&&label!=='Uncertain'?'incident':'waiting'
    put('#confidence',r?.candidate?'Top candidate: '+r.candidate+' · '+percent(r.score):'Top score —')
    put('#window',r?'Window '+time(r.start)+' – '+time(r.end)+(Number.isFinite(r.seconds)?' · CPU '+r.seconds.toFixed(1)+' s':''):'')
    put('#reason',r?(!synced?'Result from a different video timestamp · ':'')+origin(r)+' · '+(r.reason||'')+(r.origin==='saved'?' · Only top score was retained.':''):'The model scans every window automatically. Results appear here as inference finishes.')
    let scores=find('#scores');scores.replaceChildren()
    for(const [i,name] of (d.labels||[]).entries()){
      let wrap=document.createElement('div'),line=document.createElement('div'),n=document.createElement('span'),b=document.createElement('b'),track=document.createElement('div'),bar=document.createElement('div')
      line.className='ev-score-label';n.textContent=name
      let value=r?.scores?.[i]??(r?.origin==='saved'&&r.candidate===name?r.score:null)
      b.textContent=percent(value);line.append(n,b);track.className='ev-track';track.style.height='5px'
      bar.className='ev-score-fill'+(r?.candidate===name?' best'+(name==='Normal'?'':' incident'):'');bar.style.width=(Number.isFinite(value)?100*value:0)+'%';track.append(bar);wrap.append(line,track);scores.append(wrap)
    }
  }
  function render(){
    rows=d.rows||[];people=d.people||[];alerts=d.alerts||[]
    latestRow=[...rows].filter(r=>r.origin==='live'||r.origin==='local-cache').at(-1)||at(rows,video.currentTime)||null
    put('#count','Model windows '+rows.length);put('#progress',d.status)
    put('#state',d.model);put('#detail',d.detail)
    const scanned=d.scan_through??0
    put('#analysis-time',(d.active_focus!=null?'Processing '+time(d.active_focus)+' · ':'')+time(scanned)+' / '+time(d.duration))
    find('#analysis-fill').style.width=(d.duration>0?Math.min(100,100*scanned/d.duration):0)+'%'
    put('#play-hint',d.mode==='synchronized'&&d.status!=='Complete'?'Synchronized playback starts when automatic analysis completes.':waitingBuffer()?'Building a short automatic result buffer before playback starts.':'Automatic analysis runs independently of playback.')
    video.controls=!(waitingBuffer()||(d.mode==='synchronized'&&!['Complete','Stopped','Unavailable'].includes(d.status)))
    tryStart()
    find('#jump').disabled=!latestRow
    put('#latest',latestRow?'Latest available: '+(latestRow.candidate||latestRow.label)+' · '+percent(latestRow.score)+' · '+time(latestRow.start)+' · '+origin(latestRow):'Latest result —')
    const candidates=rows.filter(r=>r.label&&r.label!=='Normal'&&r.label!=='Uncertain'&&r.candidate)
    const candidatesEl=find('#candidates'), ck=JSON.stringify(candidates)
    put('#candidate-count',candidates.length)
    if(candidatesEl.dataset.key!==ck){
      candidatesEl.dataset.key=ck;candidatesEl.replaceChildren()
      if(!candidates.length)candidatesEl.textContent='No above-threshold incident suggestions yet.'
      for(const r of candidates.slice(-30).reverse()){
        const b=document.createElement('button');b.type='button';b.className='ev-alert'
        b.textContent=r.label+' · '+percent(r.score)+' · '+time(r.start)+'–'+time(r.end)+(r.origin==='saved'?' · archived':' · model suggestion')
        b.onclick=()=>video.currentTime=r.start;candidatesEl.append(b)
      }
    }
    put('#alert-count',alerts.length)
    const history=find('#history'),k=JSON.stringify(alerts)
    if(history.dataset.key!==k){
      history.dataset.key=k;history.replaceChildren()
      if(!alerts.length)history.textContent='No alerts yet. The alert rule requires consecutive qualifying windows.'
      for(const a of alerts){let b=document.createElement('button');b.type='button';b.className='ev-alert';b.textContent=a.label+' · '+time(a.start)+' · '+percent(a.score)+(a.origin==='saved'?' · archived':'');b.onclick=()=>video.currentTime=a.start;history.append(b)}
    }
    sync()
  }
  async function poll(){
    if(busy||stopped||!initial.endpoint)return
    busy=true
    try{
      const resp=await fetch(initial.endpoint,{cache:'no-store'})
      if(!resp.ok)throw new Error()
      const next=await resp.json()
      if(stopped)return
      d={...initial,...next};put('#error','');render()
    }catch{if(!stopped)put('#error','Analysis connection unavailable · retrying. Video playback remains available.')}
    finally{busy=false}
  }
  video.ontimeupdate=video.onseeking=video.onloadedmetadata=video.onended=sync
  video.onplay=()=>{started=true;sync()}
  video.onseeked=()=>{sync();send(false,true)}
  video.onpause=sync
  window.addEventListener('resize',sync)
  render();poll()
  const timer=setInterval(()=>{if(!video.isConnected){cleanup();return}poll()},initial.cpu_profile?400:1200)
  function cleanup(){stopped=true;clearInterval(timer);window.removeEventListener('resize',sync)}
  root.__evCleanup=cleanup
  return cleanup
}
