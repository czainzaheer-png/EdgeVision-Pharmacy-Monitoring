"""EdgeVision operator console. All views refer to one session unless marked history."""
from pathlib import Path
from time import monotonic
from copy import deepcopy
import streamlit as st
import plotly.express as px
import pandas as pd
from src.pipeline import Run
from src.activity_model import LABELS, ROOT, model_name
from src.alert_manager import History, export, DEFAULT
from src.vision import storage, model

st.set_page_config(page_title='EdgeVision AI',page_icon=':material/visibility:',layout='wide')
pages='Dashboard|Live Monitoring|Video Analysis|AI Incident Detection|Customer Analytics|Queue Monitoring|Restricted Areas|Incident History|Pharmacy Floor Plan|Model Performance|Storage Calculator|Settings|About Project'.split('|')
icons='dashboard videocam movie shield insights groups lock history map speed calculate settings info'.split()
state=st.session_state
cfg=state.setdefault('cfg',deepcopy(DEFAULT))
run=state.get('run')
try: db=History()
except Exception:
    st.error('Cannot open local history. Check write access and free disk space.')
    st.stop()
with st.sidebar:
    st.header(':material/visibility: EdgeVision AI')
    st.caption('LOCAL CPU   /   OFFLINE REVIEW')
    page=st.radio('Workspace',pages,index=3 if st.query_params.get('view')=='review' else 2,label_visibility='collapsed')
    st.divider()
    st.caption('One source per session · Review every alert')
    if run and run.thread.is_alive() and st.button('Stop processing',icon=':material/stop:'): run.stop.set()
idx=pages.index(page)
st.title(f':material/{icons[idx]}: {page}')
if idx in (2,3):
    incident_mode = idx == 3 or st.radio(
        'Workspace mode', ['Incident review', 'Pharmacy operations'], horizontal=True,
        key='video_analysis_mode') == 'Incident review'
    if incident_mode:
        if run and run.thread.is_alive():
            run.stop.set()
        from src.review import review
        review(cfg, db)
        st.stop()
st.caption('EDGEVISION   /   '+(run.kind.upper() if run else 'NO SOURCE SELECTED')+'   •   Local processing   •   Anonymous tracks')

def cards(items):
    for col,(label,value) in zip(st.columns(len(items)),items):
        col.metric(label,value,border=True)

def chart(col,frame,x,y,title,bar=False):
    fig=(px.bar if bar else px.line)(frame,x=x,y=y,title=title,
        color_discrete_sequence=['#008b84','#326bc9','#d78213'])
    if not bar: fig.update_traces(mode='lines+markers')
    fig.update_layout(height=285,margin=dict(l=58,r=25,t=55,b=62),legend_title_text='',
        legend=dict(orientation='h',y=-.3),paper_bgcolor='white',plot_bgcolor='white',
        font_color='#163754',hovermode='x unified')
    fig.update_yaxes(automargin=True,rangemode='tozero',title_text='',gridcolor='#e2e9ee')
    fig.update_xaxes(automargin=True)
    col.plotly_chart(fig,width='stretch',theme=None)

if idx in (1,2):
    kind=st.segmented_control('Source',['Webcam','USB','RTSP'] if idx==1 else
        ['Combined review','Blind test','CCTV demos','Sample video','Sample image','Upload video','Upload image'],default='Webcam' if idx==1 else 'Combined review')
    source=None
    if kind=='Combined review':
        clip=Path('Demo Videos/00 - Combined CCTV Review.mp4')
        if not clip.exists():
            st.warning('Review unavailable. Select CCTV demos for the original footage.')
            st.stop()
        st.caption('Press Play for uninterrupted replay. Two separate CCTV recordings are aligned for this demonstration. Contains physical violence.')
        st.video(str(clip))
        cards([('Peak visible across views',4),('Labelled fights',1),('Labelled robberies',1),('Duration','01:01')])
        st.caption('YOLO counted people twice per second. Counts can miss people and do not identify unique visitors. Incident times come from UCF-Crime annotations, not live predictions.')
        summary=pd.DataFrame([['00:09.7','00:40','01 / Entrance','Fighting','Physical contact near the door'],['00:36','00:52','02 / Driveway','Robbery','Confrontation beside the car']],columns=['Start','End','Location','Dataset label','Description'])
        st.dataframe(summary,hide_index=True,width='stretch')
        st.download_button('Export demo timeline',summary.to_csv(index=False),'demo_timeline.csv','text/csv')
        st.stop()
    if kind in ('Webcam','USB'):
        source=st.number_input('Windows camera index',0,30,int(kind=='USB'))
    elif kind=='RTSP':
        source=st.text_input('Authorized RTSP URL',type='password')
        if not source.startswith(('rtsp://','rtsps://')): source=None
    elif kind=='Blind test':
        pool=sorted(Path('Blind Test').glob('*/*.mp4'))
        if not pool:
            st.warning('No blind test files found.')
            st.stop()
        case=st.selectbox('Test recording',pool,format_func=lambda p:f'{p.parent.name} / {p.stem}')
        source=case.read_bytes()
        st.video(source)
        st.caption('Contains violence. Record your prediction before checking the separate CSV key. Use Restart when switching clips during an active run.')
        if not (ROOT/'model.safetensors').is_file():
            st.warning('VideoMAE weights missing. Only person detection is available. No activity score can be calculated.')
    elif kind=='CCTV demos':
        demos=sorted(Path('Demo Videos').glob('*.mp4'),key=lambda p:('Full CCTV' not in p.stem,p.name))
        demos=[p for p in demos if not p.name.startswith('00 - Combined')]
        if demos:
            lengths={'Fighting - Full CCTV':'1:14','Robbery - Full CCTV':'1:01'}
            demo=st.selectbox('Presentation clip',demos,format_func=lambda p:f'{p.stem} ({lengths[p.stem]})' if p.stem in lengths else p.stem)
            source=demo.read_bytes()
            st.caption('UCF-Crime CCTV excerpts • Clip titles describe the source footage, not AI predictions. Includes physical violence.')
            st.video(source)
            if not (ROOT/'model.safetensors').is_file():
                st.info('Person detection only. Fighting and robbery classification requires VideoMAE weights.')
        else:
            st.warning('Demo Videos folder is empty. Choose Upload video.')
    elif kind and kind.startswith('Sample'):
        source=Path('sample.avi' if kind.endswith('video') else 'assets/bus.jpg').read_bytes()
        st.caption('Public photo · Sample video repeats the same image · Illustrative zones only')
    elif kind:
        up=st.file_uploader('Select local media',type=['jpg','jpeg','png','webp'] if kind.endswith('image') else ['mp4','avi','mov','mkv','webm'])
        if up: source=up.getvalue()
        if source and kind=='Upload video' and up.name.lower().endswith('.mp4'):
            st.video(source)
            st.caption('Play the original at normal speed. Start runs separate CPU analysis.')
    a,b,c=st.columns(3)
    start=a.button('Start',type='primary',icon=':material/play_arrow:',width='stretch')
    if b.button('Stop',icon=':material/stop:',width='stretch') and run: run.stop.set()
    restart=c.button('Restart',icon=':material/replay:',width='stretch')
    if start or restart:
        if source is None: st.warning('Select a valid source.')
        elif run and run.thread.is_alive() and not restart: st.warning('Stop the current source or select Restart.')
        else:
            old_review=state.get('_incident_job')
            if old_review and not old_review.finished:
                old_review.cancel()
            if run and run.thread.is_alive():
                run.stop.set()
                state.pending=(kind,source,deepcopy(cfg))
            else:
                state.pop('finished',None)
                state.run=Run(kind,source,deepcopy(cfg)).start()
                st.rerun()

@st.fragment(run_every=2 if run and run.thread.is_alive() else None)
def console():
    if run: run.heartbeat=monotonic()
    if run and not run.thread.is_alive() and state.get('finished') is not run:
        state.finished=run
        st.rerun()
    if 'pending' in state and not run.thread.is_alive():
        state.run=Run(*state.pop('pending')).start()
        st.rerun()
    if idx not in (0,1,2,3,4,5,6,9): return
    active=bool(run and run.live and run.status=='Connected')
    ready=bool(run and run.rows)
    row=run.rows[-1] if ready else {}
    pred=run.prediction if run else None
    counts=run.counts if run else {}
    if idx==0:
        cards([('Total visitors',run.monitor.serial if ready else '—'),('Current occupancy',row.get('occupancy','—')),
            ('Entries',row.get('entries','—')),('Exits',row.get('exits','—')),('Active cameras',int(active))])
        cards([('Queue length',row.get('queue','—')),('Possible incidents',counts.get('High',0)+counts.get('Medium',0)),
            ('High priority',counts.get('High',0)),('Activity',pred[1] if pred else '—'),('AI latency',f'{pred[3]:.2f} s' if pred else '—')])
        st.caption('Latest run · Visitors count unique track IDs, including staff. Occupancy is the last processed frame.')
    status=run.status if run else 'Idle'
    if active: st.success('Camera connected')
    elif run and (run.issue or status=='Disconnected'): st.error(status+' · '+run.issue)
    else: st.info(status+' · '+('Open Video Analysis to run the sample, or choose Live Monitoring.' if not run else run.kind))
    if run and run.warning: st.warning(run.warning)
    if run and run.notices:
        for level,msg in list(run.notices)[:2]:
            (st.error if level=='High' else st.warning)(level+' · '+msg)
    if idx in (0,1,2,3,9):
        available=(ROOT/'model.safetensors').is_file()
        st.write('**YOLOv8n**  '+('Loaded' if model.cache_info().currsize else 'On demand')+'   ·   **'+model_name()+'**  '+
                 (run.model if run else ('Awaiting verification' if available else 'Missing weights')))
        if run:
            st.caption(f'{run.decoded} decoded · {run.nominal or "—"} nominal FPS · {run.processed} processed · {run.dropped} dropped · {run.fps:.2f} processed FPS · YOLO {run.latency*1000:.0f} ms')
        if idx in (1,2,3) and ready:
            left,right=st.columns([2,1])
            if idx==2 and run.kind in ('CCTV demos','Upload video','Blind test'):
                left.caption('Playback above. For synchronized results, open AI Incident Detection.')
            else:
                left.image(run.frame,channels='BGR',width='stretch')
            with right:
                st.subheader('Scene summary')
                cards([('People',row['occupancy']),('Queue',row['queue'])])
                cards([('Bench',row['bench']),('Room',row['restricted'])])
                st.write(f"Entries {row['entries']}  ·  Exits {row['exits']}  ·  {row['seconds']} s")
                st.caption('Green boxes show people. Red indicates the configured room. A still image cannot establish movement.')
        if pred:
            t,name,top,latency=pred
            st.subheader(f'{name} · {t:.2f} s')
            st.caption(f'Smoothed scores · {latency:.3f} s per window · {16/latency:.2f} input frames/s during inference · Human review required')
            for label,prob in top: st.progress(prob,text=f'{label}  {prob:.1%}')
        elif idx==3: st.info('No activity output. VideoMAE requires verified weights and moving footage.')
    if not ready: return
    df=pd.DataFrame(list(run.rows))
    a,b=st.columns(2)
    if idx in (0,4,2):
        ev=pd.DataFrame(run.monitor.events.copy(),columns=['seconds','track','event'])
        bins=pd.DataFrame({'hour':range(int(df.seconds.max()/3600)+1)})
        for key in ['Entry','Exit']:
            bins[key]=bins.hour.map((ev[ev.event==key].seconds//3600).value_counts()).fillna(0)
        chart(a,bins,'hour',['Entry','Exit'],'Hourly traffic · elapsed hours',True)
        chart(b,df,'seconds',['entries','exits'],'Entries and exits')
        chart(a,df,'seconds','occupancy','Occupancy')
    if idx in (0,5): chart(b,df,'seconds',['queue','bench'],'Queue and bench')
    if idx==6: chart(a,df,'seconds','restricted','Inside restricted zone')
    if idx in (2,4,6):
        st.dataframe(pd.DataFrame(run.monitor.events.copy(),columns=['Seconds','Track','Event']),hide_index=True)
    if run.health and idx in (0,1,9):
        chart(a,pd.DataFrame(list(run.health),columns=['seconds','online']),'seconds','online','Camera availability · 1 online')
    if pred and idx in (0,3,9):
        data=pd.DataFrame(list(run.results))
        chart(a,data,'seconds','confidence','Prediction confidence')
        chart(b,data.groupby('activity').size().reset_index(name='windows'),'activity','windows','Activity distribution',True)

console()
if idx==7:
    rows=db.rows()
    from datetime import date,timedelta
    period=st.radio('Report period',['Today','Last 7 days','All dates'],horizontal=True,index=2)
    if period!='All dates':
        since=date.today()-timedelta(days=6 if period=='Last 7 days' else 0)
        rows=[r for r in rows if since.isoformat()<=r['logged'][:10]<=date.today().isoformat()]
    if rows:
        counts=pd.Series([r['activity'] for r in rows]).value_counts()
        cards([('Logged alerts',len(rows)),('Fighting alerts',int(counts.get('Fighting',0))),('Robbery alerts',int(counts.get('Robbery',0)))])
    st.caption('Based on local processing dates. These are logged alerts, not verified incidents. The combined replay does not create alerts.')
    st.caption('Local history across all runs, including samples · All alerts require human review.')
    a,b=st.columns(2)
    day=a.selectbox('Date',['All']+sorted({r['logged'][:10] for r in rows},reverse=True))
    label=b.selectbox('Activity',['All']+sorted({r['activity'] for r in rows}))
    rows=[r for r in rows if day in ('All',r['logged'][:10]) and label in ('All',r['activity'])]
    if rows:
        st.dataframe(rows,hide_index=True)
        st.download_button('Export CSV',export(rows),'incidents.csv','text/csv')
        key=st.selectbox('Incident ID',[r['id'] for r in rows])
        review=st.radio('Human review',['Pending','Reviewed','Dismissed','Escalated'],horizontal=True)
        if st.button('Save review'):
            db.review(key,review)
            st.rerun()
        chart(st,pd.DataFrame(rows).groupby('activity').size().reset_index(name='alerts'),'activity','alerts','Incident frequency',True)
    else: st.info('No alerts match this selection.')
elif idx==8:
    st.image('assets/floor.png',width='stretch')
    st.write('Planned views · Entrance, queue and medicine room. Calibrate each view independently in Settings.')
elif idx==9:
    st.subheader('V1 · Historical evaluation')
    st.write('207 independent videos · 61.35% accuracy · 53.19% macro F1')
    st.write('Recall · Fighting 100% (5) · Robbery 40% (5) · Normal 52.67% (150)')
    st.warning('Prior V1 evaluation only. The tuned classifier uses a recovered head and the original backbone. '
               'Accuracy on new uploaded recordings and live footage has not been independently established.')
    st.caption('Supported classes: ' + ', '.join(LABELS) + '. Road accidents require a different trained model.')
elif idx==10:
    rate=st.slider('Mbps per camera',1,12,2)
    days=st.slider('Retention days',1,90,30)
    clips=st.slider('10-second clips per day across site',0,1500,300)
    full,event=storage(rate,days,clips)
    fraction=st.slider('Recording duty cycle (%)',1,100,15)
    cards([('3 cameras · 12 h/day',f'{full:,.1f} GB'),('Clip budget',f'{event:,.2f} GB'),('24 h/day',f'{2*full:,.1f} GB'),('Duty cycle',f'{2*full*fraction/100:,.1f} GB')])
    st.caption('Planning estimates only · Decimal GB excluding audio and overhead')
elif idx==11:
    st.caption('Changes apply on Start or Restart. Settings last for this browser session.')
    with st.form('settings'):
        values=deepcopy(cfg)
        for k,label,lo,hi in [('line','Entrance line',.1,.9),('room','Room boundary',.45,.95),('score','Person confidence',.1,.95),
                ('queue','Queue alert count',1,50),('crowd','Crowd alert count',1,100),('seconds','Window seconds',1.,10.),
                ('stride','New samples per window',1,16),('confirm','Consecutive windows',1,6),('cooldown','Cooldown seconds',1,600)]:
            values[k]=st.slider(label,lo,hi,cfg[k])
        for key,label in [('activity','Run VideoMAE'),('snap','Save incident snapshots'),('clip','Save short incident clips')]:
            values[key]=st.checkbox(label,cfg[key])
        st.subheader('Confidence thresholds')
        for label in LABELS: values['limits'][label]=st.slider(label,.1,1.,cfg['limits'][label])
        if st.form_submit_button('Save settings'):
            state.cfg=values
            st.success('Saved for the next run')
elif idx==12:
    st.markdown(Path('docs/Project_Explanation.md').read_text(encoding='utf-8'))
