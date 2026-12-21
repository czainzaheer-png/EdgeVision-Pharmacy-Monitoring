from pathlib import Path
import tempfile
import streamlit as st
import plotly.graph_objects as go
import cv2
from src.vision import Monitor,process,storage

st.set_page_config(page_title="Edge Vision",layout="wide")
st.markdown("""<style>
.block-container{padding-top:4rem;max-width:1450px}
[data-testid=stSidebar]{background:#102b40}
[data-testid=stSidebar] *{color:#ecf8fb}
[data-testid=stMetric]{border:1px solid #d4e3ea;border-radius:14px;padding:12px 18px;background:#fff}
[data-testid=stMetricValue]{color:#007969;font-weight:650}
h1,h2,h3{color:#12354b} .stApp{background:#f4f8fa}
</style>""",unsafe_allow_html=True)
with st.sidebar:
    st.markdown("## ✚  Edge Vision")
    st.caption("PHARMACY  /  OPERATIONS")
    page=st.radio("Workspace",["Overview","Video analysis","Analytics","Alerts"])
    st.divider()
    st.write("Local processing · CPU")
    st.caption("YOLOv8n  /  OpenCV")
demo=page!="Video analysis"
st.caption("SIMULATED  /  PHARMACY 01" if demo else "MODEL OUTPUT  /  LOCAL INFERENCE")
st.title({"Overview":"Pharmacy overview","Video analysis":"Person detection","Analytics":"Traffic & storage","Alerts":"Medicine room alerts"}[page])

def metrics(**kw):
    for col,(name,val) in zip(st.columns(len(kw)),kw.items()):
        col.metric(name.replace("_"," "),val)

hours=[f"{i:02}:00" for i in range(9,21)]
arr=[6,14,19,28,24,16,13,21,33,26,18,9]
dep=[2,12,17,25,27,18,14,19,30,27,21,9]

def graph(labels,a,b):
    fig=go.Figure()
    for name,y,color in [('Entries',a,'#00887d'),('Exits',b,'#4465ae')]:
        fig.add_bar(x=labels,y=y,name=name,marker_color=color)
    fig.update_layout(height=270,margin=dict(t=0,b=15,l=10,r=10),legend_orientation='h',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='white',yaxis_title='People')
    fig.update_layout(height=220)
    st.plotly_chart(fig,width="stretch",theme=None)

if page=="Overview":
    metrics(Entries=sum(arr),Exits=sum(dep),Queue=4,Bench="2 / 5")
    left,right=st.columns([1.6,1])
    with left:
        st.subheader("Floor plan")
        st.image("assets/floor.png",width="stretch")
    with right:
        st.subheader("Camera health")
        scenario=st.selectbox("Simulated conditions",["Normal operation","Low bandwidth","Camera 03 offline"])
        rates=[[10,5,5],[6,3,4],[10,5,0]][["Normal operation","Low bandwidth","Camera 03 offline"].index(scenario)]
        for title,rate in zip(["01   Entrance","02   Waiting area","03   Medicine room"],rates):
            health="Offline" if not rate else "Degraded" if rate<(10 if title.startswith("01") else 5) else "Online"
            st.markdown(f"**CAM {title}**")
            st.caption(f"{health} · {rate} fps")
        st.warning("2 historical room events")
    st.subheader("Hourly traffic")
    graph(hours,arr,dep)
elif page=="Analytics":
    st.subheader("Hourly traffic · simulated day")
    graph(hours,arr,dep)
    st.subheader("Storage estimate · 09:00–21:00 · three cameras")
    a,b,c=st.columns(3)
    rate=a.slider("Mbps per camera",1,12,2)
    days=b.slider("Retention days",1,90,30)
    clips=c.slider("10-second clips per day (site total)",0,1500,300)
    full,edge=storage(rate,days,clips)
    st.write(f"Daily • {full/days:g} GB continuous  /  {edge*1000/days:g} MB clips plus metadata")
    fig=go.Figure(go.Bar(x=[full,edge],y=["Continuous","Clips"],text=[f"{v:g} GB" for v in (full,edge)],textposition="outside",cliponaxis=False,orientation="h",marker_color=["#4465ae","#00887d"]))
    fig.update_xaxes(range=[0,full*1.22])
    fig.update_layout(height=140,margin=dict(t=0,b=15,l=10,r=10),paper_bgcolor="rgba(0,0,0,0)",xaxis_title="GB")
    st.plotly_chart(fig,theme=None)
    st.write(f"{days} days • {full:g} GB continuous  /  {edge:g} GB clips  ·  Saving {full-edge:g} GB ({100*(1-edge/full):.2f}%) before metadata")
elif page=="Alerts":
    st.caption("CAM 03   /   Synthetic tracks crossing the medicine-room boundary")
    for k,time in enumerate(["17:42:09","11:16:34"]):
        m=Monitor()
        m.step([(.69,.4)],0)
        m.step([(.79,.4)],.2)
        with st.container(border=True):
            st.error(f"{time}   ·   {m.events[0][2]}   ·   Event {2-k}")
            st.write("Check staff authorization against the access log.")
            if st.checkbox("Mark reviewed",value=st.session_state.get(f"review{k}",False),key=f"ack{k}"):
                st.session_state[f"review{k}"]=True
                st.success("Reviewed for this session")
            else:
                st.session_state[f"review{k}"]=False
else:
    mode=st.radio("Source",["Street photo","Upload video"],horizontal=True)
    if mode=="Street photo":
        frame=cv2.imread("assets/bus.jpg")
        m=Monitor()
        ids=process(frame,m,0)
        a,b=st.columns([1,1.35])
        with a:
            st.image(cv2.resize(frame,(390,520)),channels="BGR")
        with b:
            st.metric("People detected",len(ids))
            st.write("Ultralytics bus.jpg · public street photograph")
            st.info("Real YOLO predictions. Zone lines are illustrative. A single frame cannot establish movement.")
            st.write("Green boxes identify people. Red boxes indicate the example restricted zone. Labels show track ID and confidence.")
    else:
        upload=st.file_uploader("Local footage",type=["mp4","avi","mov","mkv"])
        st.caption("Downward crossing = entry. Bench left 35%. Queue between bench and room. Adjust boundaries to match the view.")
        a,b,c=st.columns(3)
        line=a.slider("Door height (%)",10,90,50)
        room=b.slider("Room starts at (%)",45,95,75)
        score=c.slider("Confidence (%)",10,90,40)
        if upload and st.button("Analyze video"):
            m=Monitor(line/100,room/100)
            health,preview,alert,status=st.empty(),st.empty(),st.empty(),st.empty()
            with tempfile.TemporaryDirectory(dir=".") as folder:
                path=Path(folder)/("input"+Path(upload.name).suffix)
                path.write_bytes(upload.getbuffer())
                cap=cv2.VideoCapture(str(path))
                fps=cap.get(5) or 25
                total=int(cap.get(7))
                n=0
                try:
                    while True:
                        ok,frame=cap.read()
                        if not ok: break
                        n+=1
                        if (n-1)%max(1,round(fps/8)): continue
                        ids=process(frame,m,(n-1)/fps,score/100)
                        preview.image(frame,channels="BGR",width=600)
                        health.write(f"Decoding · {fps:.1f} source fps · frame {n} of {total}")
                        status.write(f"People {len(ids)} · Queue {m.queue} · Bench {m.bench} · Entries {sum(e[2]=='Entry' for e in m.events)} · Exits {sum(e[2]=='Exit' for e in m.events)}")
                        for t,k,event in reversed(m.events):
                            if event.startswith("Room"):
                                alert.error(f"{event} · #{k} at {t:.2f} seconds")
                                break
                finally:
                    cap.release()
                if not n: health.error("No readable frames")
                elif n<total-1: health.warning("Decode ended early")
                else: health.success(f"{n} frames decoded · {fps:.1f} nominal fps")
                if n:
                    st.subheader("Traffic by elapsed hour")
                    bins=list(range(int((n-1)/fps/3600)+1))
                    graph([f"H{i+1}" for i in bins],*[[sum(int(t/3600)==i and event==kind for t,k,event in m.events) for i in bins] for kind in ["Entry","Exit"]])
                    st.table([dict(seconds=round(t,2),track=k,event=e) for t,k,e in m.events])
