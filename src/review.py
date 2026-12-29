"""One range-enabled browser player with timestamped local model results."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import json

import streamlit as st
from streamlit.runtime import get_instance

from . import activity_model as activity
from . import fast_activity as fast
from .review_runtime import start_review, endpoint

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
player = st.components.v2.component(
    'incident_review', js=(HERE/'review.js').read_text(encoding='utf-8'),
    html=(HERE/'review.html').read_text(encoding='utf-8'))


def review(cfg, db):
    state = st.session_state
    choices = sorted(p for p in (ROOT/'Demo Videos').glob('*') if p.suffix.lower() in ('.mp4','.webm')
                     if not p.name.startswith('00'))
    choices += sorted((ROOT/'Blind Test').glob('*/*.mp4'))
    current = state.get('_incident_media')
    approved=fast.profile()
    experimental=fast.profile(allow_experimental=True)
    profile=None
    st.caption('Local CCTV review · real model scores synchronized to the video playhead.')
    with st.expander('Recording and analysis options', expanded=current is None):
        a, b = st.columns([3, 2])
        with a:
            upload = st.file_uploader('Upload CCTV recording', type=['mp4', 'webm'],
                                      key='incident_recording',
                                      help='Use browser-compatible H.264 MP4 or WebM. Remove an upload to select a demo.')
        with b:
            clip = st.selectbox('Or select a local CCTV recording', choices, index=None,
                                format_func=lambda p: str(p.relative_to(ROOT)),
                                placeholder='Choose a demo or blind test',
                                key='incident_clip')
        mode = st.radio('Analysis method', ['auto', 'synchronized'], horizontal=True,
                        format_func=lambda m: {'auto':'Automatic detection during playback (default)',
                                               'synchronized':'Analyze automatically, then play with synchronized results'}[m],
                        key='incident_auto_method',
                        help='Both modes analyze every two-second window automatically. Synchronized mode waits for the scan to finish before starting playback.')
        engines=(['optimized','original'] if approved else ['original','experimental'] if experimental else ['original'])
        selected_engine=st.radio('Activity inference engine',engines,horizontal=True,
                format_func=lambda e:{'optimized':'CPU optimized (sample-tested)','original':'Original model (slow)','experimental':'Experimental CPU profile (review-only)'}[e],
                key='incident_cpu_engine')
        profile=approved if selected_engine=='optimized' else experimental if selected_engine=='experimental' else None
        if profile:
            st.caption(f"Local CPU calibration: worst inference {profile['max_seconds']:.2f}s per 2s clip; {profile['matches']}/{profile['total']} reference decisions matched. Approximate predictions; small comparison is not accuracy validation.")
            st.caption('Reference classes: '+(', '.join(profile.get('reference_classes',[])) or 'not recorded'))
            if not profile.get('approved'):
                st.warning('This experimental profile did not pass the reference comparison. Incident suggestions are review-only and automatic local alerts are disabled.')
            elif profile.get('realtime_target_met'):
                st.caption('Measured inference speed target passed; a short startup buffer helps synchronize video with detection. Actual combined-pipeline speed can vary.')
            else:
                st.warning('This optimized CPU profile was faster but did not meet the measured real-time inference target. Results may lag.')
        else:
            st.caption('Original model measured about 98 seconds per two-second clip. Run Optimize-CPU.cmd for local speed calibration if no optimized profile is available.')
    # Preserve a selected recording when navigating between the two review pages.
    had_media = current is not None
    if upload:
        identity = ('upload', upload.file_id, upload.size, upload.name)
        if not current or identity != current['identity']:
            raw = upload.getvalue()
            current = dict(identity=identity, raw=raw, name=upload.name,
                           digest=sha256(raw).hexdigest(),
                           mime='video/webm' if upload.name.lower().endswith('.webm') else 'video/mp4')
            state['_incident_media'] = current
    elif clip:
        identity = ('file', str(clip), clip.stat().st_mtime_ns, clip.stat().st_size)
        if not current or identity != current['identity']:
            raw = clip.read_bytes()
            current = dict(identity=identity, raw=raw, name=clip.name,
                           digest=sha256(raw).hexdigest(), mime='video/webm' if clip.suffix.lower()=='.webm' else 'video/mp4')
            state['_incident_media'] = current
    if not current:
        st.info('Choose a recording above. The incident panel will appear beside the video.')
        return
    if not had_media:
        st.rerun()
    st.caption(f"Recording: {current['name']} · "
               "Scores are model estimates. Road accidents are outside the eight-class model.")
    # Uploaded-video inference matches the saved head's 2-second training windows.
    review_cfg = deepcopy(cfg)
    review_cfg['seconds'] = 2.
    review_cfg['stride'] = 16
    signature = (current['digest'], json.dumps(review_cfg, sort_keys=True), mode, activity.version(), fast.profile_key(profile))
    job = state.get('_incident_job')
    if not job or state.get('_incident_signature') != signature:
        if job:
            job.cancel()
        job = start_review(current['raw'], review_cfg, db, mode, current['digest'],cpu_profile=profile)
        state['_incident_job'], state['_incident_signature'] = job, signature

    left, right, hint = st.columns([1, 1, 3])
    if left.button('Restart automatic scan', key='incident_restart', width='stretch'):
        if job:
            job.cancel()
        job = start_review(current['raw'], review_cfg, db, mode, current['digest'],cpu_profile=profile)
        state['_incident_job'] = job
        st.rerun()
    if right.button('Stop analysis', key='incident_stop', disabled=job.stop.is_set(), width='stretch'):
        job.cancel()
    hint.caption('Detection starts automatically as soon as the recording is selected. People counting runs independently; activity results display as each window finishes.')
    url = get_instance().media_file_mgr.add(current['raw'], current['mime'], 'incident-review-player')
    data = job.snapshot()
    data.update(url=url, source=current['name'], endpoint=endpoint(job))
    player(data=data, key='incident_player_'+current['digest'])
    if not (activity.ROOT/'model.safetensors').is_file():
        st.warning('The original private model.safetensors is missing from models/VideoMAE. '
                   'Playback still works, but no activity predictions are generated.')
        st.info('Restore the verified checkpoint and tuned head from the project owner. See models/VideoMAE/README.md.')
        if st.button('Verify and import from Downloads', key='incident_import'):
            from import_v1 import install
            try:
                if install():
                    st.rerun()
                st.warning('No matching checkpoint found. Check the size and version.')
            except (OSError, ValueError) as exc:
                st.error(str(exc))
    st.caption('An alert requires the class threshold and consecutive-window rule from Settings. '
               'A low-confidence candidate is shown as uncertain. An event label is a suggestion for human review.')
