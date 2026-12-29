"""Local, cancellable incident analysis. Video time is independent of CPU time."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
from threading import Event, Lock
from typing import Callable
import math
import time

import av
import numpy as np
import cv2

from . import activity_model as activity
from .alert_manager import Alerts, evidence
from .pipeline import frozen_clip

WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix='incident-review')


@dataclass
class Segment:
    start: float
    end: float
    frames: list


def video_info(raw):
    with av.open(BytesIO(raw), options={'protocol_whitelist': 'pipe'}) as media:
        if not media.streams.video:
            raise ValueError('No video stream in this file')
        stream = media.streams.video[0]
        duration = (float(media.duration / av.time_base) if media.duration else
                    float(stream.duration * stream.time_base) if stream.duration else None)
        return {'duration': duration, 'codec': stream.codec_context.name,
                'width': stream.width, 'height': stream.height}


def segments(raw, seconds=2., cancelled=lambda: False):
    """Decode in presentation order, emitting intervals with up to 16 distinct samples.

    Sampling 16 equal-time slots caps memory and avoids running a large video
    transformer on every frame. Low-frame-rate windows are resampled explicitly.
    Missing or static intervals never receive a fabricated event prediction.
    """
    if not math.isfinite(seconds) or not 1 <= seconds <= 10:
        raise ValueError('Window duration must be 1–10 seconds')
    with av.open(BytesIO(raw), options={'protocol_whitelist': 'pipe'}) as media:
        if not media.streams.video:
            raise ValueError('Missing video stream')
        stream = media.streams.video[0]
        stream.thread_count = 1
        fps = float(stream.average_rate or 25)
        if not math.isfinite(fps) or fps <= 0:
            fps = 25.
        origin = media.start_time / av.time_base if media.start_time is not None else None
        index = None
        selected = []
        last_slot = -1
        last_t = None
        last_duration = 1/fps
        seen = False

        def emit(bucket, frames, final_t, frame_duration):
            # Do not extend a prediction across a timestamp gap.
            end = min((bucket+1)*seconds, final_t+frame_duration)
            if end <= bucket*seconds or not frames:
                return None
            return Segment(round(bucket*seconds, 6), round(end, 6), frames)

        for frame in media.decode(stream):
            if cancelled():
                return
            if frame.time is None:
                continue
            if origin is None:
                origin = frame.time
            t = max(0., float(frame.time-origin))
            if not math.isfinite(t) or (last_t is not None and t < last_t-1e-6):
                continue
            bucket = int((t+1e-7)//seconds)
            if index is not None and bucket != index:
                seg = emit(index, selected, last_t, last_duration)
                if seg:
                    yield seg
                if cancelled():
                    return
                selected, last_slot = [], -1
            index = bucket
            duration = float(frame.duration * frame.time_base) if frame.duration and frame.time_base else 1/fps
            last_duration = min(seconds, max(1/240, duration))
            last_t, seen = t, True
            if frame.width * frame.height > 33_000_000:
                raise ValueError('Video frame exceeds the supported size')
            slot = min(15, int(max(0., t-bucket*seconds)*16/seconds))
            if slot <= last_slot:
                continue
            last_slot = slot
            # Downscale the samples only, never the browser's source video.
            ratio = min(1., 720/max(frame.width, frame.height))
            image = frame.reformat(width=max(1, round(frame.width*ratio)),
                                   height=max(1, round(frame.height*ratio)),
                                   format='bgr24').to_ndarray()
            selected.append(image)
        if cancelled():
            return
        if not seen:
            raise ValueError('No timestamped video frames')
        seg = emit(index, selected, last_t, last_duration)
        if seg:
            yield seg


def sample16(frames):
    if len(frames) < 2:
        raise ValueError('At least two source frames are required')
    return [frames[i] for i in np.linspace(0, len(frames)-1, 16).round().astype(int)]


def result_row(seg, scores=None, latency=None, reason='', gate=None, cutoff=None, limits=None):
    row = dict(start=seg.start, end=seg.end, label='Uncertain', candidate=None,
               score=None, scores=None, seconds=latency, reason=reason,
               gate=None if gate is None else float(gate))
    if scores is None:
        return row
    scores = np.asarray(scores, dtype=float)
    if (scores.shape != (len(activity.LABELS),) or not np.isfinite(scores).all()
            or np.any(scores < 0) or np.any(scores > 1) or not np.isclose(scores.sum(), 1, atol=1e-4)):
        raise ValueError('Invalid activity probabilities')
    idx = int(scores.argmax())
    name, score = activity.LABELS[idx], float(scores[idx])
    row.update(candidate=name, score=score, scores=scores.tolist())
    if score < limits[name]:
        row['reason'] = 'Below configured class threshold'
    elif gate is not None and name != 'Normal' and gate < cutoff:
        row['reason'] = 'Scene filter suppressed this candidate'
    else:
        row.update(label=name, reason='Model suggestion · review required' if name != 'Normal'
                   else 'Model suggests ordinary activity')
    return row


class ReviewAlerts:
    """Consecutive, time-contiguous high-score windows and per-class cooldown."""
    def __init__(self, cfg):
        self.cfg = cfg
        self.rules = Alerts(cfg)
        self.previous = None
        self.streak = 0
        self.begin = None

    def update(self, row):
        label = row['label']
        contiguous = (self.previous is not None and self.previous['label'] == label
                      and abs(self.previous['end']-row['start']) < .15)
        if label in ('Uncertain', 'Normal'):
            self.previous, self.streak, self.begin = None, 0, None
            return None
        if contiguous:
            self.streak += 1
        else:
            self.streak, self.begin = 1, row['start']
        self.previous = row
        if self.streak >= self.cfg['confirm'] and self.rules.allowed(label, row['start']):
            return dict(start=self.begin, end=row['end'], label=label, score=row['score'])
        return None


@dataclass
class ReviewJob:
    digest: str
    cfg: dict
    mode: str = 'progressive'
    model_status: str = 'Checking local model'
    status: str = 'Queued'
    detail: str = 'Waiting for analysis worker'
    duration: float | None = None
    through: float = 0.
    rows: list = field(default_factory=list)
    alerts: list = field(default_factory=list)
    elapsed: float = 0.
    stop: Event = field(default_factory=Event, repr=False)
    lock: Lock = field(default_factory=Lock, repr=False)
    future: object = field(default=None, repr=False)

    people: list = field(default_factory=list)
    people_status: str = 'Queued'
    people_detail: str = 'Waiting for person detector'
    people_through: float = 0.
    scan_through: float = 0.
    cpu_profile: dict | None = None
    buffer_seconds: float = 0.
    person_focus: float | None = None
    people_future: object = field(default=None, repr=False)
    token: str = ''
    pending_focus: float | None = None
    active_focus: float | None = None
    focus_running: bool = False
    saved_note: str | None = None
    logged_alerts: set = field(default_factory=set, repr=False)

    def change(self, **values):
        with self.lock:
            for key, value in values.items():
                setattr(self, key, value)

    def add(self, row, alert=None):
        with self.lock:
            self.rows = sorted([r for r in self.rows if r["start"] != row["start"]] + [row], key=lambda r:r["start"])
            if alert:
                self.alerts.append(alert)
            self.through = max(self.through, row['end'])

    def snapshot(self):
        with self.lock:
            return dict(status=self.status, detail=self.detail, model=self.model_status,
                        duration=self.duration, through=self.through,
                        rows=list(self.rows), alerts=list(self.alerts),
                        labels=list(activity.LABELS), elapsed=self.elapsed, mode=self.mode,
                        people=list(self.people), people_status=self.people_status,
                        people_detail=self.people_detail, people_through=self.people_through,
                        pending_focus=self.pending_focus, active_focus=self.active_focus,
                        saved_note=self.saved_note, scan_through=self.scan_through,
                        cpu_profile=self.cpu_profile, buffer_seconds=self.buffer_seconds)

    def cancel(self):
        self.stop.set()
        if self.people_future and self.people_future.cancel():
            self.change(people_status='Stopped')
        if self.future and self.future.cancel():
            self.change(status='Stopped', detail='Analysis cancelled')
        elif self.status == 'Ready':
            self.change(status='Stopped', detail='Analysis stopped. Results retained.')
        elif self.status in ('Queued', 'Checking', 'Analyzing', 'Finalizing'):
            self.change(status='Stopping', detail='Finishing the current CPU operation')

    @property
    def finished(self):
        return self.future is not None and self.future.done()


def analyze(job, raw, db, *, predictor=None, loader=None, verify_head=None):
    """Worker entrypoint. Optional dependencies are injected only by engineering tests."""
    predictor = predictor or activity.predict_window
    loader = loader or activity.load
    verify_head = verify_head or activity.verify_head
    start = time.monotonic()
    gate_mode = job.mode == 'context'
    deferred = []
    source = 'Review ' + job.digest[:12]
    rules = ReviewAlerts(job.cfg)
    state = None

    def finish_row(seg, scores, latency, reason='', gate=None, cutoff=None, *, save_frames=None):
        row = result_row(seg, scores, latency, reason, gate, cutoff, job.cfg['limits'])
        alert = rules.update(row)
        if alert:
            paths = ''
            if job.cfg['snap'] or job.cfg['clip']:
                # Context mode has a second decoding pass for evidence, after filtering.
                if save_frames:
                    try:
                        paths = evidence(job.cfg, save_frames)
                    except (OSError, cv2.error):
                        job.change(detail='An alert was scored, but evidence could not be written')
            db.add(source, alert['start'], alert['label'], alert['score'], paths)
        job.add(row, alert)

    try:
        info = video_info(raw)
        job.change(status='Checking', duration=info['duration'],
                   detail='Verifying configuration and model weights (first load can take time)')
        if job.stop.is_set():
            return
        if not job.cfg['activity']:
            job.change(status='Unavailable', model_status='Activity disabled',
                       detail='Enable VideoMAE in Settings, then start a new analysis.')
            return
        try:
            loader()
            if gate_mode:
                state = verify_head()
        except Exception as exc:
            job.change(status='Unavailable', model_status='Model unavailable',
                       detail=f'{type(exc).__name__}: {exc}')
            return
        if job.stop.is_set():
            return
        job.change(status='Analyzing', model_status=activity.model_name() + ' · verified',
                   detail='Analyzing timestamped clips on CPU. Video playback remains independent.')
        for seg in segments(raw, job.cfg['seconds'], job.stop.is_set):
            if job.stop.is_set():
                return
            scores = feature = latency = None
            reason = ''
            batch = None
            try:
                if len(seg.frames) < 2 or frozen_clip(seg.frames):
                    reason = 'Static or insufficient footage for activity classification'
                else:
                    batch = sample16(seg.frames)
                    scores, feature, latency = predictor(batch, embedding=gate_mode)
            except Exception as exc:
                job.change(status='Unavailable', detail=f'Inference failed: {type(exc).__name__}: {exc}')
                return
            if job.stop.is_set():
                return
            if gate_mode:
                deferred.append((Segment(seg.start, seg.end, []), scores, feature, latency, reason))
                job.change(through=seg.end)
            else:
                finish_row(seg, scores, latency, reason, save_frames=batch)
            job.change(elapsed=time.monotonic()-start)
        if job.stop.is_set():
            return
        if gate_mode:
            job.change(status='Finalizing', detail='Applying the trained full-recording scene filter')
            valid = [item[2] for item in deferred if item[2] is not None]
            # A one-window recording cannot supply meaningful scene context.
            if len(valid) >= 2:
                values, cutoff = activity.scene_gate(valid, state)
                gate_iter = iter(values)
            else:
                gate_iter, cutoff = None, None
            save = bool(job.cfg['snap'] or job.cfg['clip'])
            replay = iter(segments(raw, job.cfg['seconds'], job.stop.is_set)) if save else None
            job.change(through=0.)
            try:
                for seg, scores, feature, latency, reason in deferred:
                    if job.stop.is_set():
                        return
                    frames = next(replay).frames if replay is not None else None
                    g = next(gate_iter) if feature is not None and gate_iter is not None else None
                    finish_row(seg, scores, latency, reason, g, cutoff,
                               save_frames=sample16(frames) if frames and len(frames) >= 2 else None)
            finally:
                if replay is not None:
                    replay.close()
        job.change(status='Complete', detail=('Scene filter skipped: fewer than two usable windows'
                   if gate_mode and len(valid) < 2 else 'Analysis complete. Review the suggested events.'))
    except Exception as exc:
        job.change(status='Unavailable', detail=f'{type(exc).__name__}: {exc}')
    finally:
        if job.stop.is_set():
            job.change(status='Stopped', detail='Analysis stopped. Completed results are retained.')
        job.change(elapsed=time.monotonic()-start)


def start(raw, cfg, db, mode='progressive', digest=None):
    job = ReviewJob(digest or sha256(raw).hexdigest(), cfg, mode)
    job.future = WORKER.submit(analyze, job, raw, db)
    return job
