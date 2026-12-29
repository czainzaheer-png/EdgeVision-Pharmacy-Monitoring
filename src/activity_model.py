"""Verified local VideoMAE V1 backbone with the saved EdgeVision tuned head."""
import hashlib
import json
import os
import time
from pathlib import Path
from functools import lru_cache
from threading import RLock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'models' / 'VideoMAE'
LABELS = 'Normal Fighting Robbery Assault Shoplifting Stealing Burglary Vandalism'.split()
HASHES = {
    'config.json': '14344f67e79f36ab53bb5f16c2a91c9103bf0f03a92b969a76bf9fa9c76f41ab',
    'preprocessor_config.json': '4bc9b255ff212041bc28127d4fa0ae1630abca52bb2d882f3e4c0b9e5b763f06',
    'model.safetensors': '9f4f6e7db2d9fd65b6d869f3ce9784a741eb5e82661d3b850e9fbe123cccf6b7',
}
HEAD_HASH = '47b26961341a15dbe3fc4aec41bd662a4daa9310842421882c66bd0b113d38f5'
HEAD_SHAPES = {'weight': (8, 1024), 'bias': (8,), 'gateW': (1, 2049),
               'gateB': (1,), 'cut': ()}
_LOCK = RLock()


def _digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify(root=ROOT, configs_only=False):
    root = Path(root)
    for name, digest in HASHES.items():
        if configs_only and name.endswith('safetensors'):
            continue
        path = root / name
        if name == 'model.safetensors' and path.stat().st_size != 1215520848:
            raise ValueError('Incomplete VideoMAE checkpoint (expected 1,215,520,848 bytes)')
        if _digest(path) != digest:
            raise ValueError('Checksum mismatch: ' + name)
    c = json.loads((root/'config.json').read_text())
    p = json.loads((root/'preprocessor_config.json').read_text())
    if c['label2id'] != {s: i for i, s in enumerate(LABELS)} or c['num_frames'] != 16 or p['crop_size']['height'] != 224:
        raise ValueError('Incompatible configuration')
    if not configs_only:
        from safetensors import safe_open
        with safe_open(str(root/'model.safetensors'), framework='pt', device='cpu') as f:
            if f.get_slice('classifier.weight').get_shape() != [8, 1024] or f.get_slice('classifier.bias').get_shape() != [8]:
                raise ValueError('Invalid original classifier')


def verify_head(root=ROOT):
    """Verify the exact classifier and context gate recovered from EdgeVision Studio."""
    from safetensors.numpy import load_file
    path = Path(root) / 'head.safetensors'
    if _digest(path) != HEAD_HASH:
        raise ValueError('Tuned head checksum mismatch')
    state = load_file(str(path))
    if set(state) != set(HEAD_SHAPES):
        raise ValueError('Unexpected tuned head tensors')
    for k, shape in HEAD_SHAPES.items():
        a = state[k]
        if a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError('Invalid tuned head tensor: ' + k)
    if not 0 < float(state['cut']) < 1:
        raise ValueError('Invalid scene gate cutoff')
    return state


def version(root=ROOT):
    """Invalidate memory cache if a checkpoint is installed or replaced."""
    def stamp(name):
        try:
            st = (root / name).stat()
            return st.st_size, st.st_mtime_ns
        except FileNotFoundError:
            return None
    return tuple(stamp(n) for n in (*HASHES, 'head.safetensors'))


@lru_cache(maxsize=1)
def _load(signature):
    verify()
    import torch
    from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor
    # The laptop has an integrated GPU. Bound CPU inference threads and avoid downloads.
    torch.set_num_threads(max(1, min(4, (os.cpu_count() or 2) // 2)))
    processor = VideoMAEImageProcessor.from_pretrained(str(ROOT), local_files_only=True)
    model, info = VideoMAEForVideoClassification.from_pretrained(
        str(ROOT), local_files_only=True, use_safetensors=True, output_loading_info=True)
    if any(info.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
        raise ValueError('Incomplete model load: ' + str(info)[:250])
    count = sum(p.numel() for p in model.parameters())
    if abs(count - 303870000) > 100000:
        raise ValueError(str(count) + ' unexpected parameters')
    state = verify_head() if (ROOT/'head.safetensors').is_file() else None
    if state is not None:
        # Only the classifier changes. The original 24-layer backbone stays intact.
        model.classifier.load_state_dict({
            'weight': torch.from_numpy(state['weight'].copy()),
            'bias': torch.from_numpy(state['bias'].copy()),
        }, strict=True)
    return processor, model.eval(), count, state


def load():
    with _LOCK:
        return _load(version())[:3]


def model_name():
    return 'VideoMAE V1 + tuned head' if (ROOT/'head.safetensors').is_file() else 'VideoMAE V1'


def predict_window(frames, *, embedding=False):
    """Return the real eight-class softmax, optional 1024-D feature, and CPU time."""
    if len(frames) != 16:
        raise ValueError('Exactly 16 frames required')
    import torch
    with _LOCK, torch.inference_mode():
        processor, model, _, _ = _load(version())
        start = time.perf_counter()
        pixels = processor([cv2.cvtColor(x, cv2.COLOR_BGR2RGB) for x in frames],
                           return_tensors='pt').pixel_values
        if tuple(pixels.shape) != (1, 16, 3, 224, 224):
            raise ValueError(str(pixels.shape))
        captured = []
        hook = (model.classifier.register_forward_pre_hook(
            lambda _m, args: captured.append(args[0].detach().float().cpu().numpy().copy()[0]))
            if embedding else None)
        try:
            scores = model(pixel_values=pixels).logits.float().softmax(-1)[0].cpu().numpy()
        finally:
            if hook is not None:
                hook.remove()
        if (scores.shape != (8,) or not np.isfinite(scores).all()
                or not np.isclose(scores.sum(), 1, atol=1e-4)):
            raise ValueError('Invalid activity probabilities')
        feature = captured[0] if embedding else None
        if embedding and (feature.shape != (1024,) or not np.isfinite(feature).all()):
            raise ValueError('Invalid scene embedding')
        return scores, feature, time.perf_counter() - start


def predict(frames):
    scores, _, elapsed = predict_window(frames)
    return scores, elapsed


def scene_gate(features, state):
    """Original saved recording-context gate. Separate from class probabilities."""
    x = np.asarray(features, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 1024 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Invalid scene embeddings')
    # torch.median returns the lower middle element for even numbers of samples.
    def lower_median(a, axis=0):
        k = (a.shape[axis] - 1) // 2
        return np.take(np.partition(a, k, axis=axis), k, axis=axis)
    delta = x - lower_median(x)
    norm = np.linalg.norm(delta, axis=1)
    med = max(float(lower_median(norm)), .1)
    context = np.concatenate((delta/med*25, np.abs(delta)/med*15,
                              (norm/med-1)[:, None]*10), axis=1)
    logits = (context @ state['gateW'].T + state['gateB']).ravel()
    scores = 1 / (1 + np.exp(-np.clip(logits, -80, 80)))
    return scores, float(state['cut'])


if __name__ == '__main__':
    try:
        verify()
        print('Verified EdgeVision V1 backbone and configuration')
        if (ROOT/'head.safetensors').exists():
            verify_head()
            print('Verified EdgeVision tuned head and recording-context filter')
    except Exception as exc:
        print('Activity recognition unavailable:', exc)
        raise SystemExit(1)
