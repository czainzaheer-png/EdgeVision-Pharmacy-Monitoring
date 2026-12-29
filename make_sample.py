from pathlib import Path
import cv2

def create():
    out = Path('sample.avi')
    if out.is_file():
        return
    frame = cv2.imread('assets/bus.jpg')
    if frame is None:
        raise RuntimeError('Bundled sample photograph is missing')
    h, w = frame.shape[:2]
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*'MJPG'), 8, (w, h))
    if not writer.isOpened():
        raise RuntimeError('Cannot create sample video')
    try:
        for _ in range(10):
            writer.write(frame)
    finally:
        writer.release()

if __name__ == '__main__':
    create()
