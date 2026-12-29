import unittest
from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from src.alert_manager import DEFAULT, History, evidence
from src.pipeline import Run


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.frames = [np.full((64, 64, 3), i, np.uint8) for i in range(16)]

    def test_interrupted_confirmation(self):
        for failure in (RuntimeError(), np.zeros(8)):
            with self.subTest(failure=failure):
                run = Run('Upload video', None, DEFAULT, History(self.root/'db.sqlite'))
                run.ready_status = 'Ready'
                scores = np.eye(8)[1]
                for t, result in enumerate([scores, failure, scores, scores]):
                    future = Future()
                    if isinstance(result, Exception):
                        future.set_exception(result)
                    else:
                        future.set_result((result, .2))
                    run.finish_prediction((future, t, self.frames))
                    if t == 1:
                        self.assertIsNone(run.prediction)
                        self.assertIn('Unavailable', run.model)
                    self.assertEqual(len(run.notices), int(t == 3))
                self.assertEqual(run.model, 'Ready')

    def test_failed_recording_preserves_older_files(self):
        existing = self.root/'previous.jpg'
        existing.write_bytes(b'previous')
        with patch('src.alert_manager.cv2.VideoWriter') as writer:
            writer.return_value.isOpened.return_value = False
            with self.assertRaises(OSError):
                evidence(dict(DEFAULT, snap=True, clip=True), self.frames, self.root)
            writer.return_value.release.assert_called_once()
        self.assertEqual(list(self.root.iterdir()), [existing])
        self.assertEqual(existing.read_bytes(), b'previous')

    def test_unreadable_clip(self):
        with patch('src.alert_manager.cv2.VideoCapture') as reader:
            reader.return_value.read.return_value = (False, None)
            with self.assertRaises(OSError):
                evidence(dict(DEFAULT, clip=True), self.frames, self.root)
            reader.return_value.release.assert_called_once()
        self.assertEqual(list(self.root.iterdir()), [])
