"""Structural optimizer checks using a small random-weight engineering model."""
import tempfile
import unittest
from pathlib import Path
from copy import deepcopy
from unittest.mock import patch
import numpy as np
from src import fast_activity as fast
from src import review_runtime as review
from src.review_engine import ReviewJob
from src.alert_manager import DEFAULT, History
from optimize_cpu import compare

class CPUOptimizationTests(unittest.TestCase):
    def test_projection_and_fusion_preserve_full_forward(self):
        import torch
        from transformers import VideoMAEConfig,VideoMAEForVideoClassification
        torch.set_num_threads(2)
        config=VideoMAEConfig(image_size=224,patch_size=16,num_frames=16,tubelet_size=2,
                              hidden_size=64,num_hidden_layers=2,num_attention_heads=4,
                              intermediate_size=128,num_labels=8,use_mean_pooling=False)
        model=VideoMAEForVideoClassification(config).eval()
        pix=torch.randn(1,16,3,224,224)
        with torch.inference_mode():
            dense=model.videomae.embeddings(pix,None)
            sparse=fast.patch_tokens(model,pix,2,'grid')
            self.assertEqual(tuple(sparse.shape),(1,33,64))
            torch.testing.assert_close(dense[:,0],sparse[:,0],atol=1e-5,rtol=1e-4)
            torch.testing.assert_close(dense,fast.patch_tokens(model,pix,14,'grid'))
            before=model(pixel_values=pix).logits
            fast.fuse_attention(model)
            after=model(pixel_values=pix).logits
            torch.testing.assert_close(before,after,atol=1e-4,rtol=1e-3)
            if not set(torch.backends.quantized.supported_engines)&{'x86','fbgemm','onednn'}:self.skipTest('INT8 engine unavailable')
            model,engine=fast.quantize(model)
            for p in fast.PROFILES[:4]:
                logits,feat=fast.sparse_logits(model,pix,p)
                self.assertEqual(tuple(logits.shape),(1,8))
                self.assertTrue(bool(torch.isfinite(logits).all()))
                self.assertAlmostEqual(float(logits.softmax(-1).sum()),1.,places=5)

    def test_calibration_gate_requires_class_and_threshold_agreement(self):
        a={'class':'Robbery','score':.91}
        self.assertTrue(compare(a,{'class':'Robbery','score':.85}))
        self.assertFalse(compare(a,{'class':'Robbery','score':.59}))
        self.assertFalse(compare(a,{'class':'Fighting','score':.91}))

    def test_optimized_cache_is_separate_and_experimental_has_no_alerts(self):
        cfg=deepcopy(DEFAULT)
        full=ReviewJob('example',cfg)
        p=dict(fast.PROFILES[0],quantized=True,approved=False)
        exp=ReviewJob('example',cfg);exp.cpu_profile=p
        self.assertNotEqual(review.cache_file(full),review.cache_file(exp))
        self.assertNotEqual(review.cache_signature(full),review.cache_signature(exp))
        with tempfile.TemporaryDirectory() as td,patch.object(review,'_CACHE',Path(td)/'cache'):
            db=History(Path(td)/'test.db')
            for i in range(3):
                s=type('Seg',(),{'start':i*2.,'end':i*2.+2.})()
                row=review.result_row(s,np.eye(8)[2],limits=cfg['limits'])
                review.update_result(exp,row,db)
            self.assertEqual(exp.alerts,[])
            self.assertTrue(all('Experimental' in x['reason'] for x in exp.rows))
