from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import savemat
import torch

import audit_seed_tta
from data_processor import Data_Processor
from transfer_evaluation import upstream_psd


class ContinuousFilterTests(unittest.TestCase):
    def test_cached_windows_keep_continuous_trial_filter_context(self):
        previous = torch.get_num_threads(); torch.set_num_threads(2)
        try:
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary); base = root/'data'/'SEED'; (base/'preprocessed').mkdir(parents=True)
                time=np.arange(801)/200
                signal=(np.sin(2*np.pi*8*time)+3*np.sin(2*np.pi*.2*time)+time)[None,:]
                raw=np.arange(1,63)[:,None]*signal
                for session in (1,2,3):
                    savemat(base/f'1_{session}.mat',{f'sub_eeg{i}':raw for i in range(1,16)})
                processor=Data_Processor()
                filtered=processor.filter_signal(raw[audit_seed_tta.CHANNELS],200,.3,50).astype(np.float32)
                windows=np.stack([filtered[:,start:start+400] for start in (0,200,400)])
                features=upstream_psd(torch.as_tensor(windows),200)
                np.save(base/'preprocessed'/'PSD_sub_1.npy',np.tile(features,(45,1)))
                with patch.object(audit_seed_tta,'ROOT',root):
                    audit_seed_tta.cache_filtered_windows(['1'],root/'cache',device='cpu')
                cached=np.load(root/'cache'/'Data_Orig_sub_1.npy',mmap_mode='r')
                self.assertEqual(cached.shape,(135,32,400))
                np.testing.assert_array_equal(cached[:3],windows)
                independent=processor.filter_signal(raw[audit_seed_tta.CHANNELS,:400],200,.3,50)
                self.assertGreater(float(np.max(np.abs(cached[0]-independent))),.01)
                cached_path=root/'cache'/'Data_Orig_sub_1.npy'
                original_time=cached_path.stat().st_mtime_ns
                with patch.object(audit_seed_tta,'ROOT',root):
                    audit_seed_tta.cache_filtered_windows(['1'],root/'cache',device='cpu')
                    self.assertEqual(cached_path.stat().st_mtime_ns,original_time)
                    features_path=base/'preprocessed'/'PSD_sub_1.npy'
                    np.save(features_path,np.zeros((135,160),dtype=np.float32))
                    with self.assertRaisesRegex(ValueError,'inputs or filter changed'):
                        audit_seed_tta.cache_filtered_windows(['1'],root/'cache',device='cpu')
        finally:
            torch.set_num_threads(previous)
