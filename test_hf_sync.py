import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import sync_hf as hf


class HubSync(TestCase):
    def test_public_target_only(self):
        with TemporaryDirectory() as tmp, patch.object(hf,'STATE',Path(tmp)/'state.json'), \
             patch.object(hf,'HfApi') as factory, patch.object(hf.subprocess,'run'), \
             patch.object(hf,'install'), patch.object(hf,'templates',return_value={key:'stub' for key in hf.DYNAMIC}), patch.object(hf,'verify') as verify:
            api=factory.return_value
            api.whoami.return_value={'name':'curia007'}
            info=SimpleNamespace(private=True,id=hf.REPO,sha='old')
            api.model_info.return_value=info
            hf.save_state(dict(verified=True,layout='qwen3',chat_sha256='test',commit='old',checkpoints={}))
            with self.assertRaisesRegex(RuntimeError,'public'):
                hf.sync_locked()
            api.create_commit.assert_not_called()
            info.private=False
            info.sha='unexpected'
            with self.assertRaisesRegex(RuntimeError,'revision'):
                hf.sync_locked()
            api.create_commit.assert_not_called()
            info.sha='old'
            api.create_commit.return_value=SimpleNamespace(oid='new',commit_url='simulated')
            hf.sync_locked()
            verify.assert_called_once()
            self.assertEqual([op.path_in_repo for op in api.create_commit.call_args.kwargs['operations']],list(hf.GENERATED))
            hf.sync_locked()
            api.create_commit.assert_called_once()
            self.assertTrue(json.loads(hf.STATE.read_text())['verified'])
