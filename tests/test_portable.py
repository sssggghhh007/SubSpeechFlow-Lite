"""Portable launchers and cache behavior. No network, drivers or video required."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from portable import gpu, start


class PortableTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "中文 路径 & punctuation"
        self.root.mkdir()

    def test_preserve_existing(self):
        video = self.root / "剧集 1.mp4"
        first = video.with_suffix('.srt')
        first.write_bytes(b'keep')
        out, f = start.target(video, None, "srt")
        with f:
            f.write("对白\n")
        self.assertEqual(out.name, "剧集 1.1.srt")
        self.assertEqual(first.read_bytes(), b'keep')
        self.assertEqual(out.read_bytes(), "对白\n".encode())

    def test_model_tamper(self):
        item = {}
        model = self.root / "models" / "example"
        model.mkdir(parents=True)
        for f in ('inference.yml','inference.onnx'):
            (model/f).write_bytes(b'valid')
            item[f] = hashlib.sha256(b'valid').hexdigest()
        (self.root/'assets.json').write_text(json.dumps({'models':{'example':item}}))
        with patch.object(start,'ROOT',self.root):
            start.verify()
            (model/'inference.onnx').write_bytes(b'invalid')
            with self.assertRaises(RuntimeError):
                start.verify()

    def test_gpu_cache_fail_then_reuse(self):
        import zipfile
        fixture=self.root/'tiny.whl'
        with zipfile.ZipFile(fixture,'w') as z:
            for folder in ['onnxruntime/capi','onnx','nvidia/cudnn','nvidia/cublas']:
                z.writestr(folder+'/file',b'x')
            z.writestr('onnx/backend/test/data/'+'a'*170+'/test',b'x')
        data=fixture.read_bytes()
        spec = dict(url="https://files.pythonhosted.org/example.whl",
                    sha256=hashlib.sha256(data).hexdigest(),size=len(data))
        (self.root/'gpu.json').write_text(json.dumps({'test':[spec]}))
        def simulate(cmd,**kwargs):
            Path(cmd[-1]).write_bytes(data)
        with patch.dict('os.environ',{'LITE_CACHE':str(self.root)}), \
             patch.object(gpu.shutil,'disk_usage') as disk, \
             patch.object(gpu.shutil,'which',return_value='curl'), \
             patch.object(gpu.time,'sleep'), \
             patch.object(gpu.subprocess,'run') as fetch:
            disk.return_value.free=12*1024**3
            fetch.side_effect=subprocess.CalledProcessError(1,['curl'])
            with self.assertRaises(RuntimeError):
                gpu.install(self.root,'test')
            self.assertFalse(list(self.root.rglob('READY')))
            fetch.side_effect=simulate
            installed=gpu.install(self.root,'test')
            self.assertTrue((installed/'READY').is_file())
            self.assertFalse((installed/'onnx/backend/test/data').exists())
            self.assertEqual(gpu.install(self.root,'test'),installed)
            self.assertEqual(fetch.call_count,5)

    def test_traversal_blocked(self):
        import zipfile
        bad=self.root/'bad.whl'
        with zipfile.ZipFile(bad,'w') as f:
            f.writestr('../escape',b'bad')
        with self.assertRaises(ValueError):
            gpu.unpack(bad,self.root/'parts')
        self.assertFalse((self.root/'escape').exists())

    def test_gpu_blocked_on_arm(self):
        with patch.object(gpu.platform,'machine',return_value='aarch64'), \
             patch.object(gpu,'install') as install:
            with self.assertRaisesRegex(RuntimeError,'LITE_GPU_PYTHON'):
                gpu.launch(self.root,[])
            install.assert_not_called()

    def test_architecture_and_integrity(self):
        path = Path(__file__).resolve().parents[1]/'portable'
        cpu = json.loads((path/'wheels.json').read_bytes())
        cuda = json.loads((path/'gpu.json').read_bytes())
        assets = json.loads((path/'assets.json').read_bytes())
        self.assertEqual(set(cpu),set(assets['runtimes']))
        self.assertEqual(set(cuda),{'linux-x64','windows-x64'})
        for table in [cpu,cuda]:
            for target, specs in table.items():
                urls=[s['url'].split('/')[-1] for s in specs]
                self.assertEqual(sum(f.startswith('onnxruntime') for f in urls),1)
                self.assertEqual(any(f.startswith('onnxruntime_gpu-') for f in urls),table is cuda)
                for s in specs:
                    self.assertRegex(s['sha256'],r'^[a-f0-9]{64}$')
                    self.assertTrue(s['url'].startswith('https://files.pythonhosted.org/'))
                    self.assertTrue(s['url'].endswith('.whl'))
