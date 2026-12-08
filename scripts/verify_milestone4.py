import ast
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import tokenize
import zipfile

os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/m4-matplotlib')

import nbformat
import numpy as np
import pandas as pd
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
notebook = nbformat.read(ROOT / 'notebooks/04_m4_submission.ipynb', as_version=4)
nbformat.validate(notebook)
for cell in notebook.cells:
    if cell.cell_type == 'code':
        compile(cell.source, '<notebook>', 'exec')
        assert not any(t.type == tokenize.COMMENT for t in tokenize.generate_tokens(io.StringIO(cell.source).readline))
        for node in ast.walk(ast.parse(cell.source)):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or '').startswith('src')

torch.set_num_threads(2)
original_cwd = Path.cwd()
try:
    with tempfile.TemporaryDirectory(prefix='m4_verify_') as temporary:
        os.chdir(temporary)
        namespace = {}
        exec(notebook.cells[1].source, namespace)
        namespace.update(EPOCHS=2, BATCH_SIZE=4, WORKERS=0, IN_COLAB=False)
        namespace['COMMON'].update(epochs=2, batch_size=4)
        namespace['display'] = lambda *args: None
        rng = np.random.default_rng(42)
        frames = {}
        for split in ['training', 'validation', 'test']:
            rows = []
            for i in range(8):
                path = Path(temporary) / f'{split}_{i}.jpg'
                Image.fromarray(rng.integers(0, 256, (192, 256, 3), dtype=np.uint8)).save(path)
                rows.append(dict(image_name=path.name, path=path, MOS=float(20 + 7*i)))
            frames[split] = pd.DataFrame(rows)
        namespace.update(splits=frames, target_mean=45., target_std=16.,
                         channel_mean=[.5]*3, channel_std=[.25]*3,
                         fingerprint='synthetic-only', normalization={})
        for i, cell in enumerate(notebook.cells):
            if cell.cell_type != 'code' or i == 1:
                continue
            source = cell.source
            if source.startswith('metadata ='):
                exec(source[source.index('def fresh_loaders():'):], namespace)
                continue
            print(f'Executing notebook cell {i}', flush=True)
            exec(compile(source, f'<cell {i}>', 'exec'), namespace)
        output = namespace['OUTPUT']
        assert len(list(output.glob('plot*.png'))) == 4
        assert len(pd.read_csv(output / 'configuration_results.csv')) == 7
        assert len(pd.read_csv(output / 'test_comparison.csv')) == 2
        assert all(len(h) == 2 for h in namespace['histories'].values())
        with zipfile.ZipFile(namespace['archive']) as archive:
            assert archive.testzip() is None
            assert 'test_comparison.csv' in archive.namelist()
            assert 'cnn_baseline/best.pt' in archive.namelist()
        def forbidden(*args, **kwargs):
            raise AssertionError('Cached test results triggered another evaluation')
        namespace['score_model'] = forbidden
        test_cell = next(c.source for c in notebook.cells if c.cell_type == 'code' and c.source.startswith('def file_hash'))
        exec(test_cell, namespace)
        (output / 'test_comparison.csv').unlink()
        exec(test_cell, namespace)
        checkpoint = output / namespace['selected_name'] / 'best.pt'
        with checkpoint.open('ab') as stream:
            stream.write(b'changed')
        try:
            exec(test_cell, namespace)
        except AssertionError as error:
            assert 'different weights' in str(error)
        else:
            raise AssertionError('Test lock accepted changed weights')
        preview = Path('/tmp/m4_verification_synthetic')
        preview.mkdir(exist_ok=True)
        for plot in output.glob('plot*.png'):
            shutil.copy2(plot, preview / plot.name)
        print('PASS: isolated notebook, 7 ViTs + CNN, 4 plots, ZIP export, cached test results, and changed-weight guard')
        print('Synthetic plot previews:', preview)
finally:
    os.chdir(original_cwd)

metadata_path = ROOT / 'data/koniq/images/KonIQ-10k/koniq10k_distributions_sets.csv'
if metadata_path.exists():
    frame = pd.read_csv(metadata_path)
    splits = namespace['milestone2_split'](frame)
    manifest = pd.concat([f[['image_name', 'MOS']].assign(split=name) for name, f in splits.items()])
    fingerprint = hashlib.sha256(manifest[['image_name', 'split']].to_csv(index=False).encode()).hexdigest()
    assert fingerprint == '15876657831ae2343cbce459bdf90c158e325499922b3eb557e36d60f180d238'
    assert [len(splits[k]) for k in ['training', 'validation', 'test']] == [6446, 1612, 2015]
    print('PASS: exact real-data M2/M3 split')
