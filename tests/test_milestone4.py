"""Structural and training-contract checks; synthetic scores are never study results."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset
from src.vit_models import QualityViT, study_configurations
from src.vit_training import fit_quality_model, benchmark_inference, seed_run, score_model


class Milestone4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_ofat_and_gradients(self):
        configs = study_configurations()
        self.assertEqual(len(configs), 7)
        default = configs[0]
        counts = {}
        for config in configs:
            factors = {k: config[k] for k in ['blocks', 'd_model', 'heads']}
            self.assertLessEqual(sum(config[k] != default[k] for k in factors), 1)
            seed_run()
            model = QualityViT(**factors)
            output = model(torch.randn(2, 3, 192, 256))
            self.assertEqual(output.shape, (2, 1))
            self.assertEqual(model.num_patches, 192)
            output.square().mean().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
            counts[config['name']] = sum(p.numel() for p in model.parameters())
        self.assertEqual(counts['default'], counts['heads_1'])
        self.assertEqual(counts['default'], counts['heads_4'])

    def test_patch_projection_and_positions(self):
        model = QualityViT(d_model=16, heads=2, image_size=(32, 48))
        x = torch.randn(2, 3, 32, 48)
        patches = torch.nn.functional.unfold(x, kernel_size=16, stride=16).transpose(1, 2)
        explicit = torch.nn.functional.linear(patches, model.patch_embedding.weight.flatten(1), model.patch_embedding.bias)
        projected = model.patch_embedding(x).flatten(2).transpose(1, 2)
        torch.testing.assert_close(explicit, projected, atol=1e-5, rtol=1e-5)
        self.assertEqual(tuple(model.position.shape), (1, 6, 16))
        with self.assertRaises(ValueError): model(torch.randn(2, 3, 48, 48))
        with self.assertRaises(ValueError): QualityViT(d_model=65, heads=2)

    def test_training_restores_best_and_benchmarks(self):
        seed_run()
        model = QualityViT(blocks=1, d_model=16, heads=2, image_size=(32, 32))
        loader = DataLoader(TensorDataset(torch.randn(8, 3, 32, 32), torch.randn(8, 1)), batch_size=4)
        settings = dict(learning_rate=0.001, weight_decay=0.0001, epochs=2)
        with tempfile.TemporaryDirectory() as directory:
            result, history = fit_quality_model(model, loader, loader, torch.device('cpu'), directory, 50., 10., settings)
            checkpoint = torch.load(Path(directory)/'best.pt', weights_only=True)
            for name, tensor in model.state_dict().items():
                torch.testing.assert_close(tensor, checkpoint['model_state'][name])
            self.assertEqual(len(history), 2)
            self.assertEqual(result['best_epoch'], checkpoint['best_epoch'])
            self.assertGreater(result['train_seconds_per_epoch'], 0)
            timing = benchmark_inference(model, next(iter(loader))[0], torch.device('cpu'), warmup=1, repeats=3)
            self.assertGreater(timing['inference_ms_per_image'], 0)

    def test_metrics_return_original_mos_scale(self):
        model = torch.nn.Identity()
        loader = DataLoader(TensorDataset(torch.tensor([[-1.], [0.], [2.]]),
                                         torch.tensor([[-1.], [1.], [2.]])), batch_size=2)
        scores, actual, predicted = score_model(model, loader, torch.device('cpu'), 50., 10.)
        self.assertEqual(actual.tolist(), [40., 60., 70.])
        self.assertEqual(predicted.tolist(), [40., 50., 70.])
        self.assertAlmostEqual(scores['mae'], 10/3, places=5)
        self.assertAlmostEqual(scores['rmse'], (100/3)**0.5, places=5)
        self.assertAlmostEqual(scores['srocc'], 1.)

    def test_selection_uses_validation_and_blocks_test_overwrite(self):
        seed_run()
        model = torch.nn.Linear(2, 1)
        loader = DataLoader(TensorDataset(torch.randn(8, 2), torch.randn(8, 1)), batch_size=4)
        scores = [dict(srocc=.8, mae=1., rmse=2.), dict(srocc=.4, mae=.5, rmse=1.)]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'trial'
            with patch('src.vit_training.score_model', side_effect=[(score, [], []) for score in scores]):
                result, _ = fit_quality_model(model, loader, loader, torch.device('cpu'), output,
                    50., 10., dict(learning_rate=.001, weight_decay=.0001, epochs=2))
            self.assertEqual(result['best_epoch'], 1)
            checkpoint = torch.load(output/'best.pt', weights_only=True)
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, checkpoint['model_state'][key])
            (Path(directory)/'test_lock.json').write_text('{}')
            with self.assertRaises(FileExistsError):
                fit_quality_model(model, loader, loader, torch.device('cpu'), output, 50., 10., {})

    def test_notebook_code_compiles(self):
        notebook = json.loads(Path('notebooks/04_m4_submission.ipynb').read_text())
        for i, cell in enumerate(notebook['cells']):
            if cell['cell_type'] == 'code': compile(''.join(cell['source']), f'cell_{i}', 'exec')


if __name__ == '__main__': unittest.main()
