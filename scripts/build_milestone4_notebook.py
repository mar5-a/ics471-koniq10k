"""Regenerate the standalone Colab notebook from the tested source modules."""
import ast
import json
import io
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cells = []
def md(s):
    cells.append(dict(cell_type='markdown', metadata={}, source=s.strip().splitlines(True)))
def strip_comments(s):
    lines = s.splitlines(True)
    for node in ast.walk(ast.parse(s)):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
                doc = node.body[0]
                for i in range(doc.lineno - 1, doc.end_lineno):
                    lines[i] = '\n'
    s = ''.join(lines)
    clean = tokenize.untokenize([t for t in tokenize.generate_tokens(io.StringIO(s).readline) if t.type != tokenize.COMMENT])
    return '\n'.join(line.rstrip() for line in clean.splitlines())

def code(s):
    s = strip_comments(s)
    cells.append(dict(cell_type='code', metadata={}, source=s.strip().splitlines(True), execution_count=None, outputs=[]))
def source(name):
    return (ROOT / 'src' / name).read_text()

md("# Milestone 4 — Transformers for image quality assessment\n**Muhammad Ammar Sohail · Mohamed Kamaleldin | ICS 471**\n\nWe predict **Mean Opinion Score (MOS)** on a 0–100 scale. We train a Vision\nTransformer (ViT) from scratch, compare its settings, and compare the best ViT\nwith our CNN from M3. The results below are from a complete A100 run.\n\nAll code is included here. On Colab, select a GPU and run all cells. The notebook\ndownloads the data if needed. We train seven ViTs and one CNN for 30 epochs each.\nUse a new output folder if you change the experiment settings. Training restarts\nfrom the beginning if interrupted; it does not resume from the last epoch.\nAfter test results are saved, rerun only the results cells to view them again.\n\n## A1. Data and setup\nWe use **192×256 RGB images**, the same size as our M3 scratch CNN. Each image\nis split into **16×16 patches**, giving **12×16 = 192 patches**. Each patch has\n**16×16×3 = 768 values**, which are mapped to a vector of size `d_model`.\nThis keeps the image's 4:3 shape and gives a manageable number of patches.\nAll ViT runs use the same image and patch sizes.\n\nWe use **learned positional embeddings** so the model knows where each patch\nbelongs. After the encoder and final LayerNorm, we average the 192 patch vectors\nand use a linear layer to predict one MOS value. This is regression, so we use\nmean pooling and a single output instead of a class prediction. All inputs have\n192 patches, so no padding mask is needed.\n\nThe ViT can compare distant parts of an image directly. This may help it judge\nthe image as a whole. However, patches and resizing can lose small details such\nas noise or blur. The CNN focuses on nearby pixels and reuses the same filters\nacross the image, which may help when the training set is small.\n\nWe keep the exact M2/M3 split: **6,446 training / 1,612 validation / 2,015 test**.\nWe choose settings and saved models using validation **SROCC**. Higher SROCC is\nbetter. We also report **MAE and RMSE** in MOS units, where lower is better.\nLower validation RMSE breaks a tie in SROCC. We use the test set only at the end.\n\nAll ViTs use AdamW, learning rate **0.0003**, weight decay **0.0001**, batch size\n**64**, dropout **0.1**, and seed **42**, reset before each run. We train for\n**30 epochs without early stopping**, then load the epoch with the best validation\nscore. The feed-forward layer size is `4 × d_model`. All weights start randomly.\nWe use BF16 autocast on supported CUDA GPUs (float32 otherwise) and measure all models on the same device.\n\nAs in M3, training images use random crops that keep 80–100% of the area at a 4:3\nshape, plus horizontal flips. Validation and test images are only resized and\nnormalized. Image and MOS normalization use training data only. Predictions are\nconverted back to the original MOS scale before calculating the metrics.")
code('''import importlib.util
import subprocess
import sys
packages = {'torch':'torch', 'torchvision':'torchvision', 'numpy':'numpy', 'pandas':'pandas',
            'PIL':'Pillow', 'matplotlib':'matplotlib', 'sklearn':'scikit-learn', 'scipy':'scipy'}
missing = [package for module, package in packages.items() if importlib.util.find_spec(module) is None]
if missing:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *missing])
from pathlib import Path
import gc, hashlib, json, os, platform, shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torchvision
import scipy
from IPython.display import display, Markdown
IN_COLAB = Path('/content').exists()
IN_RUNPOD = bool(os.environ.get('RUNPOD_POD_ID'))
CLOUD_ROOT = Path('/workspace') if IN_RUNPOD else Path('/content')
ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p/'src/vit_models.py').exists()), Path.cwd())
DATA_DIR = CLOUD_ROOT/'koniq' if IN_COLAB or IN_RUNPOD else ROOT/'data/koniq/images/KonIQ-10k'
OUTPUT = CLOUD_ROOT/'milestone4' if IN_COLAB or IN_RUNPOD else ROOT/'outputs/milestone4'
OUTPUT.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
if IN_COLAB and DEVICE.type != 'cuda':
    raise RuntimeError('Select a GPU under Runtime > Change runtime type, then run again.')
SEED, BATCH_SIZE, EPOCHS = 42, 64, 30
WORKERS = min(8, os.cpu_count() or 1) if DEVICE.type == 'cuda' else 0
torch.set_num_threads(4)
USE_BF16 = DEVICE.type == 'cuda' and torch.cuda.is_bf16_supported()
COMMON = dict(optimizer='AdamW', learning_rate=3e-4, weight_decay=1e-4, batch_size=BATCH_SIZE,
              epochs=EPOCHS, early_stopping='disabled; restore best validation', dropout=0.1, seed=SEED)
hardware = dict(device=str(DEVICE), accelerator=torch.cuda.get_device_name(0) if DEVICE.type=='cuda' else platform.processor(),
                platform=platform.platform(), torch=str(torch.__version__), python=platform.python_version(),
                precision='BF16 autocast; float32 weights and MSE' if USE_BF16 else 'float32', cpu_threads=torch.get_num_threads(),
                torchvision=str(torchvision.__version__), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__)
print(hardware)
(OUTPUT/'hardware.json').write_text(json.dumps(hardware, indent=2))
if DEVICE.type == 'cuda':
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
''')
md('### Load the data\nWe reuse the M3 data code and the same split from M2. The images are downloaded\nonly if they are missing.')
code(source('cnn_data.py'))
code('''metadata = prepare_dataset(DATA_DIR)
splits = milestone2_split(metadata)

from concurrent.futures import ThreadPoolExecutor

def cache_image(path):
    with Image.open(path) as image:
        return str(path), ImageOps.exif_transpose(image).convert("RGB")

if DEVICE.type == 'cuda':
    with ThreadPoolExecutor(max_workers=8) as pool:
        IMAGE_CACHE.update(pool.map(cache_image, metadata.path))
    print(f"Cached {len(IMAGE_CACHE):,} decoded images in host RAM.")
assert [len(splits[k]) for k in ['training', 'validation', 'test']] == [6446, 1612, 2015]
manifest = pd.concat([frame[['image_name','MOS']].assign(split=name) for name,frame in splits.items()])
fingerprint = hashlib.sha256(manifest[['image_name','split']].to_csv(index=False).encode()).hexdigest()
assert fingerprint == '15876657831ae2343cbce459bdf90c158e325499922b3eb557e36d60f180d238', 'M2 assignments changed'
manifest.to_csv(OUTPUT/'split_manifest.csv', index=False)
display(manifest.groupby('split').size().rename('images').to_frame())
target_mean = float(splits['training'].MOS.mean())
target_std = float(splits['training'].MOS.std(ddof=0))
channel_mean, channel_std = training_statistics(splits['training'], workers=WORKERS)
normalization = dict(target_mean=target_mean, target_std=target_std, channel_mean=channel_mean, channel_std=channel_std)
(OUTPUT/'normalization.json').write_text(json.dumps(normalization, indent=2))
def fresh_loaders():
    return make_loaders(splits, 'scratch', channel_mean, channel_std, target_mean, target_std,
                        BATCH_SIZE, WORKERS, SEED)
''')
md("## A2. Transformer model\nA Conv2d layer with kernel size and stride 16 turns each patch into a vector.\nEach encoder block has LayerNorm, multi-head self-attention, a feed-forward\nnetwork with GELU, dropout, and residual connections. Residual connections add\nthe block's input back to its output. We can change the number of blocks,\n`d_model`, and attention heads. The model is trained from scratch.")
code(source('vit_models.py'))
md("### Training and timing\nWe report the average training time per epoch. This includes loading images,\naugmentation, moving data to the device, and updating the model. Validation and\nsaving checkpoints are excluded from training time. Validation time is also saved.\n\nFor inference, every model uses the same validation batch of 64 images. We run\n10 warm-up passes, then time 30 passes. We report the median time per image and\nthe IQR, which shows the spread of the timings. These times cover the model's\nforward pass only; they exclude loading images and moving them to the device.\nThey measure images processed together in a batch. We wait for the GPU to finish\nbefore reading the timer.\n\nThis run uses an A100 with BF16 autocast, while weights and the MSE calculation\nremain float32. All ViT variants and the retrained CNN use this same precision.\nDecoded images are cached in host RAM and eight workers prepare training batches.\nBatch size, augmentation, model definitions, and the 30-epoch schedule are unchanged.\nTrials run sequentially, so their training times do not include GPU contention.\n")
code(source('vit_training.py'))
md('## B. Comparing Transformer settings\nOur default uses **2 blocks, d_model=128, and 2 heads**. We change one setting\nat a time and keep the others at their default values:\n\n- Blocks: **1, 2, 4**\n- Layer size (`d_model`): **64, 128, 256**\n- Attention heads: **1, 2, 4**\n\nThe default is used in all three comparisons, so we need **seven runs** in total.\nEach `d_model` is divisible by its number of heads. We count parameters using\n`sum(p.numel() for p in model.parameters())`. Changing only the number of heads\ndoes not change the parameter count because the total layer size stays the same.')
code('''CONFIGS = study_configurations()
configuration_table = pd.DataFrame([
    dict(**config, **COMMON, parameters=sum(p.numel() for p in QualityViT(**{k:config[k] for k in ['blocks','d_model','heads']}, dropout=COMMON['dropout']).parameters()))
    for config in CONFIGS])
display(configuration_table)
configuration_table.to_csv(OUTPUT/'configurations.csv', index=False)

protocol = dict(common=COMMON, configurations=CONFIGS, split=fingerprint, normalization=normalization,
                precision=hardware['precision'], image_size=[192,256], patch_size=16, baseline=dict(learning_rate=0.001, dropout=0.4, epochs=EPOCHS))
protocol_path = OUTPUT/'protocol.json'
if protocol_path.exists():
    assert json.loads(protocol_path.read_text()) == protocol, 'Use a new OUTPUT directory for changed settings'
protocol_path.write_text(json.dumps(protocol, indent=2))
''')
code('''results, histories = [], {}
# A fresh loader generator resets sample order and augmentation worker seeds for each run.
for config in CONFIGS:
    seed_run(SEED)
    model = QualityViT(**{k:config[k] for k in ['blocks','d_model','heads']}, dropout=COMMON['dropout'])
    loaders = fresh_loaders()
    run_dir = OUTPUT/config['name']
    result, history = fit_quality_model(model, loaders['training'], loaders['validation'], DEVICE,
                                       run_dir, target_mean, target_std, {**COMMON, **config})
    benchmark_images = next(iter(loaders['validation']))[0]
    result.update(benchmark_inference(model, benchmark_images, DEVICE))
    results.append(result)
    histories[config['name']] = history
    pd.DataFrame(results).to_csv(OUTPUT/'configuration_results.csv', index=False)
    del model, loaders
    gc.collect()
    if DEVICE.type == 'cuda': torch.cuda.empty_cache()
results = pd.DataFrame(results)
assert np.isfinite(results.val_srocc).all(), 'Undefined validation scores; investigate before selection'
selected = results.sort_values(['val_srocc','val_rmse','name'], ascending=[False,True,True]).iloc[0]
selected_name = str(selected['name'])
(OUTPUT/'selection.json').write_text(json.dumps(dict(name=selected_name, criterion='validation SROCC; RMSE tie-break',
    val_srocc=float(selected.val_srocc), val_rmse=float(selected.val_rmse)), indent=2))
display(results[['name','blocks','d_model','heads','parameters','best_epoch','val_srocc','val_mae','val_rmse',
                 'train_seconds_per_epoch','inference_ms_per_image','inference_iqr_ms']])
''')
code('''fig, ax = plt.subplots(figsize=(10,5))
for name, history in histories.items():
    ax.plot(history.epoch, history.val_srocc, label=name, linewidth=2.5 if name=='default' else 1.3)
ax.set(xlabel='Epoch', ylabel='Validation SROCC ↑', title='Plot 1 — Validation curves for all configurations')
ax.legend(ncol=2); ax.grid(alpha=.2); fig.tight_layout()
fig.savefig(OUTPUT/'plot1_validation_curves.png', dpi=160); plt.show()
display(Markdown(f"The best setting was **{selected_name}**, with its best score at epoch **{int(selected.best_epoch)}**. "
    f"Its validation SROCC is **{selected.val_srocc:.4f}**. The curves show how validation scores changed during training. "
    "Every model trained for 30 epochs. We used one seed, so another run may give different results."))
''')
code('''fig, axes = plt.subplots(1,3,figsize=(15,4))
default = results.set_index('name').loc['default']
for ax, factor in zip(axes, ['blocks','d_model','heads']):
    fixed = [k for k in ['blocks','d_model','heads'] if k != factor]
    subset = results.loc[(results[fixed] == default[fixed]).all(axis=1)].sort_values(factor)
    ax.plot(subset[factor], subset.val_srocc, 'o-')
    ax.scatter([default[factor]], [default.val_srocc], marker='*', s=200, color='red', label='Default', zorder=5)
    ax.set(xlabel=factor, ylabel='Best validation SROCC ↑', xticks=subset[factor])
    ax.grid(alpha=.2); ax.legend()
    winner = subset.sort_values(['val_srocc','val_rmse'], ascending=[False,True]).iloc[0]
    display(Markdown(f"**{factor}:** best value in this comparison = {int(winner[factor])}, SROCC {winner.val_srocc:.4f}; "
        f"change from default {winner.val_srocc-default.val_srocc:+.4f}. "
        "The other settings stayed the same. We did not test changing several settings together, and small differences may vary in another run."))
fig.suptitle('Plot 2 — Effect of each setting'); fig.tight_layout()
fig.savefig(OUTPUT/'plot2_factor_study.png', dpi=160); plt.show()
# Operational quality/cost rule declared here: within 0.01 validation SROCC of best, prefer fastest inference.
near = results[results.val_srocc >= selected.val_srocc - 0.01]
efficient = near.sort_values(['inference_ms_per_image','train_seconds_per_epoch']).iloc[0]
display(Markdown(f"**Cost and selected model.** {efficient['name']} has the fastest inference among models within "
    f"0.01 SROCC of the best: {efficient.inference_ms_per_image:.3f} ms/image and {efficient.train_seconds_per_epoch:.1f} s/epoch. "
    "We use 0.01 as a simple way to compare models with similar scores; it does not prove they perform equally well. "
    f"We select **{selected_name}** because it has the highest validation SROCC "
    f"({selected.val_srocc:.4f}), using lower RMSE to break ties. It takes {selected.train_seconds_per_epoch:.1f} s/epoch "
    f"and {selected.inference_ms_per_image:.3f} ms/image. More blocks add more steps. Larger layers increase the work in the projection and feed-forward layers "
    "roughly with the square of their size. More heads split attention into more groups. They can affect speed even when the parameter count stays the same. "
    "We have not used the test set to make this choice."))
''')
md('## C. Comparing with our M3 CNN\nWe use the same **ScratchCNN** from M3, with its selected learning rate **0.001**\nand dropout **0.4**. The saved M3 model is not in this repository, so we train it\nagain for **30 epochs** and keep its best validation checkpoint.\n\nThe CNN and ViT use the same image size, splits, normalization, augmentation,\nseed, optimizer type, and device. Each keeps its selected learning rate and\ndropout. We measure training and inference time in the same way for both models.\n\nOur M3 CNN previously scored **0.7560 test SROCC**. The table below uses results\nfrom this new run, so its scores may differ. We evaluate only the selected ViT\nand the retrained CNN on the test set. We do not change settings using test results.')
s = source('cnn_models.py'); tree = ast.parse(s)
node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ScratchCNN')
code('from torch import nn\n\n' + ast.get_source_segment(s, node))
code('''seed_run(SEED)
baseline = ScratchCNN(dropout=0.4)
loaders = fresh_loaders()
baseline_result, baseline_history = fit_quality_model(baseline, loaders['training'], loaders['validation'], DEVICE,
    OUTPUT/'cnn_baseline', target_mean, target_std, {**COMMON, 'name':'M3 ScratchCNN (retrained)', 'learning_rate':0.001, 'dropout':0.4})
assert np.isfinite(baseline_result['val_srocc']), 'CNN validation SROCC is undefined; check training before testing'
baseline_result.update(benchmark_inference(baseline, next(iter(loaders['validation']))[0], DEVICE))
pd.DataFrame([baseline_result]).to_csv(OUTPUT/'baseline_validation.csv', index=False)
baseline.cpu()
display(pd.DataFrame([baseline_result]))
''')
code('''# Lock exact checkpoint identities before the one-time held-out evaluation.
def file_hash(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()
lock = dict(transformer=selected_name, transformer_checkpoint=file_hash(OUTPUT/selected_name/'best.pt'),
            cnn_checkpoint=file_hash(OUTPUT/'cnn_baseline/best.pt'), split=fingerprint)
lock_path = OUTPUT/'test_lock.json'
if lock_path.exists():
    assert json.loads(lock_path.read_text()) == lock, 'Test already locked to different weights; do not reselect on test'
else:
    lock_path.write_text(json.dumps(lock, indent=2))
comparison_path = OUTPUT/'test_comparison.csv'
if comparison_path.exists():
    comparison = pd.read_csv(comparison_path)  # Display cached scores without evaluating test again.
else:
    vit = QualityViT(**{k:int(selected[k]) for k in ['blocks','d_model','heads']}, dropout=COMMON['dropout'])
    vit.load_state_dict(torch.load(OUTPUT/selected_name/'best.pt', map_location='cpu', weights_only=True)['model_state'])
    test_rows = []
    for name, model, result in [('Best ViT: '+selected_name, vit, selected.to_dict()),
                                 ('M3 ScratchCNN (retrained)', baseline, baseline_result)]:
        prediction_path = OUTPUT/('vit_test_predictions.csv' if model is vit else 'cnn_test_predictions.csv')
        if prediction_path.exists():
            # Recover a partially completed evaluation without another model pass.
            predictions = pd.read_csv(prediction_path)
            actual, predicted = predictions.MOS.to_numpy(), predictions.prediction.to_numpy()
            errors = predicted-actual
            scores = dict(srocc=float(spearmanr(actual,predicted).statistic), mae=float(np.abs(errors).mean()),
                          rmse=float(np.sqrt(np.square(errors).mean())))
        else:
            scores, actual, predicted = score_model(model.to(DEVICE), loaders['test'], DEVICE, target_mean, target_std)
            pd.DataFrame(dict(image_name=splits['test'].image_name, MOS=actual, prediction=predicted)).to_csv(prediction_path,index=False)
        test_rows.append(dict(model=name, parameters=result['parameters'], **{f'test_{k}':v for k,v in scores.items()},
                              train_seconds_per_epoch=result['train_seconds_per_epoch'],
                              inference_ms_per_image=result['inference_ms_per_image']))
        model.cpu()
    comparison = pd.DataFrame(test_rows)
    comparison.to_csv(comparison_path,index=False)
display(comparison)
''')
code('''fig, axes = plt.subplots(1,3,figsize=(15,4))
for ax, metric, label in zip(axes, ['test_srocc','test_mae','test_rmse'], ['SROCC ↑','MAE ↓','RMSE ↓']):
    ax.bar(comparison.model, comparison[metric], color=['#3478bd','#d98a32'])
    ax.set(ylabel=label, title=label); ax.tick_params(axis='x', labelrotation=15)
    for i,v in enumerate(comparison[metric]): ax.annotate(f'{v:.4f}', (i,v), ha='center', va='bottom')
    ax.margins(y=.15)
fig.suptitle('Plot 3 — Test results'); fig.tight_layout()
fig.savefig(OUTPUT/'plot3_test_performance.png',dpi=160); plt.show()
fig, axes = plt.subplots(1,2,figsize=(12,4))
for ax, cost, label in zip(axes, ['train_seconds_per_epoch','inference_ms_per_image'], ['Training seconds/epoch','Inference ms/image (batch 64)']):
    for _, row in comparison.iterrows():
        ax.scatter(row[cost],row.test_srocc,s=80)
        ax.annotate(row.model,(row[cost],row.test_srocc),
                    xytext=(-4,6) if row[cost] == comparison[cost].max() else (4,6),
                    ha='right' if row[cost] == comparison[cost].max() else 'left',
                    textcoords='offset points',fontsize=8)
    ax.set(xlabel=label,ylabel='Test SROCC ↑'); ax.grid(alpha=.2); ax.margins(x=.35,y=.3)
fig.suptitle('Plot 4 — Test results vs time'); fig.tight_layout()
fig.savefig(OUTPUT/'plot4_test_cost.png',dpi=160); plt.show()
v,c = comparison.iloc[0],comparison.iloc[1]
quality_delta = v.test_srocc-c.test_srocc
train_ratio, inference_ratio = v.train_seconds_per_epoch/c.train_seconds_per_epoch, v.inference_ms_per_image/c.inference_ms_per_image
if quality_delta <= 0:
    explanation = ('The CNN has the same or better SROCC. Its filters may be better at picking up local blur and noise with this amount of training data. '
                   'The ViT does not improve SROCC here. It could still be useful if it makes predictions faster.')
else:
    explanation = ('The ViT has better SROCC. Comparing patches across the image may help it judge overall quality. '
                   'Whether the improvement is worth it depends on how much extra time it needs. More runs would help check whether this difference is consistent.')
interpretation = (f'**Interpretation:** ViT minus CNN test SROCC = **{quality_delta:+.4f}**; training cost ratio = '
                  f'**{train_ratio:.2f}×** and inference cost ratio = **{inference_ratio:.2f}×**. '+explanation+
                  f' MAE is {v.test_mae:.3f} vs {c.test_mae:.3f}, and RMSE is {v.test_rmse:.3f} vs {c.test_rmse:.3f} MOS units (ViT vs CNN). '
                  'MAE and RMSE show how close the predicted scores are to the real scores. The model design, training settings, and dataset size may all affect these results. '
                  'We cannot tell which of these caused the difference from this comparison alone. We do not change the selected model based on test results.')
display(Markdown(interpretation))
(OUTPUT/'interpretation.txt').write_text(interpretation)
''')
md("### Earlier M3 CNN results\n\nThese are the test scores previously reported in M3, using the same held-out images.\nThey provide a reference for the ViT results above. The pretrained models used their\nM3 preprocessing and training settings. The retrained ScratchCNN above is the\ncomparison measured under this run's shared hardware and timing conditions.\n\n| M3 model | Test SROCC ↑ | Test MAE ↓ | Test RMSE ↓ |\n|---|---:|---:|---:|\n| Scratch CNN | 0.7560 | 7.337 | 9.620 |\n| vgg19 / head only | 0.6580 | 8.824 | 11.302 |\n| vgg19 / last three | 0.7322 | 7.788 | 10.000 |\n| vgg19 / expanded head | 0.7206 | 8.004 | 10.206 |\n| resnet50 / head only | 0.7020 | 8.153 | 10.383 |\n| resnet50 / last three | 0.7567 | 7.746 | 9.639 |\n| resnet50 / expanded head | 0.7230 | 7.563 | 10.106 |\n| inception_v3 / head only | 0.6446 | 8.795 | 11.154 |\n| inception_v3 / last three | 0.6613 | 8.684 | 10.933 |\n| inception_v3 / expanded head | 0.6708 | 8.432 | 10.689 |\n\nMAE and RMSE are in MOS points. These historical scores were not used to select\nthe M4 ViT configuration or its checkpoint.")
md('### Save the results\nThe tables, four plots, and short explanations in this notebook are the submission.\nAfter running it, use **File → Download → Download .ipynb** to save the notebook\nwith its outputs. Also download the archive below. It contains the saved models,\nsettings, data splits, predictions, timings, and plots.')
code('''archive = shutil.make_archive(str(OUTPUT)+'_results', 'zip', OUTPUT)
print('Results archive:', archive)
if IN_COLAB:
    from google.colab import files
    files.download(archive)
''')
notebook = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
    language_info=dict(name='python',version='3.11'), colab=dict(name='04_m4_submission.ipynb'), accelerator='GPU'), nbformat=4, nbformat_minor=5)
for i, cell in enumerate(cells): cell['id'] = f'm4-{i:03d}'
(ROOT/'notebooks/04_m4_submission.ipynb').write_text(json.dumps(notebook,indent=1)+'\n')
print(f'Wrote {len(cells)} cells')
