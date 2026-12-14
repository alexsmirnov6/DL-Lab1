"""Проверка сохранённых предсказаний и дополнительные разрезы качества."""

import json
import platform
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from transformers import AutoTokenizer

from scripts.train_text import DATASET_NAME, DATASET_CONFIG, PRETRAINED_NAME, SCENARIOS


def main():
    out = Path('results/nlp/analysis')
    out.mkdir(parents=True, exist_ok=True)
    data = load_dataset(DATASET_NAME, DATASET_CONFIG)
    tokenizer = AutoTokenizer.from_pretrained(PRETRAINED_NAME)
    audit = {}
    frames = {}
    for split, dataset in data.items():
        frame = dataset.to_pandas()
        frame['id'] = frame['id'].astype(str)
        frames[split] = frame
        lengths = np.array([len(ids) for ids in tokenizer(frame.text.tolist(), truncation=False)['input_ids']])
        audit[split] = {
            'rows': len(frame), 'unique_ids': int(frame.id.nunique()),
            'unique_texts': int(frame.text.nunique()), 'class_counts': frame.label.value_counts().to_dict(),
            'token_length_mean': float(lengths.mean()), 'token_length_max': int(lengths.max()),
            'truncated_at_64': int((lengths > 64).sum()),
            'fingerprint': dataset._fingerprint,
        }
    for left, right in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]:
        a, b = frames[left], frames[right]
        audit[f'{left}_{right}_overlap'] = {
            'ids': len(set(a.id) & set(b.id)),
            'exact_texts': len(set(a.text) & set(b.text)),
            'normalized_texts': len(set(a.text.str.lower().str.strip()) & set(b.text.str.lower().str.strip())),
        }
    test = frames['test']
    majority = frames['train'].label.value_counts().idxmax()
    audit['majority_baseline'] = {'class': majority, 'test_accuracy': float((test.label == majority).mean())}
    rows = []
    correct = {}
    for name in ['scratch', 'frozen', 'finetune', 'frozen_cls']:
        run = out.parent / name
        metrics = json.loads((run / 'metrics.json').read_text())
        pred = pd.read_csv(run / 'predictions.csv', dtype={'id': str})
        assert len(pred) == len(test) and pred.id.is_unique
        assert set(pred.id) == set(test.id)
        merged = test[['id', 'text', 'label']].merge(pred, on='id', validate='one_to_one', suffixes=('_data', ''))
        assert (merged.label_data == merged.label).all()
        assert set(merged.pred) <= set(SCENARIOS)
        acc = accuracy_score(merged.label, merged.pred)
        assert abs(acc - metrics['test_acc']) < 1e-6
        assert metrics['config']['fast'] is False
        assert metrics['config']['epochs'] == 10
        for key in ['train_loss', 'val_loss', 'val_acc']:
            assert len(metrics[key]) == 10 and np.isfinite(metrics[key]).all()
        macro = f1_score(merged.label, merged.pred, labels=SCENARIOS, average='macro')
        seen = merged.text.isin(set(frames['train'].text))
        correct[name] = (merged.label == merged.pred).to_numpy()
        rows.append({'run': name, 'test_accuracy': acc, 'macro_f1': macro,
                     'final_val_accuracy': metrics['val_acc'][-1],
                     'test_accuracy_unseen_text': float((merged.loc[~seen, 'label'] == merged.loc[~seen, 'pred']).mean()),
                     'test_unseen_count': int((~seen).sum()),
                     'seconds': metrics['training_time_sec'], 'trainable_params': metrics['num_trainable_params']})
        report = classification_report(merged.label, merged.pred, labels=SCENARIOS, output_dict=True, zero_division=0)
        pd.DataFrame(report).T.to_csv(out / f'{name}_classes.csv')
        errors = merged.loc[merged.label != merged.pred, ['id', 'text', 'label', 'pred']]
        errors.to_csv(out / f'{name}_errors.csv', index=False)
        pairs = errors.groupby(['label', 'pred']).size().sort_values(ascending=False)
        pairs.rename('count').to_csv(out / f'{name}_confusions.csv')
    summary = pd.DataFrame(rows)
    summary.to_csv(out / 'summary.csv', index=False)
    rng = np.random.default_rng(42)
    intervals = {}
    for name, result in correct.items():
        draws = rng.integers(0, len(result), size=(2000, len(result)))
        intervals[name] = np.quantile(result[draws].mean(1), [.025, .975]).tolist()
    delta = correct['finetune'].astype(float) - correct['frozen'].astype(float)
    draws = rng.integers(0, len(delta), size=(2000, len(delta)))
    intervals['finetune_minus_frozen'] = np.quantile(delta[draws].mean(1), [.025, .975]).tolist()
    audit['bootstrap_95_percent_intervals'] = intervals
    audit['bootstrap_note'] = 'Resampling test examples, 2000 repetitions; not variation across training seeds.'
    audit['environment'] = {'python': platform.python_version(), 'gpu': torch.cuda.get_device_name(0),
                            **{p: version(p) for p in ['torch', 'transformers', 'datasets', 'numpy', 'matplotlib', 'scikit-learn']}}
    (out / 'data_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    fig, ax = plt.subplots(figsize=(8, 4.5), layout='constrained')
    positions = np.arange(len(summary))
    ax.bar(positions - .18, summary.test_accuracy, width=.36, label='Accuracy')
    ax.bar(positions + .18, summary.macro_f1, width=.36, label='Macro F1')
    ax.axhline(audit['majority_baseline']['test_accuracy'], linestyle='--', color='gray', label='Majority baseline')
    ax.set_xticks(positions, ['Scratch', 'Frozen mean', 'Finetune', 'Frozen CLS'])
    ax.set_ylim(0, 1)
    ax.set_ylabel('Test score')
    ax.set_title('MASSIVE ru: 2,974 test examples')
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.13), ncol=3, frameon=False)
    ax.grid(axis='y', alpha=.2)
    fig.savefig(out / 'comparison.png', dpi=160)
    plt.close(fig)
    print('Проверены четыре запуска: все 2 974 test id присутствуют, accuracy совпадает.')
    print('Сводные метрики: results/nlp/analysis/summary.csv')
    print('Train/test: 167 общих уникальных текстов. Подробности в data_audit.json.')


if __name__ == '__main__':
    main()
