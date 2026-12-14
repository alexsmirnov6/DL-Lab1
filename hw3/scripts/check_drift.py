"""Проверка B1 на независимом референсе и нескольких синтетических потоках."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from bonus.b1_drift import DriftDetector, SyntheticDriftStream


def main():
    torch.set_num_threads(2)
    out = Path('results/nlp/drift')
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    examples = {}
    for seed in range(20):
        generator = SyntheticDriftStream(d=8, seed=seed)
        reference = generator._sample_gmm(300, generator._means, generator._stds,
                                         generator._weights, torch.Generator().manual_seed(seed + 1000))
        for kind in ['stationary', 'mean_shift', 'variance_change', 'component_swap']:
            stream, change = generator.generate(300 if kind != 'stationary' else 600,
                                               300 if kind != 'stationary' else 0,
                                               drift_type='mean_shift' if kind == 'stationary' else kind)
            for metric in ['mmd', 'cosine', 'swd']:
                kwargs = {'seed': 42} if metric == 'swd' else {}
                detector = DriftDetector(metric=metric, window_size=50, step=10, metric_kwargs=kwargs)
                detector.fit(reference)
                result = detector.detect(stream)
                starts = np.arange(len(result['distances'])) * 10
                ends = starts + 49
                hits = np.asarray(result['distances']) > result['threshold']
                false_alarm = bool(hits[ends < change].any())
                after = ends[(ends >= change) & hits]
                rows.append({'seed': seed, 'scenario': kind, 'metric': metric,
                             'false_alarm_before_change': false_alarm,
                             'detected_after_change': bool(len(after)),
                             'delay_samples': int(after[0] - change) if len(after) else None})
                if seed == 0 and metric == 'mmd':
                    examples[kind] = {'end_indices': ends.tolist(), 'change': change, **result}
    frame = pd.DataFrame(rows)
    frame.to_csv(out / 'trials.csv', index=False)
    summary = frame.groupby(['scenario', 'metric']).agg(
        false_alarm_rate=('false_alarm_before_change', 'mean'),
        detection_rate=('detected_after_change', 'mean'), median_delay=('delay_samples', 'median'))
    summary.to_csv(out / 'summary.csv')
    (out / 'examples.json').write_text(json.dumps(examples, indent=2), encoding='utf-8')
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
    for ax, (kind, result) in zip(axes.flat, examples.items()):
        ax.plot(result['end_indices'], result['distances'], label='MMD squared')
        ax.axhline(result['threshold'], color='tab:red', linestyle='--', label='Threshold')
        if kind != 'stationary':
            ax.axvline(result['change'], color='gray', linestyle=':', label='Distribution change')
        ax.set_title(kind.replace('_', ' ').capitalize())
        ax.set_xlabel('Last sample in window (zero-based index)')
        ax.set_ylabel('Distance')
        ax.grid(alpha=.2)
    handles, labels = axes.flat[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=3, frameon=False)
    fig.savefig(out / 'drift_examples.png', dpi=160)
    plt.close(fig)
    print(summary.to_string())


if __name__ == '__main__':
    main()
