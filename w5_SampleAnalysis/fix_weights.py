import pandas as pd
import numpy as np
import os

split_dir = 'h_data_splits'
df_train = pd.read_csv(os.path.join(split_dir, 'train.csv'))

flat_counts = df_train['flat_label'].value_counts().sort_index()
flat_weights = 1.0 / flat_counts
flat_weights = flat_weights / flat_weights.mean()
pd.DataFrame({'label': flat_counts.index, 'weight': flat_weights.values}).to_csv(
    os.path.join(split_dir, 'weights_flat.csv'), index=False)
print('weights_flat.csv done')

l1_counts = df_train['l1_label'].value_counts().sort_index()
l1_weights = 1.0 / l1_counts
l1_weights = l1_weights / l1_weights.mean()
pd.DataFrame({'label': l1_counts.index, 'weight': l1_weights.values}).to_csv(
    os.path.join(split_dir, 'weights_l1.csv'), index=False)
print('weights_l1.csv done')

for lineage in ['Immune', 'Stromal', 'Tumor']:
    sub = df_train[df_train['lineage'] == lineage]
    counts = sub['l2_label'].value_counts().sort_index()
    weights = 1.0 / counts
    weights = weights / weights.mean()
    pd.DataFrame({'label': counts.index, 'weight': weights.values}).to_csv(
        os.path.join(split_dir, f'weights_l2_{lineage}.csv'), index=False)
    print(f'weights_l2_{lineage}.csv done')
