import pandas as pd
import numpy as np
import os

split_dir = 'h_data_splits'
df_train = pd.read_csv(os.path.join(split_dir, 'train.csv'))
label_map = pd.read_csv(os.path.join(split_dir, 'label_map_flat.csv'))

print("Label map columns:", label_map.columns.tolist())
print(label_map.head())
print("\nflat_label value counts:")
print(df_train['flat_label'].value_counts().sort_index())
