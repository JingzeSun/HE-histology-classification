from pathlib import Path
from remotezip import RemoteZip

# 1. 把这个 URL 替换成 10x 页面上 "Xenium Output Bundle (full)" 那个下载链接
#    在 dataset 页面 Right-click → Copy link address (Replicate 1 的)
ZIP_URL = "https://s3-us-west-2.amazonaws.com/10x.files/samples/xenium/1.0.2/Xenium_V1_FFPE_Human_Breast_IDC_Big_1/Xenium_V1_FFPE_Human_Breast_IDC_Big_1_outs.zip"

OUT = Path("Data/xenium_rep1")
OUT.mkdir(parents=True, exist_ok=True)

# 2. 这些是必需的（一定下）
NEEDED = [
    "cell_feature_matrix.h5",   # cell × gene HDF5
    "cells.csv.gz",             # cell_id + 坐标
    "gene_panel.json",          # gene 名字
]

# 3. 这些是 optional（备份用，cell × gene 的另一种格式）
OPTIONAL = [
    "cell_feature_matrix/barcodes.tsv.gz",
    "cell_feature_matrix/features.tsv.gz",
    "cell_feature_matrix/matrix.mtx.gz",
    "cells.parquet",
]

with RemoteZip(ZIP_URL) as rz:
    all_names = rz.namelist()
    print(f"ZIP contains {len(all_names)} files (total uncompressed size unknown)")

    def fuzzy_match(target: str):
        # 用 endswith 处理可能的路径前缀
        return [n for n in all_names if n.endswith(target)]

    for f in NEEDED:
        matches = fuzzy_match(f)
        if not matches:
            print(f"  ✗ MISSING: {f}")
            continue
        path_in_zip = matches[0]
        print(f"  ✓ {f}: extracting {path_in_zip}...")
        rz.extract(path_in_zip, path=str(OUT))
        # remotezip 解压时保留 ZIP 内的目录结构 — 把它移到 OUT 根下
        extracted = OUT / path_in_zip
        if extracted != OUT / Path(f).name:
            target = OUT / Path(f).name
            extracted.rename(target)
            # 清理空目录
            try:
                extracted.parent.rmdir()
            except OSError:
                pass
        print(f"    saved to {OUT / Path(f).name}")

    print("\nOptional files (skip if missing):")
    for f in OPTIONAL:
        matches = fuzzy_match(f)
        if not matches:
            print(f"  - skipped {f} (not found)")
            continue
        rz.extract(matches[0], path=str(OUT))
        print(f"  ✓ {f}")
