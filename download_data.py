#!/usr/bin/env python3
"""Download all 20 cell-type zip files from SharePoint to /root/autodl-tmp/zips/"""
import os
import subprocess

DRIVE_ID = "b!ILB_3Fm-hkCLkaOrh4Q0nXLSe5uPq_RMnbICsB55P5zUsZbWByOlTLf5RgzqN77d"
TOKEN = (
    "v1.eyJzaXRlaWQiOiJkYzdmYjAyMC1iZTU5LTQwODYtOGI5MS1hM2FiODc4NDM0OWQiLCJhdWQiOiIwMDAwMDAwMy0w"
    "MDAwLTBmZjEtY2UwMC0wMDAwMDAwMDAwMDAvdW5pc3lkLW15LnNoYXJlcG9pbnQuY29tQDgyYjNlMzdlLTgxNzEtNDg1"
    "ZC1iMTBiLTM4ZGFlN2VkMTRhOCIsImV4cCI6IjE3NzY3Mjk2MDAifQ.CiMKCXNoYXJpbmdpZBIWZUJwdTNIS3pMRWFQ"
    "NVdMYjZlU3g0dwoICgNzdHASAXQKCgoEc25pZBICMzMSBgi0nzwQARoPMTU5LjE5Ni4xNjkuMjA5IhRtaWNyb3NvZnQu"
    "c2hhcmVwb2ludCosWjZ0amVwWUdtbGNwM1BMMmg5RHNtalBYbFJmeHRRbDNPM1NaUlExbFh0cz0wdDgBShBoYXNoZWRw"
    "cm9vZnRva2VuYgR0cnVlckswaC5mfG1lbWJlcnNoaXB8dXJuJTNhc3BvJTNhdGVuYW50YW5vbiM3ZjEyNDhjZC1mOTk5"
    "LTQzZmItYjllNS01NmUyZmNmMWI1ZDB6ATDCAUswIy5mfG1lbWJlcnNoaXB8dXJuJTNhc3BvJTNhdGVuYW50YW5vbiM3"
    "ZjEyNDhjZC1mOTk5LTQzZmItYjllNS01NmUyZmNmMWI1ZDA.-VYYcuprkDM1SpuGVHXyGwy8ZAOeG8OxKF69ZQlJ67s"
)

# (filename, SharePoint item ID) — remaining 8 files
FILES = [
    ("Invasive_Tumor.zip",           "01CTBAD4BXNKFYAKXXFFC3W2WWSWTDLTDM"),  # 2.75 GB
    ("DCIS_1.zip",                   "01CTBAD4G77ETAVRG7XVAK2XRT3BZUNUAI"),  # 1.03 GB
    ("DCIS_2.zip",                   "01CTBAD4CX54W5LUFL65D2I5PSSA6QSNBL"),  # 932 MB
    ("Macrophages_1.zip",            "01CTBAD4FWLICGC2BDBBD2FQXGOOAJ5NLA"),  # 923 MB
    ("Endothelial.zip",              "01CTBAD4GTKWXTEMFWTZEZONCNMZ5E5GHF"),  # 731 MB
    ("CD4+_T_Cells.zip",             "01CTBAD4GS375A67M4VVDKTWOW74J6F7UK"),  # 656 MB
    ("Unlabeled.zip",                "01CTBAD4EHWVF6NBRXKJBZMYEYWZGSVWHW"),  # 644 MB
    ("CD8+_T_Cells.zip",             "01CTBAD4CGG7C7URDR3NEITWDEAYUXDRSU"),  # 550 MB
]

OUT_DIR = "/root/autodl-tmp/zips"
os.makedirs(OUT_DIR, exist_ok=True)

BASE = f"https://unisyd-my.sharepoint.com:443/_api/v2.0/drives/{DRIVE_ID}/items"

for filename, item_id in FILES:
    out_path = os.path.join(OUT_DIR, filename)
    if os.path.exists(out_path) and os.path.getsize(out_path) > 1024:
        print(f"[skip] {filename} already exists")
        continue
    url = f"{BASE}/{item_id}/content?access_token={TOKEN}"
    print(f"[downloading] {filename} ...")
    ret = subprocess.run(
        ["curl", "-L", "--progress-bar", "-o", out_path, url]
    )
    if ret.returncode != 0:
        print(f"[ERROR] {filename} failed (exit {ret.returncode})")
    else:
        size = os.path.getsize(out_path)
        print(f"[done] {filename}  {size/1024/1024:.1f} MB")

print("\nAll done. Now extract:")
print(f"  cd {OUT_DIR} && mkdir -p ../Data")
print(f"  for f in *.zip; do unzip -o \"$f\" -d ../Data/; done")
