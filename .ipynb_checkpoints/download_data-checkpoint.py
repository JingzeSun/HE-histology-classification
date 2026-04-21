#!/usr/bin/env python3
"""Download all 20 cell-type zip files from SharePoint to /root/autodl-tmp/zips/"""
import os
import subprocess

DRIVE_ID = "b!ILB_3Fm-hkCLkaOrh4Q0nXLSe5uPq_RMnbICsB55P5zUsZbWByOlTLf5RgzqN77d"
TOKEN = (
    "v1.eyJzaXRlaWQiOiJkYzdmYjAyMC1iZTU5LTQwODYtOGI5MS1hM2FiODc4NDM0OWQiLCJhdWQiOiIwMDAwMDAwMy0w"
    "MDAwLTBmZjEtY2UwMC0wMDAwMDAwMDAwMDAvdW5pc3lkLW15LnNoYXJlcG9pbnQuY29tQDgyYjNlMzdlLTgxNzEtNDg1"
    "ZC1iMTBiLTM4ZGFlN2VkMTRhOCIsImV4cCI6IjE3NzY2OTcyMDAifQ.CiMKCXNoYXJpbmdpZBIWZUJwdTNIS3pMRWFQ"
    "NVdMYjZlU3g0dwoICgNzdHASAXQKCgoEc25pZBICMzMSBgiinzwQARoPMTU5LjE5Ni4xNjkuMjA5IhRtaWNyb3NvZnQu"
    "c2hhcmVwb2ludCosWjZ0amVwWUdtbGNwM1BMMmg5RHNtalBYbFJmeHRRbDNPM1NaUlExbFh0cz0wdDgBShBoYXNoZWRw"
    "cm9vZnRva2VuYgR0cnVlckswaC5mfG1lbWJlcnNoaXB8dXJuJTNhc3BvJTNhdGVuYW50YW5vbiM3ZjEyNDhjZC1mOTk5"
    "LTQzZmItYjllNS01NmUyZmNmMWI1ZDB6ATDCAUswIy5mfG1lbWJlcnNoaXB8dXJuJTNhc3BvJTNhdGVuYW50YW5vbiM3"
    "ZjEyNDhjZC1mOTk5LTQzZmItYjllNS01NmUyZmNmMWI1ZDA.L0OS43hyCk978tc7ttF4AGRoVYSK-MsK2B7UuZPdw5k"
)

# (filename, SharePoint item ID)
FILES = [
    ("Mast_Cells.zip",               "01CTBAD4CU2YMS2UR3IVHKHNEMFNONPLQZ"),
    ("LAMP3+_DCs.zip",               "01CTBAD4DFE7WX4LJTT5FIPAPM2YLEMQF2"),
    ("IRF7+_DCs.zip",                "01CTBAD4E2NJUDIW7KJVEINELND5N4ZUHK"),
    ("T_Cell_and_Tumor_Hybrid.zip",  "01CTBAD4B4W3DAWEZN3ZFK7ANLXEDFVCGY"),
    ("Stromal_and_T_Cell_Hybrid.zip","01CTBAD4D6UWCQ5LYUWZCZWNOEJEDJS2QK"),
    ("Perivascular-Like.zip",        "01CTBAD4H7B4NIF7WKINGKR244C4T4DJSK"),
    ("Macrophages_2.zip",            "01CTBAD4BWWIULG3FZEVFYQTJVOZIAKJJX"),
    ("Myoepi_KRT15+.zip",            "01CTBAD4EVMDJTQ5CZNNGZDID7UFMMCCQV"),
    ("Prolif_Invasive_Tumor.zip",    "01CTBAD4FBEZ3GAOLZUBBL6AXJQWIXW6WJ"),
    ("B_Cells.zip",                  "01CTBAD4EFEZYLHHR5UVDYE4WZPC7AIFIY"),
    ("CD8+_T_Cells.zip",             "01CTBAD4CGG7C7URDR3NEITWDEAYUXDRSU"),
    ("Myoepi_ACTA2+.zip",            "01CTBAD4DFJNGAVVM7EFBYT32VFHSJV5I2"),
    ("Unlabeled.zip",                "01CTBAD4EHWVF6NBRXKJBZMYEYWZGSVWHW"),
    ("CD4+_T_Cells.zip",             "01CTBAD4GS375A67M4VVDKTWOW74J6F7UK"),
    ("Endothelial.zip",              "01CTBAD4GTKWXTEMFWTZEZONCNMZ5E5GHF"),
    ("Macrophages_1.zip",            "01CTBAD4FWLICGC2BDBBD2FQXGOOAJ5NLA"),
    ("DCIS_2.zip",                   "01CTBAD4CX54W5LUFL65D2I5PSSA6QSNBL"),
    ("DCIS_1.zip",                   "01CTBAD4G77ETAVRG7XVAK2XRT3BZUNUAI"),
    ("Invasive_Tumor.zip",           "01CTBAD4BXNKFYAKXXFFC3W2WWSWTDLTDM"),
    ("Stromal.zip",                  "01CTBAD4HJ4SNTRH4RCNH32LDXSEPNBJK3"),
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
