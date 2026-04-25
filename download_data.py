#!/usr/bin/env python3
"""Download metadata_code.zip from SharePoint to /root/autodl-tmp/zips/."""
import os
import subprocess

OUT_DIR = "/root/autodl-tmp/zips"
os.makedirs(OUT_DIR, exist_ok=True)

METADATA_ZIP_URL = "https://australiaeast1-mediap.svc.ms/transform/zip?cs=fFNQTw"
METADATA_ZIP_NAME = "metadata_code.zip"
METADATA_HEADERS = [
    "accept: text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7",
    "accept-language: zh-CN,zh;q=0.9",
    "cache-control: max-age=0",
    "content-type: application/x-www-form-urlencoded",
    "origin: https://unisyd-my.sharepoint.com",
    "priority: u=0, i",
    'sec-ch-ua: "Google Chrome";v="147", "Not.A/Brand";v="8", "Chromium";v="147"',
    "sec-ch-ua-mobile: ?0",
    'sec-ch-ua-platform: "Windows"',
    "sec-fetch-dest: iframe",
    "sec-fetch-mode: navigate",
    "sec-fetch-site: cross-site",
    "sec-fetch-storage-access: active",
    "upgrade-insecure-requests: 1",
    "user-agent: Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/147.0.0.0 Safari/537.36",
]
METADATA_DATA_RAW = (
    "zipFileName=metadata_code.zip"
    "&guid=f8556733-6cae-4c38-be7b-a695ee919a64"
    "&provider=spo"
    "&files=%7B%22items%22%3A%5B%7B%22name%22%3A%22metadata_code%22%2C%22size%22%3A0%2C%22docId%22%3A%22https%3A%2F%2Funisyd-my.sharepoint.com%3A443%2F_api%2Fv2.0%2Fdrives%2Fb%21ILB_3Fm-hkCLkaOrh4Q0nXLSe5uPq_RMnbICsB55P5zUsZbWByOlTLf5RgzqN77d%2Fitems%2F01CTBAD4A2O56NHLCBYRHIJ4EBABDSIMC6%3Fversion%3DPublished%26access_token%3Dv1.eyJzaXRlaWQiOiJkYzdmYjAyMC1iZTU5LTQwODYtOGI5MS1hM2FiODc4NDM0OWQiLCJhdWQiOiIwMDAwMDAwMy0wMDAwLTBmZjEtY2UwMC0wMDAwMDAwMDAwMDAvdW5pc3lkLW15LnNoYXJlcG9pbnQuY29tQDgyYjNlMzdlLTgxNzEtNDg1ZC1iMTBiLTM4ZGFlN2VkMTRhOCIsImV4cCI6IjE3NzY3OTQ0MDAifQ.CiMKCXNoYXJpbmdpZBIWMUphWFZSQ3JFRVNGUWdNL3N4SThQZwoICgNzdHASAXQKCgoEc25pZBICMzMSBgjYnzwQARoPMTU5LjE5Ni4xNjkuMjA5IhRtaWNyb3NvZnQuc2hhcmVwb2ludCosWjZ0amVwWUdtbGNwM1BMMmg5RHNtalBYbFJmeHRRbDNPM1NaUlExbFh0cz0wdDgBShBoYXNoZWRwcm9vZnRva2VuYgR0cnVlckswaC5mfG1lbWJlcnNoaXB8dXJuJTNhc3BvJTNhdGVuYW50YW5vbiM3ZjEyNDhjZC1mOTk5LTQzZmItYjllNS01NmUyZmNmMWI1ZDB6ATDCAUswIy5mfG1lbWJlcnNoaXB8dXJuJTNhc3BvJTNhdGVuYW50YW5vbiM3ZjEyNDhjZC1mOTk5LTQzZmItYjllNS01NmUyZmNmMWI1ZDA.nPXVfbydmNgcj5KqX4YpEqaUfC8GQPRT0f6LCv5ipDA%22%2C%22isFolder%22%3Atrue%7D%5D%7D"
    "&oAuthToken="
    "&pacToken="
)


def run_cmd(cmd):
    ret = subprocess.run(cmd)
    return ret.returncode


metadata_out = os.path.join(OUT_DIR, METADATA_ZIP_NAME)
if os.path.exists(metadata_out) and os.path.getsize(metadata_out) > 1024:
    print(f"[skip] {METADATA_ZIP_NAME} already exists")
else:
    print(f"[downloading] {METADATA_ZIP_NAME} ...")
    cmd = ["curl", METADATA_ZIP_URL, "-L", "--progress-bar", "-o", metadata_out]
    for h in METADATA_HEADERS:
        cmd.extend(["-H", h])
    cmd.extend(["--data-raw", METADATA_DATA_RAW])
    code = run_cmd(cmd)
    if code != 0:
        print(f"[ERROR] {METADATA_ZIP_NAME} failed (exit {code})")
    else:
        size = os.path.getsize(metadata_out)
        print(f"[done] {METADATA_ZIP_NAME}  {size/1024/1024:.1f} MB")

print("\nAll done. Now extract:")
print(f"  cd {OUT_DIR} && mkdir -p ../Data")
print(f"  unzip -o {METADATA_ZIP_NAME} -d ../Data/")
