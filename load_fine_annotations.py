"""
Downloads wanglab/LUNA25-MedSAM2 (fine nodule annotations, ~4051 files) into the
luna25_challenge dataset dir.

The HF free tier allows 1000 API requests per rolling 5-minute window, and xet
storage costs ~1 token request per file, so a single snapshot_download of 4051
files always trips a 429 partway through. snapshot_download is resumable (files
already on disk are skipped), so we simply retry: each pass fetches what the
quota allows, then sleeps out the window and picks up where it left off.
"""

import time

from huggingface_hub import snapshot_download
from huggingface_hub.errors import HfHubHTTPError

LOCAL_DIR = "/nas-ctm01/datasets/public/medical_datasets/lung_ct_datasets/luna25_challenge/LUNA25-MedSAM2-fine-nodule"

QUOTA_WINDOW_S = 300  # HF free tier: 1000 requests / 5 min
MAX_PASSES = 20

for attempt in range(1, MAX_PASSES + 1):
    try:
        local_path = snapshot_download(
            repo_id="wanglab/LUNA25-MedSAM2",
            repo_type="dataset",
            local_dir=LOCAL_DIR,
            max_workers=4,  # smaller burst -> quota drains more evenly
        )
    except HfHubHTTPError as e:
        if e.response is None or e.response.status_code != 429:
            raise
        print(f"[pass {attempt}] hit HF rate limit; sleeping {QUOTA_WINDOW_S}s to let the quota reset",
              flush=True)
        time.sleep(QUOTA_WINDOW_S)
        continue
    print(f"Dataset downloaded to a specific folder: {local_path}")
    break
else:
    raise SystemExit(f"still incomplete after {MAX_PASSES} passes; rerun to resume")
