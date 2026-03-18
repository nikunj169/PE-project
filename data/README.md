# Data Directory

## Getting the Zanbil.ir Dataset

1. Go to:  
   https://www.kaggle.com/datasets/eliasdabbas/web-server-access-logs

2. Click **Download** (requires a free Kaggle account).

3. Extract the archive. You should get files like:
   ```
   access.log
   access.log.1
   access.log.2.gz
   access.log.3.gz
   …
   ```

4. Place **all** of these files directly into this `data/` folder.

## What the data looks like

Standard Apache combined log format (one request per line):

```
5.10.85.86 - - [27/Jun/2019:00:00:00 +0330] "GET /image/61893/productModel/150x150 HTTP/1.1" 200 1651 "-" "Mozilla/5.0 ..."
```

Fields: `client_ip  -  -  [timestamp]  "request"  status  bytes  "referer"  "user-agent"`

## Quick stats (full dataset)

| Property | Value |
|---|---|
| Total log lines | ~20 million |
| Uncompressed size | ~3.3 GB |
| Date range | June 2019 |
| Timezone | +0330 (Tehran) |
| Unique IPs | >300 k |

## Partial / fast run

If you just want a quick test with a subset, pass `max_files=1` to `load_zanbil_logs()`
in `scripts/run.py` — it will process only `access.log` (the most recent file).
