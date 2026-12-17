# Parking Lot Monitoring

Parking-space detection and CCTV inference scripts using Ultralytics YOLO.

## Camera source

The CCTV scripts use webcam index `0` by default. To use an RTSP camera, set
`PARKING_RTSP_URL` before starting a script. Keep camera credentials out of
source files and do not commit them.

PowerShell example:

```powershell
$env:PARKING_RTSP_URL = "rtsp://camera-host:554/stream"
python cctv_stream.py
```

## Dataset

The dataset and its license/attribution information are in `data/`. The trained
parking detector is in `models/parking_lot_best.pt`.
