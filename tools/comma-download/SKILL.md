---
name: comma-download
description: Download a comma drive (route), join its clips into one video per camera, crop it, and make the annotations file. Use when the user gives a comma route or a connect.comma.ai link.
---

# Download a comma drive

## Ask for

- The route, such as `<dongle_id>/<route_id>`. A number after it is usually a segment, not part of the route.
- A name for the drive, such as `day` or `night`.
- Where to crop, if anywhere.

The route must be public, and its full-quality files must be uploaded in Connect.

## 1. Check what is uploaded

Get `https://api.comma.ai/v1/route/<dongle_id>%7C<route_id>/files`. It returns lists of links, one link per one-minute segment.

| Key | File | Use |
|---|---|---|
| `cameras` | `fcamera.hevc` | Road video |
| `ecameras` | `ecamera.hevc` | Wide video |
| `logs` | `rlog.zst` | Full logs |
| `qcameras`, `qlogs` | previews | Only to see how long the drive is |

Compare the segment numbers. If full-quality segments are missing, tell the user. Never fill gaps with previews: they are too blurry to read signs.

## 2. Download

- Tell the user the total size first, then download to a temporary folder.
- Name files by segment number with leading zeros (`004.hevc`), so they sort correctly.
- Check each file's size against the server. The links expire, so get the list again if one fails.

## 3. Join

The `.hevc` files are raw video. Join them in order, then set the frame rate, which is 20:

```
cat road/*.hevc > road.hevc
ffmpeg -f hevc -framerate 20 -i road.hevc -c copy -tag:v hvc1 road.mp4
```

Do the same for the wide camera. Keep one video per camera.

## 4. Crop

- Cut with `-ss <seconds>` before `-i` and `-c copy`. This keeps full quality but must land on a keyframe, which is usually every whole second. Round down.
- Cut both videos at the same point.
- Delete logs from before the crop. In the log containing the crop, keep `initData` and everything from the first kept frame on. Find that frame's time in `narrowRoadEncodeIdx` (`segmentId` is the frame number within the segment, `timestampSof` is its time).
- The last log may be cut off. If it has fewer frames than the video, remove its broken last entry and trim the end of both videos to match.

## 5. Save

```
data/drive/<name>/
  road.mp4
  wide.mp4
  logs/<segment>_rlog.zst
```

Use three digits for `<segment>`. Then, from the project folder, run:

```
python tools/annotations.py data/drive/<name>/road.mp4 data/drive/<name>/logs
```

## 6. Check

- Each video has the same number of frames as the logs. `annotations.py` stops if the road video doesn't.
- The first frame matches the crop point the user asked for.
- Both videos play to the end without errors.

Report what was saved, what is missing, and anything trimmed. Logs and annotations contain GPS, so make sure git ignores `data/drive` before committing.
