import argparse
import csv
from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from importlib import import_module
from pathlib import Path
from typing import Any

import cv2
import yaml
import zstandard

capnp: Any = import_module("capnp")

CEREAL = Path(__file__).parent / "cereal"
TYPES = {"userBookmark": "bookmark"}
GPS = {"gpsLocation", "gpsLocationExternal"}
MPH = 2.23694


@dataclass
class Annotation:
    type: str
    time: float
    frame: int
    speed: int | None = None
    latitude: float | None = None
    longitude: float | None = None


def read_logs(folder: str | Path) -> Iterator:
    schema = capnp.load(str(CEREAL / "log.capnp"), imports=[str(CEREAL)])
    for path in sorted(Path(folder).glob("*_rlog.zst")):
        with open(path, "rb") as file:
            data = zstandard.ZstdDecompressor().stream_reader(file).read()
        yield from schema.Event.read_multiple_bytes(data)


def video_info(video: str | Path) -> tuple[float, int]:
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    return fps, frame_count


def extract(video: str | Path, logs: str | Path) -> tuple[list[Annotation], list[tuple]]:
    fps, frame_count = video_info(video)

    frames, gps, moving, marks = [], [], [], []
    limit = None
    for event in read_logs(logs):
        kind = event.which()
        if kind == "narrowRoadEncodeIdx":
            frames.append(event.narrowRoadEncodeIdx.timestampSof)
        elif kind in GPS:
            location = getattr(event, kind)
            if location.hasFix:
                gps.append((event.logMonoTime, location.latitude, location.longitude))
                if location.speed >= 1:  # the heading is unreliable when stopped
                    moving.append((*gps[-1], location.bearingDeg))
        elif kind in TYPES:
            marks.append((event.logMonoTime, TYPES[kind], None))
        elif kind == "carStateSP":
            speed = round(event.carStateSP.speedLimit * MPH)
            if speed and limit is not None and speed != limit:
                marks.append((event.logMonoTime, "honda_speed_limit", speed))
            limit = speed

    if len(frames) != frame_count:
        raise ValueError(f"The video has {frame_count} frames but the logs have {len(frames)}.")

    frames.sort()
    marks.sort(key=lambda mark: mark[0])
    annotations = []
    for time, kind, speed in marks:
        frame = bisect_right(frames, time) - 1
        if frame < 0:
            continue
        annotation = Annotation(kind, round(frame / fps, 2), frame, speed)
        if gps:
            _, annotation.latitude, annotation.longitude = min(gps, key=lambda point: abs(point[0] - time))
        annotations.append(annotation)

    track = []
    for time, latitude, longitude, heading in sorted(moving):
        frame = bisect_right(frames, time) - 1
        if frame >= 0:
            track.append((frame, round(latitude, 7), round(longitude, 7), round(heading, 1)))
    return annotations, track


def save(video: str | Path, annotations: list[Annotation]) -> Path:
    video = Path(video)
    items = [{k: v for k, v in asdict(a).items() if v is not None} for a in annotations]
    data = {"video": video.name, "fps": video_info(video)[0], "annotations": items}
    output = video.with_name(f"{video.stem}_annotations.yaml")
    output.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return output


def save_gps(video: str | Path, track: list[tuple]) -> Path:
    video = Path(video)
    output = video.with_name(f"{video.stem}_gps.csv")
    with open(output, "w", newline="", encoding="utf-8") as file:
        rows = csv.writer(file, lineterminator="\n")
        rows.writerow(["frame", "latitude", "longitude", "heading"])
        rows.writerows(track)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Save the annotations of a drive video as YAML.")
    parser.add_argument("video", type=Path)
    parser.add_argument("logs", type=Path)
    args = parser.parse_args()

    annotations, track = extract(args.video, args.logs)
    output = save(args.video, annotations)
    print(f"Saved {len(annotations)} annotations to {output}")
    output = save_gps(args.video, track)
    print(f"Saved {len(track)} GPS points to {output}")


if __name__ == "__main__":
    main()
