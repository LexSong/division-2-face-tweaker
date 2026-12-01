"""Check each new clip, then measure every frame of the clips that pass and
cache the results.

Per frame this stores the slider values read from the panel, and two
embeddings of the best face that bareface's SCRFD finds: ArcFace, and FaRL of
the whole head. Later steps then run
on these files in seconds instead of decoding video.

Recordings sit in one folder per head type, named Head00 to Head19, under
the NVIDIA app's folder for the game. The folder name gives the head type, so
clips keep the names the NVIDIA app gives them. The feature cache mirrors that:
each clip in a head folder has exactly one <features>/HeadNN/<clip name>.npz.
A new clip is one in a head folder without a cache file. Earlier extractions
are reused. A clip left outside the head folders gets a warning, so it can be
moved into one. The last step reports each clip or cache file that breaks the
mirror, and moves nothing.

A first pass reads three frames per new clip, so it reports in seconds,
before minutes of extraction. It reads the slider values half a second after
the start, in the middle, and half a second before the end, and prints each
clip's length and its setting, or its problem. A clip passes only if all
three agree, because the sliders must not move while recording, and if it is
long enough. A control clip, every slider at 6, must cover two idle loops,
other clips one. A clip with a problem gets no file. At the end of the run
it moves to <recordings>/.bad_clips/HeadNN/, so it stops showing up on each
run.

A scrolled slider panel is a problem, because its rows are then not the first
9 sliders. The first pass finds it if it shows in one of its three frames,
and extraction finds it in any other frame. A clip that
src/face_tweaker/clip_features.py does not count is a problem too, and
extraction finds it before it writes the clip's file.

After extraction, each new clip is compared with every head's control clip,
to catch a clip recorded into the wrong head folder. src/face_tweaker/
control_check.py says how. Such a clip moves to <recordings>/.bad_clips/HeadNN/,
and its features file to <features>/.bad_clips/HeadNN/. Its extraction took
minutes, so to put it right, move both into the right head folders. If the
misplaced clip is a new head's control clip, the head's other new clips move
too, so move them back. scripts/check_against_controls.py runs the same check
on every extracted clip, but moves nothing.

Usage: uv run scripts/extract_features.py <recordings_dir> <features_dir>
Writes <features_dir>/HeadNN/<clip name>.npz per accepted clip.
Exits with code 1 if any clip has a problem.
"""

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import as_completed
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path

import cv2
import numpy as np
from bareface.analysis import FaceAnalyzer

from face_tweaker.clip_features import ClipError
from face_tweaker.clip_features import summarize_frames
from face_tweaker.control_check import Controls
from face_tweaker.division2_sliders import SLIDER_NAMES
from face_tweaker.division2_sliders import PanelScrolledError
from face_tweaker.division2_sliders import SliderReadError
from face_tweaker.division2_sliders import read_sliders
from face_tweaker.farl import FaRL
from face_tweaker.farl import crop_head
from face_tweaker.head_features import CONTROL
from face_tweaker.head_features import HEAD_FOLDERS

# Clips in the head folders, relative to the recordings folder.
HEAD_CLIPS = f"{HEAD_FOLDERS}/*.mp4"

# Clips with a problem move here, under the recordings folder, and their
# features files, if any, under the features folder. HEAD_CLIPS and
# HEAD_FOLDERS do not match it, so they are not checked or fitted again.
BAD_CLIPS = ".bad_clips"

# Clips extracted at once. One process takes about 30 ms per frame, and four in
# parallel take about 43 ms each, so four give about 2.8 times the throughput.
WORKERS = 4

# Checks sit this many frames in from each end, half a second at 60 fps, so
# the press that starts or stops the recording does not show.
EDGE_FRAMES = 30

# A clip should cover at least one idle loop, which lasts about 17.6 s.
MIN_SECONDS = 17.0

# A control clip should cover two idle loops, because its frames give the
# head's idle animation axes.
CONTROL_MIN_SECONDS = 2 * MIN_SECONDS


@dataclass
class ClipExtraction:
    """The record of one new clip's extraction. Each step adds the problems it
    finds, and later steps skip a clip with problems. A problem is an expected
    outcome, so it is data here, not an exception: only a bug raises."""

    video: Path
    features: Path  # the clip's features file, which extraction writes
    setting: tuple[int, ...] = ()
    problems: list[str] = field(default_factory=list)


def clip_name(video: Path) -> str:
    return f"{video.parent.name}/{video.name}"


def format_setting(setting: tuple[int, ...]) -> str:
    return " ".join(str(v) for v in setting)


def warn_misplaced(recordings: Path):
    """Print each clip that sits outside the head folders."""
    for video in sorted(recordings.glob("*.mp4")):
        print(f"warning: {video.name} is not in a head folder, so it is not extracted")


def new_clips(recordings: Path, features: Path) -> list[ClipExtraction]:
    """An extraction for each clip without a features file yet."""
    extractions = []
    for video in sorted(recordings.glob(HEAD_CLIPS)):
        out = features / video.parent.name / (video.stem + ".npz")
        if not out.exists():
            extractions.append(ClipExtraction(video, out))
    return extractions


def get_clip_setting(cap: cv2.VideoCapture) -> tuple[int, ...]:
    """The one slider setting that three frames of the clip show. Raises
    SliderReadError when a frame or its sliders cannot be read, or when the
    frames show different settings."""
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    settings = set()
    for frame_no in (EDGE_FRAMES, frames // 2, max(frames - EDGE_FRAMES, 0)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ok, frame = cap.read()
        if not ok:
            raise SliderReadError("unreadable frame")
        settings.add(read_sliders(frame).setting)
    if len(settings) > 1:
        raise SliderReadError("sliders change: " + " | ".join(format_setting(s) for s in sorted(settings)))
    return settings.pop()


def first_pass(extraction: ClipExtraction):
    """Read the clip's setting from three frames, check its length, and print
    one line on it."""
    cap = cv2.VideoCapture(str(extraction.video))
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    seconds = frames / cap.get(cv2.CAP_PROP_FPS)
    try:
        extraction.setting = get_clip_setting(cap)
    except SliderReadError as e:
        extraction.problems.append(str(e))
    cap.release()

    if seconds < MIN_SECONDS:
        extraction.problems.append(f"shorter than {MIN_SECONDS:.0f} s")
    if extraction.setting == CONTROL and seconds < CONTROL_MIN_SECONDS:
        extraction.problems.append(f"control clip shorter than {CONTROL_MIN_SECONDS:.0f} s")

    line = f"{clip_name(extraction.video)} | {seconds:5.1f} s"
    if extraction.problems:
        line += f" | PROBLEM: {', '.join(extraction.problems)}"
    elif extraction.setting == CONTROL:
        line += f" | {format_setting(extraction.setting)} | control clip"
    else:
        line += f" | {format_setting(extraction.setting)} | ok"
    print(line)


def measure(video: Path, out: Path) -> str:
    """Write the per-frame file and return a summary line. Raises
    PanelScrolledError if the panel scrolls, and ClipError if the clip does
    not count."""
    analyzer = FaceAnalyzer()
    farl = FaRL()
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    rows = {
        "sliders": [],
        "ok": [],
        "selected": [],
        "face": [],
        "arcface": [],
        "farl": [],
    }
    start = time.perf_counter()
    frame_no = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            reading = read_sliders(frame)
            values = []
            for v in reading.values:
                if v is None:
                    values.append(-1)
                else:
                    values.append(v)
            rows["sliders"].append(values)
            rows["ok"].append(reading.ok)
            if reading.selected is None:
                rows["selected"].append(-1)
            else:
                rows["selected"].append(reading.selected)

            faces = analyzer.analyze(frame, embedding=True)
            if faces:
                rows["face"].append(True)
                rows["arcface"].append(faces[0].embedding)
                rows["farl"].append(farl.embed([crop_head(frame, faces[0].box)])[0])
            else:
                rows["face"].append(False)
                rows["arcface"].append(np.full(512, np.nan, np.float32))
                rows["farl"].append(np.full(512, np.nan, np.float32))
            frame_no += 1
    finally:
        cap.release()

    arrays = {key: np.array(value) for key, value in rows.items()}
    summarize_frames(video.stem, arrays)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, fps=fps, slider_names=np.array(SLIDER_NAMES), **arrays)
    seconds = time.perf_counter() - start
    return f"{frame_no} frames, {1000 * seconds / frame_no:.1f} ms per frame, face in {arrays['face'].sum()}"


def extract(extraction: ClipExtraction) -> tuple[ClipExtraction, str]:
    """Run in a worker process: write the clip's features file, and return the
    extraction with the clip's line. A clip with a problem gets no file and an
    empty line. The worker gets a copy, so it returns the extraction. It does
    not print, because a worker's output would not keep its place among the
    main process's lines."""
    if extraction.problems:
        return extraction, ""
    line = clip_name(extraction.video)
    try:
        return extraction, f"{line}: {measure(extraction.video, extraction.features)}"
    except (PanelScrolledError, ClipError) as e:
        extraction.problems.append(str(e))
        return extraction, f"{line}: PROBLEM: {e}"


def check_heads(features: Path, extractions: list[ClipExtraction]) -> int:
    """Compare each extracted clip with every head's control clip, print each
    problem, and add it to each misplaced clip. Return the number of heads
    that the check cannot cover."""
    if not extractions:
        return 0
    controls = Controls.load(features)
    for problem in controls.problems:
        print(problem)
    by_file = {e.features: e for e in extractions}
    misplaced, _ = controls.check_clips(sorted(by_file))
    for out, problem in misplaced.items():
        print(problem)
        by_file[out].problems.append(problem)
    return len(controls.problems)


def move_bad(root: Path, path: Path):
    """Move a clip or features file with a problem to the bad clips folder
    under root, keeping its head folder."""
    dest = root / BAD_CLIPS / path.parent.name / path.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    path.rename(dest)
    print(f"moved to {dest}")


def main():
    recordings = Path(sys.argv[1])
    features = Path(sys.argv[2])
    warn_misplaced(recordings)
    extractions = new_clips(recordings, features)
    print(f"{len(extractions)} new clips")
    for extraction in extractions:
        first_pass(extraction)

    print(f"{sum(not e.problems for e in extractions)} clips to extract")
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(extract, e) for e in extractions]
        extractions = []
        for future in as_completed(futures):
            extraction, line = future.result()
            if line:
                print(line)
            extractions.append(extraction)

    problems = check_heads(features, [e for e in extractions if not e.problems])
    for extraction in extractions:
        if extraction.problems:
            move_bad(recordings, extraction.video)
            if extraction.features.exists():
                move_bad(features, extraction.features)
            problems += 1

    # Each clip in a head folder has exactly one cache file: extraction makes
    # one for each new clip, or moves the clip away. So a break means a clip or
    # cache file was moved or deleted by hand. Report it, but move nothing: a
    # wrong recordings path would make every cache file look orphaned.
    videos = {v.relative_to(recordings).with_suffix("") for v in recordings.glob(HEAD_CLIPS)}
    cached = {p.relative_to(features).with_suffix("") for p in features.glob(f"{HEAD_FOLDERS}/*.npz")}
    for name in sorted(videos - cached):
        print(f"{name.as_posix()}: clip without cache file")
    for name in sorted(cached - videos):
        print(f"{name.as_posix()}: cache file without clip")
    problems += len(videos ^ cached)
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
