"""Check each new clip, then measure every frame of the clips that pass and
cache the results.

Per frame this measures the slider values read from the panel, and two
embeddings of the best face that bareface's SCRFD finds: ArcFace, and FaRL of
the whole head. It saves only a summary of the good frames, which
docs/clip-cache.md describes. Later steps then run on these files in seconds
instead of decoding video.

Recordings sit in one folder per head type, named Head00 to Head19, under
the NVIDIA app's folder for the game. The folder name gives the head type, so
clips keep the names the NVIDIA app gives them. The feature cache mirrors that:
each clip in a head folder has exactly one features file in
<features>/HeadNN/. A new clip is one in a head folder without a cache file,
or one in the recordings folder itself. Earlier extractions are reused. The
last step reports each clip or cache file that breaks the mirror, and moves
nothing.

A first pass reads three frames per new clip, so it reports in seconds,
before minutes of extraction. It reads the slider values half a second after
the start, in the middle, and half a second before the end, and prints each
clip's length and its setting, or its problem. A clip passes only if all
three agree, because the sliders must not move while recording, and if it is
long enough. A control clip, every slider at 6, must cover two idle loops,
other clips one. A clip with a problem gets no file. At the end of the run
it moves to <recordings>/.bad_clips/, into its head folder there if it has
one, so it stops showing up on each run.

A scrolled slider panel is a problem, because its rows are then not the first
9 sliders. The first pass finds it if it shows in one of its three frames,
and extraction finds it in any other frame. A clip that
src/face_tweaker/clip_features.py does not count is a problem too, and
extraction finds it before it writes the clip's file.

New control clips are extracted before the other new clips. Then each other
new clip is compared with every head's control clip, to catch a clip recorded
into the wrong head folder. ArcFace measures identity, and moving one slider
to 0 or 12 changes the face less than switching heads: on 287 clips, the
nearest other head's control trailed the own head's control by 0.147 cosine
at the least, and by 0.443 at the median. So a clip nearer to another head's
control is a problem. To put it right, move the clip from .bad_clips into the
right head folder, and run again.

A clip in the recordings folder itself has no head yet, so the same
comparison sorts it: it moves into the head folder of the nearest control
clip. But a clip whose head has no control clip yet would land in the wrong
head, so the nearest control must beat the next by SORT_MARGIN, or the clip
is a problem. A control clip there is a problem too, because only the user
knows which head it shows.

Loading a head stops on a second clip at one setting, so such a clip is a
problem. The first pass checks a clip in a head folder against its head's
cache, and a clip from the recordings folder is checked once it has a head.

Usage: uv run scripts/extract_features.py <recordings_dir> <features_dir>
Writes one features file per accepted clip.
Exits with code 1 if any clip has a problem.
"""

import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from dataclasses import field
from functools import cache
from pathlib import Path
from typing import Self

import cv2
import numpy as np
import typer
from bareface.analysis import FaceAnalyzer
from tqdm import tqdm

from face_tweaker.clip_features import CONTROL
from face_tweaker.clip_features import CONTROL_SUFFIX
from face_tweaker.clip_features import OTHER_SUFFIX
from face_tweaker.clip_features import ClipError
from face_tweaker.clip_features import ClipFeatures
from face_tweaker.clip_features import features_clip_name
from face_tweaker.clip_features import load_clip
from face_tweaker.clip_features import save_clip
from face_tweaker.clip_features import summarize_frames
from face_tweaker.division2_sliders import SliderReadError
from face_tweaker.division2_sliders import read_sliders
from face_tweaker.farl import FaRL
from face_tweaker.farl import crop_head
from face_tweaker.head_features import HEAD_FOLDERS
from face_tweaker.head_features import DuplicateSetting
from face_tweaker.head_features import Setting
from face_tweaker.likeness import cosine

# Clips in the head folders, relative to the recordings folder.
HEAD_CLIPS = f"{HEAD_FOLDERS}/*.mp4"

# Clips with a problem move here, under the recordings folder. HEAD_CLIPS does
# not match it, so they are not checked again.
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

# A clip's own head's control beats the next head's by 0.147 cosine at the
# least. A smaller margin leaves room for a clip that sits farther out.
SORT_MARGIN = 0.1


# The exceptions that mark a clip as having a problem. A problem is an
# expected outcome, so it is kept with the clip: any other exception is a bug.
PROBLEMS = (SliderReadError, ClipError, DuplicateSetting)


@dataclass
class ClipExtraction:
    """The record of one new clip's extraction. A worker process cannot print
    in order, so a step adds its lines to messages, and the main process
    prints them with pop_messages.

    Four workers run at once, so two of them could each find a head without
    a clip at some setting, and both file a clip there. So a worker only
    computes, and leaves the clip's summary in clip_features. The main
    process then files each clip, one at a time."""

    video: Path
    features_dir: Path
    is_control: bool = False
    head: str | None = None  # None until a clip from the recordings folder itself is sorted
    clip_features: ClipFeatures | None = None
    problems: list[Exception] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)

    def add_problem(self, problem: Exception):
        self.problems.append(problem)
        self.messages.append(f"PROBLEM: {problem}")

    def do(self, step: Callable[..., object], *args) -> Self:
        """Run step, and keep a problem it finds. A worker process gets a copy
        of the extraction, so this returns it."""
        try:
            step(self, *args)
        except PROBLEMS as e:
            self.add_problem(e)
        return self

    def pop_messages(self) -> list[str]:
        """The messages, each after the clip's name. Clears them, because a
        worker gets a copy of the record, and lines left in it would come
        back a second time."""
        lines = [f"{clip_name(self.video)}: {message}" for message in self.messages]
        self.messages.clear()
        return lines


def clip_name(video: Path) -> str:
    return f"{video.parent.name}/{video.name}"


def format_setting(setting: tuple[int, ...]) -> str:
    return " ".join(str(v) for v in setting)


def new_clips(recordings: Path, features: Path) -> list[ClipExtraction]:
    """An extraction for each clip without a features file yet, and for each
    clip in the recordings folder itself."""
    extractions = []
    for video in sorted(recordings.glob(HEAD_CLIPS)):
        folder = features / video.parent.name
        control = folder / (video.stem + CONTROL_SUFFIX)
        other = folder / (video.stem + OTHER_SUFFIX)
        if not control.exists() and not other.exists():
            extractions.append(ClipExtraction(video, features, head=video.parent.name))
    for video in sorted(recordings.glob("*.mp4")):
        extractions.append(ClipExtraction(video, features))
    return extractions


def check_clip_setting(cap: cv2.VideoCapture) -> tuple[int, ...]:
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


def check_setting_free(head_folder: Path, video: Path, setting: Setting):
    """Raise DuplicateSetting when a features file in head_folder already
    holds setting. Only the main process writes features files, one at a
    time, so the files on disk include every clip filed in this run."""
    if any(load_clip(p).setting == setting for p in head_folder.glob("*.npz")):
        raise DuplicateSetting(video, setting)


def first_pass(extraction: ClipExtraction):
    """Read the clip's setting from three frames, check its length, check
    that its head has no clip at that setting yet, and add its line to
    messages. A clip from the recordings folder has no head yet, so
    file_clip checks it later."""
    cap = cv2.VideoCapture(str(extraction.video))
    try:
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        seconds = frames / cap.get(cv2.CAP_PROP_FPS)
        setting = check_clip_setting(cap)
    finally:
        cap.release()
    extraction.is_control = setting == CONTROL

    if seconds < MIN_SECONDS:
        raise ClipError(f"shorter than {MIN_SECONDS:.0f} s")
    if extraction.is_control and seconds < CONTROL_MIN_SECONDS:
        raise ClipError(f"control clip shorter than {CONTROL_MIN_SECONDS:.0f} s")
    if extraction.is_control and extraction.head is None:
        raise ClipError("control clip outside a head folder")
    if extraction.head is not None:
        check_setting_free(extraction.features_dir / extraction.head, extraction.video, setting)

    line = f"{seconds:5.1f} s | {format_setting(setting)}"
    if extraction.is_control:
        line += " | control clip"
    else:
        line += " | ok"
    extraction.messages.append(line)


@cache
def load_models() -> tuple[FaceAnalyzer, FaRL]:
    """The face analyzer and FaRL. Loading them takes about 2.3 s, and a worker
    process extracts many clips, so each worker loads them once. The main
    process never calls this, so it loads no models."""
    return FaceAnalyzer(), FaRL()


def extract_features(video: Path) -> dict[str, np.ndarray]:
    """The features of every frame of the video, by name, and its fps. Raises
    PanelScrolledError if the panel scrolls."""
    analyzer, farl = load_models()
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
    finally:
        cap.release()

    frames = {key: np.array(value) for key, value in rows.items()}
    frames["fps"] = np.array(fps)
    return frames


def time_call[T](f: Callable[..., T], *args) -> tuple[float, T]:
    """The seconds that f(*args) takes, and its result."""
    start = time.perf_counter()
    result = f(*args)
    return time.perf_counter() - start, result


def extract_control(extraction: ClipExtraction):
    """Summarize a control clip into clip_features, and add a summary line to
    messages. Raises PanelScrolledError if the panel scrolls, and ClipError if
    the clip does not count."""
    seconds, frames = time_call(extract_features, extraction.video)
    extraction.clip_features = summarize_frames(extraction.video.stem, frames)
    count = len(frames["face"])
    extraction.messages.append(
        f"{count} frames, {1000 * seconds / count:.1f} ms per frame, face in {frames['face'].sum()}"
    )


class HeadFolderChecker:
    """Checks a clip against each head's control clip in a features folder."""

    def __init__(self, features: Path):
        # Each head's control clip's mean ArcFace, by head name.
        self.controls: dict[str, np.ndarray] = {}
        for path in sorted(features.glob(f"{HEAD_FOLDERS}/*{CONTROL_SUFFIX}")):
            head = path.parent.name
            if head in self.controls:
                raise ValueError(f"{head}: more than one control clip")
            self.controls[head] = load_clip(path).arcface_mean

    def score_heads(self, clip: ClipFeatures) -> dict[str, float]:
        """The cosine between each head's control clip and the clip, by head
        name."""
        return {name: cosine(m, clip.arcface_mean) for name, m in self.controls.items()}

    def check(self, head: str, clip: ClipFeatures):
        """Raise ClipError when the clip is nearer to another head's control
        clip than to its own head's."""
        scores = self.score_heads(clip)
        own_score = scores.pop(head)
        other_head = max(scores, key=scores.__getitem__)
        other_score = scores[other_head]
        if other_score > own_score:
            raise ClipError(
                f"nearer to {other_head}'s control clip ({other_score:.3f}) than to its own ({own_score:.3f})"
            )

    def find_head(self, clip: ClipFeatures) -> str:
        """The head whose control clip is nearest to the clip. Raises
        ClipError when it does not beat the next head by SORT_MARGIN."""
        scores = self.score_heads(clip)
        best_head = max(scores, key=scores.__getitem__)
        best_score = scores.pop(best_head)
        second_head = max(scores, key=scores.__getitem__)
        second_score = scores[second_head]
        if best_score - second_score < SORT_MARGIN:
            raise ClipError(
                f"no head stands out: {best_head} ({best_score:.3f}), then {second_head} ({second_score:.3f})"
            )
        return best_head


def extract_other(extraction: ClipExtraction):
    """Summarize a clip that is not a control clip into clip_features, and add a
    summary line to messages. A clip from the recordings folder itself gets
    the head it belongs to. Raises PanelScrolledError if the panel scrolls,
    and ClipError if the clip does not count, sits in the wrong head folder,
    or matches no head clearly."""
    seconds, frames = time_call(extract_features, extraction.video)
    clip = summarize_frames(extraction.video.stem, frames)
    # HeadFolderChecker loads in about 30 ms, and a clip takes about a minute
    # to extract. So each clip loads it here in the worker process, and no
    # cache or copy from the main process can hold a stale set of controls.
    checker = HeadFolderChecker(extraction.features_dir)
    if extraction.head is None:
        extraction.head = checker.find_head(clip)
    else:
        checker.check(extraction.head, clip)
    extraction.clip_features = clip
    count = len(frames["face"])
    extraction.messages.append(
        f"{count} frames, {1000 * seconds / count:.1f} ms per frame, face in {frames['face'].sum()}"
    )


def file_clip(extraction: ClipExtraction):
    """Write the clip's features file into its head folder. A clip from the
    recordings folder itself first moves into that head folder. Raises
    DuplicateSetting when the head already has a clip at the clip's
    setting."""
    clip = extraction.clip_features
    head = extraction.head
    assert clip is not None and head is not None, "a worker sets both, or adds a problem"
    check_setting_free(extraction.features_dir / head, extraction.video, clip.setting)
    if extraction.video.parent.name != head:
        # The clip moves before its features file is written. So a crash in
        # between leaves a clip without a features file, which the next run
        # extracts again.
        extraction.video = extraction.video.rename(extraction.video.parent / head / extraction.video.name)
        extraction.messages.append(f"sorted into {head}")
    if extraction.is_control:
        suffix = CONTROL_SUFFIX
    else:
        suffix = OTHER_SUFFIX
    save_clip(extraction.features_dir / head / (extraction.video.stem + suffix), clip)


def move_bad(root: Path, path: Path):
    """Move a clip or features file with a problem to the bad clips folder
    under root, keeping its head folder, if it has one."""
    dest = root / BAD_CLIPS / path.relative_to(root)
    dest.parent.mkdir(parents=True, exist_ok=True)
    path.rename(dest)
    print(f"moved to {dest}")


def main(recordings: Path, features: Path):
    """Check each new clip, then extract the features of the clips that
    pass."""
    clips = new_clips(recordings, features)
    print(f"{len(clips)} new clips")

    # Each clip moves to finished once no more steps run on it. A worker
    # returns a copy of its clip, so the copy is what moves.
    finished = []
    controls = []
    others = []
    for extraction in clips:
        extraction.do(first_pass)
        for line in extraction.pop_messages():
            print(line)
        if extraction.problems:
            finished.append(extraction)
        elif extraction.is_control:
            controls.append(extraction)
        else:
            others.append(extraction)

    # The other clips are checked against the control clips' features files,
    # so every control clip is filed before the first other clip starts.
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(e.do, extract_control) for e in controls]
        for future in tqdm(futures, desc="control clips", unit="clip", disable=not futures):
            extraction = future.result()
            if not extraction.problems:
                extraction.do(file_clip)
            for line in extraction.pop_messages():
                tqdm.write(line)
            finished.append(extraction)
        futures = [pool.submit(e.do, extract_other) for e in others]
        for future in tqdm(futures, desc="other clips", unit="clip", disable=not futures):
            extraction = future.result()
            if not extraction.problems:
                extraction.do(file_clip)
            for line in extraction.pop_messages():
                tqdm.write(line)
            finished.append(extraction)

    for extraction in finished:
        if extraction.problems:
            move_bad(recordings, extraction.video)

    # Each clip in a head folder has exactly one cache file: extraction makes
    # one for each new clip, or moves the clip away. So a break means a clip or
    # cache file was moved or deleted by hand. Report it, but move nothing: a
    # wrong recordings path would make every cache file look orphaned.
    videos = {f"{v.parent.name}/{v.stem}" for v in recordings.glob(HEAD_CLIPS)}
    cached = {f"{p.parent.name}/{features_clip_name(p)}" for p in features.glob(f"{HEAD_FOLDERS}/*{OTHER_SUFFIX}")}
    for name in sorted(videos - cached):
        print(f"{name}: clip without cache file")
    for name in sorted(cached - videos):
        print(f"{name}: cache file without clip")
    if any(e.problems for e in finished) or videos != cached:
        raise typer.Exit(1)


if __name__ == "__main__":
    typer.run(main)
