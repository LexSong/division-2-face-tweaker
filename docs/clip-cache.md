# Clip cache

This note says what the project keeps about each recorded clip, and which
errors stop a run. scripts/extract_features.py builds the cache, and every
later step reads it.

## Clips are ground truth, the cache is derived

A clip is one recording of one head at one slider setting. Recording a clip
costs the user's time in the game, so clips are the project's ground truth.

Everything computed from a clip is a cache. One clip takes about a minute to
extract, so extraction can rebuild any cache file. So a missing cache file is
never an error: its clip is simply new.

## Layout

    <recordings>/HeadNN/<clip>.mp4              ground truth, from the NVIDIA app
    data/features/HeadNN/<clip>.npz             an other clip's features
    data/features/HeadNN/<clip>.control.npz     a control clip's features

Each clip has one features file. Every features file holds its slider
setting, and the mean ArcFace and mean FaRL of its good frames. A control
file also holds the head's idle animation axes: all 512 rows from an SVD of
its good frames' ArcFace. All rows are kept, so the number of axes that
likeness removes can change without extracting again.

The suffix lets a reader find a head's control clip from the file names
alone. Clip names contain dots, such as `14.42.34.75`, so the clip name is
the file name minus `.control.npz` or `.npz`, never `Path.stem`.

The cache keeps no per-frame data. So a change to the good-frame rules in
src/face_tweaker/clip_features.py needs every clip extracted again, about
1.5 h.

## Rules

1. A clip without its features file is new, and the next run extracts it. A
   features file in an older format stops any script that reads it. The run
   never replaces it by itself. So after a format change, the user moves the
   old cache away and extracts every clip again, about 1.5 h.
2. A features file without its clip is reported at the end of the run, which
   then exits with code 1. The run never removes it by itself, because a
   wrong recordings path would make every cache file look stale. The user
   then deletes the features file or puts the clip back.
3. A head folder with clips must hold exactly one control clip, every slider
   at 6. Without it the head has no idle animation axes, and every fit on that
   head is wrong. So a fit leaves such a head out, and extraction makes a
   new clip in it a clip problem. A clip moves back from .bad_clips at no
   cost, so extraction does not stop before the run to check this.
4. A head holds at most one clip per setting, because a fit reads a head's
   clips by setting. A new clip at a taken setting is a clip problem, so
   extraction never writes its features file.

A hard error stops the script. It never becomes a clip problem, and nothing
recovers from it, so the next run starts from a known state.

## One extraction run

1. First pass on each new clip: read its setting from three frames, check
   its length, and check rule 4 for a clip in a head folder. A clip with a
   problem moves to <recordings>/.bad_clips/ at the end of the run, into its
   head folder there if it has one.
2. Extract the new control clips, and file each.
3. Extract the other new clips, and compare each with every head's control
   clip, to catch a clip recorded into the wrong head folder. A new clip in
   <recordings> itself gets the head of the nearest control clip instead.
   Then file each.
4. Move the clips with a problem, and report each break of rule 2.

Filing a clip checks rule 4, moves a clip from <recordings> itself into its
head folder, and writes the features file. Four workers extract at once, so
two could each find a setting free. So workers only extract, and the main
process files the clips, one at a time.
