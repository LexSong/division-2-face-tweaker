# face-tweaker

This project fits The Division 2 face sliders to a target photo. It works only from recorded video of the character creator.

## Game safety

The Division 2 ships Easy Anti-Cheat and is always online. A ban on the user's account outweighs any data gain, so the project never touches the running game:

- No D3D capture tools (RenderDoc, Ninja Ripper).
- No OBS Game Capture, because it injects a hook.
- No scripted key or mouse input.

Propose only offline analysis of recordings. The user records with the NVIDIA app (Alt+F9) and moves the sliders by hand.

## Recording rules

- Clips go in `C:/Users/LexSong/Videos/NVIDIA/Tom Clancy's The Division 2/`. A control clip must go in its head folder `HeadNN/` there, by hand. Extraction sorts the other clips into head folders. The game window is 16:9 and clips are 1280x720, 60 fps. 4K files were too large, and 720p reads the same.
- One fixed slider setting per clip. The sliders must not move during a clip.
- Do not steer the head with the mouse. A steered clip gave worse idle animation axes than a plain idle clip.
- The idle animation loops every ~17.5 s, so a clip needs at least one full loop.
- The slider panel must not scroll, or the clip is rejected. So Jawline is not read.
- Heads 07, 12, 14 and 15 are skipped.

## Workflow per head

1. Control clip: all 9 sliders at 6, at least 34 s (two idle loops).
2. Endpoint clips: each slider at 0 and at 12, the rest at 6, ~20 s each. That is 18 clips.
3. Run, in order:
   - `uv run scripts/extract_features.py <recordings> data/features` (it also checks the new clips)
   - `uv run scripts/fit_heads.py data/features data/targets/<target>`

   `just extract` runs the first, or `just extract-loop` runs it whenever new clips arrive. `just fit data/targets/<target>` runs the second.
4. Record the suggestion as one clip, then refit. Repeat until the predicted change is too small to be worth a clip. The user decides when.

Recording time is the user's main cost, so record endpoint clips only for the 3-4 heads that rank highest for the target.

## Clip cache

Clips are ground truth, and `data/features` is only a cache of them. So a missing cache file is rebuilt, but a broken head stops the run. `docs/clip-cache.md` holds the design and the rules.

## Measurement rules

- Measure faces with ArcFace (buffalo_l w600k_r50). MediaPipe 3D points and 3DDFA_V2 followed the sliders 3-5x worse, so do not propose them again. bareface's SCRFD places the ArcFace crop.
- Keep frames whose ArcFace lies within 0.50 of the clip's mode. Far from the resting pose, ArcFace changes with the angle, so those frames sit far from the mode. Do not keep a fixed share per clip: the head turn fills 11-24% of a clip.
- Remove each head's idle animation with its own idle animation axes. Learn them on clips that are not scored, or the noise estimate is circular.
- Sessions drift: the same head moved 0.05-0.09 between sessions, 2-7x the in-clip noise. So never fit a clip against a control from another session.
- Fit one local model per head and refine it with new clips. The user rejected one global least-squares fit.
- Judge any change to the frame or clip rules by how well the kept frames agree.
