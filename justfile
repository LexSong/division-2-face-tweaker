recordings := "C:/Users/LexSong/Videos/NVIDIA/Tom Clancy's The Division 2"

# Check new clips, then extract their features
extract:
    uv run scripts/extract_features.py {{ quote(recordings) }} data/features

# Watch the recordings folder and run extract when new clips arrive
extract-loop:
    uv run scripts/extract_features.py {{ quote(recordings) }} data/features --loop

# Rank the fitted heads by beauty, or by beauty and likeness to a target, a
# photo or a folder of photos:
#   just fit
#   just fit data/targets/004
#   just fit data/targets/004 --k 0.5
[doc('Rank the fitted heads by beauty, or by beauty and likeness to a target')]
fit *args:
    uv run scripts/fit_heads.py data/features {{ args }}
