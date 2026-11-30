recordings := "C:/Users/LexSong/Videos/NVIDIA/Tom Clancy's The Division 2"

# Check new clips, then extract their features
extract:
    uv run scripts/extract_features.py {{ quote(recordings) }} data/features

# Extract features of new clips, then rank the fitted heads by beauty and
# likeness to the target, a photo or a folder of photos:
#   just fit data/targets/004
#   just fit data/targets/004 --k 0.5
[doc('Extract new clips, then rank the fitted heads by beauty and likeness to the target')]
fit target *args: extract
    uv run scripts/fit_beauty_likeness.py data/features {{ quote(target) }} {{ args }}

# Extract new clips, then rank every head by its best beauty score, or fit
# only one head:
#   just fit-beauty head08
[doc('Extract new clips, then rank every head by beauty, or fit one head')]
fit-beauty head="": extract
    uv run scripts/fit_beauty.py data/features {{ head }}
