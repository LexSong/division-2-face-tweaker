recordings := "C:/Users/LexSong/Videos/NVIDIA/Tom Clancy's The Division 2"

# Check new clips, then extract their features
extract:
    uv run scripts/extract_features.py {{ quote(recordings) }} data/features

# Extract features of new clips, then rank every head for the target, a photo
# or a folder of photos:
#   just fit data/targets/002
[doc('Extract new clips, then rank every head for the target photo or folder')]
fit target: extract
    uv run scripts/fit_sliders.py data/features {{ quote(target) }}

# Extract new clips, then rank every head by its best beauty score
fit-beauty: extract
    uv run scripts/fit_beauty.py data/features
