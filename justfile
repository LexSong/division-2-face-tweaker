recordings := "C:/Users/LexSong/Videos/NVIDIA/Tom Clancy's The Division 2"

# Extract features of new clips, then rank every head for the target, a photo
# or a folder of photos:
#   just fit data/targets/002
[doc('Extract new clips, then rank every head for the target photo or folder')]
fit target:
    uv run scripts/extract_features.py {{ quote(recordings) }} data/features
    uv run scripts/fit_sliders.py data/features {{ quote(target) }}
