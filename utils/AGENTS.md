# Shared utility development

- Preserve existing DuoGS utility behavior when adding independent preprocessing tools.
- Separate logical blocks with blank lines and use brief English code comments.
- All new neural segmentation/matting backends must use the shared `MaskDevicePolicy` in `extract_video_frames.py`: default `auto` prefers GPU, explicit `cpu` selects CPU, unavailable GPU/backend falls back to CPU with a visible reason.
- Keep device fallback separate from invalid inputs/models. Device failures may retry the same frame once on CPU; malformed data and model errors must remain errors. Preserve temporal state and publish the actual device/fallback reason in the extraction manifest.
- Use synthetic inputs for checks. Do not extract the user's real dataset or run training unless explicitly requested.
- Neural mask backends share `--mask-model` for a local file. Resolve project checkpoints before backend-specific caches, avoid automatic downloads or whole-drive searches, and record the resolved path and SHA-256. Do not add per-backend checkpoint CLI options.
