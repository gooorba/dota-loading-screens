# Dota 2 Loading Screens Archive

Reproducible asset-processing and publishing pipeline for a 16:9 Dota 2 loading screen wallpaper archive hosted on **Cloudflare Pages** (frontend + `site/thumbs/` + `site/manifest.json`) and **GitHub Releases** (full-resolution `1440p`/`4k` PNGs and split `<= 1.8 GiB` ZIP packs).

## Directory Layout
- `1440p/` — final `2560×1440` wallpapers (gitignored)
- `4k/` — final `3840×2160` wallpapers (gitignored)
- `packs/` — generated split ZIP archives (gitignored)
- `config/tags.json` — manual title/tag overrides and event aliases
- `scripts/build_archive.py` — matching, thumbnailing, sharding, ZIP packing, GitHub Releases upload, and `manifest.json` generator
- `site/` — Cloudflare Pages output (`manifest.json` + `thumbs/`)

## Setup
```bash
pip install -r requirements.txt
gh auth status   # Ensure gooorba is active
```

## Usage
```bash
# Dry-run: validate matching, shard plan, pack sizes, and generate site/manifest.json
python3 scripts/build_archive.py --dry-run

# Build thumbnails & manifest only (skip ZIP packs and upload)
python3 scripts/build_archive.py --skip-packs --skip-upload

# Full publish to GitHub Releases
python3 scripts/build_archive.py
```
