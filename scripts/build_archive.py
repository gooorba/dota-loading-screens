#!/usr/bin/env python3
"""Reproducible asset-processing & publishing pipeline for Dota 2 loading screens.

Hosts full-resolution 1440p & 4K wallpapers + split zip packs on GitHub Releases
and outputs thumbnails + manifest.json into ./site for Cloudflare Pages.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = None

DEFAULT_DIR_1440P = Path("./1440p")
DEFAULT_DIR_4K = Path("./4k")
DEFAULT_REPO = "gooorba/dota-loading-screens"
DEFAULT_SITE_DIR = Path("./site")
DEFAULT_PACKS_DIR = Path("./packs")
DEFAULT_TAGS_CONFIG = Path("./config/tags.json")

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
MAX_ASSETS_PER_RELEASE = 900  # Safely under GitHub's 1,000-asset cap
MAX_PACK_BYTES = int(1.8 * 1024 * 1024 * 1024)  # 1.8 GiB, safely under GitHub's 2 GiB cap
THUMB_SIZE = (800, 450)
THUMB_QUALITY = 82

# Resolution suffixes stripped when matching 1440p <-> 4K base names.
_RES_SUFFIX_RE = re.compile(
    r"(?:[_-]?(?:1440p|2560x1440|2k|4k|2160p|3840x2160|uhd))+$",
    re.IGNORECASE,
)

# Noise tokens removed from human-readable titles (kept in matching IDs if needed).
_TITLE_NOISE_TOKENS = {"ls", "loadingscreen", "loading", "screen", "loadscreen", "tga", "png", "psd"}

# Core Dota 2 hero tokens/aliases for automatic tag inference.
HERO_ALIASES: dict[str, str] = {
    "abaddon": "abaddon",
    "abbadon": "abaddon",
    "alch": "alchemist",
    "alchemist": "alchemist",
    "am": "anti_mage",
    "anti_mage": "anti_mage",
    "antimage": "anti_mage",
    "axe": "axe",
    "bane": "bane",
    "batrider": "batrider",
    "beastmaster": "beastmaster",
    "bloodseeker": "bloodseeker",
    "bounty_hunter": "bounty_hunter",
    "brewmaster": "brewmaster",
    "brew_master": "brewmaster",
    "bristleback": "bristleback",
    "broodmother": "broodmother",
    "centaur": "centaur_warrunner",
    "chaos_knight": "chaos_knight",
    "chen": "chen",
    "clinkz": "clinkz",
    "clockwerk": "clockwerk",
    "cm": "crystal_maiden",
    "crystal_maiden": "crystal_maiden",
    "dark_seer": "dark_seer",
    "dark_willow": "dark_willow",
    "dawnbreaker": "dawnbreaker",
    "dazzle": "dazzle",
    "death_prophet": "death_prophet",
    "disruptor": "disruptor",
    "doom": "doom",
    "dragon_knight": "dragon_knight",
    "drow": "drow_ranger",
    "drow_ranger": "drow_ranger",
    "earth_spirit": "earth_spirit",
    "earthshaker": "earthshaker",
    "elder_titan": "elder_titan",
    "ember_spirit": "ember_spirit",
    "enchantress": "enchantress",
    "enigma": "enigma",
    "faceless_void": "faceless_void",
    "grimstroke": "grimstroke",
    "gyro": "gyrocopter",
    "gyrocopter": "gyrocopter",
    "hoodwink": "hoodwink",
    "huskar": "huskar",
    "invoker": "invoker",
    "io": "io",
    "jakiro": "jakiro",
    "jugg": "juggernaut",
    "juggernaut": "juggernaut",
    "keeper_of_the_light": "keeper_of_the_light",
    "kotl": "keeper_of_the_light",
    "kez": "kez",
    "kunkka": "kunkka",
    "legion_commander": "legion_commander",
    "legioncommander": "legion_commander",
    "leshrac": "leshrac",
    "lich": "lich",
    "lifestealer": "lifestealer",
    "lina": "lina",
    "lion": "lion",
    "lone_druid": "lone_druid",
    "luna": "luna",
    "lycan": "lycan",
    "magnus": "magnus",
    "marci": "marci",
    "mars": "mars",
    "medusa": "medusa",
    "meepo": "meepo",
    "mirana": "mirana",
    "monkey_king": "monkey_king",
    "morphling": "morphling",
    "muerta": "muerta",
    "naga": "naga_siren",
    "naga_siren": "naga_siren",
    "natures_prophet": "natures_prophet",
    "necro": "necrophos",
    "necrophos": "necrophos",
    "night_stalker": "night_stalker",
    "nyx": "nyx_assassin",
    "ogre_magi": "ogre_magi",
    "omniknight": "omniknight",
    "oracle": "oracle",
    "outworld_destroyer": "outworld_destroyer",
    "pango": "pangolier",
    "pangolier": "pangolier",
    "pa": "phantom_assassin",
    "phantom_assassin": "phantom_assassin",
    "phantom_lancer": "phantom_lancer",
    "phoenix": "phoenix",
    "primal_beast": "primal_beast",
    "puck": "puck",
    "pudge": "pudge",
    "pugna": "pugna",
    "qop": "queen_of_pain",
    "queen_of_pain": "queen_of_pain",
    "razor": "razor",
    "riki": "riki",
    "ringmaster": "ringmaster",
    "rubick": "rubick",
    "sand_king": "sand_king",
    "shadow_demon": "shadow_demon",
    "shadow_fiend": "shadow_fiend",
    "sf": "shadow_fiend",
    "shadow_shaman": "shadow_shaman",
    "silencer": "silencer",
    "skywrath": "skywrath_mage",
    "slardar": "slardar",
    "slark": "slark",
    "snapfire": "snapfire",
    "sniper": "sniper",
    "spectre": "spectre",
    "spirit_breaker": "spirit_breaker",
    "storm_spirit": "storm_spirit",
    "sven": "sven",
    "techies": "techies",
    "templar_assassin": "templar_assassin",
    "ta": "templar_assassin",
    "terrorblade": "terrorblade",
    "tidehunter": "tidehunter",
    "timbersaw": "timbersaw",
    "tinker": "tinker",
    "tiny": "tiny",
    "treant": "treant_protector",
    "treant_protector": "treant_protector",
    "troll": "troll_warlord",
    "tusk": "tusk",
    "underlord": "underlord",
    "undying": "undying",
    "ursa": "ursa",
    "venge": "vengeful_spirit",
    "vengeful_spirit": "vengeful_spirit",
    "venomancer": "venomancer",
    "viper": "viper",
    "visage": "visage",
    "void_spirit": "void_spirit",
    "warlock": "warlock",
    "weaver": "weaver",
    "windranger": "windranger",
    "winter_wyvern": "winter_wyvern",
    "witch_doctor": "witch_doctor",
    "wd": "witch_doctor",
    "wk": "wraith_king",
    "wraith_king": "wraith_king",
    "zeus": "zeus",
}

_TI_RE = re.compile(r"(?:^|_)ti(\d{1,2})(?:_|$)")


@dataclass
class AssetFile:
    id: str
    src_path: Path
    release_filename: str
    size: int


def sanitize_base_id(stem: str) -> str:
    """Normalize a filename stem (minus resolution suffix) to lowercase ASCII snake_case."""
    ascii_stem = stem.encode("ascii", "ignore").decode("ascii").lower()
    cleaned = re.sub(r"[^a-z0-9]+", "_", ascii_stem)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    cleaned = _RES_SUFFIX_RE.sub("", cleaned).strip("_")
    return cleaned or "unnamed"


def make_display_title(img_id: str, title_overrides: dict[str, str]) -> str:
    if img_id in title_overrides:
        return title_overrides[img_id]
    tokens = img_id.split("_")
    filtered = [t for t in tokens if t not in _TITLE_NOISE_TOKENS]
    if not filtered:
        filtered = tokens
    # Deduplicate consecutive repeated phrases (common in Dota filenames like abyss_tyrant_abyss_tyrant).
    out: list[str] = []
    for tok in filtered:
        if re.fullmatch(r"ti\d{1,2}", tok):
            out.append(tok.upper())
        elif tok in {"dac", "ui", "hud", "vip", "pro"}:
            out.append(tok.upper())
        else:
            out.append(tok.capitalize())
    # Collapse immediate duplicate adjacent words
    deduped: list[str] = []
    for word in out:
        if not deduped or deduped[-1].lower() != word.lower():
            deduped.append(word)
    return " ".join(deduped)


def infer_tags(img_id: str, cfg: dict[str, Any]) -> list[str]:
    tag_overrides = cfg.get("tag_overrides", {})
    if img_id in tag_overrides:
        return sorted(set(tag_overrides[img_id]))

    tags: set[str] = set()
    padded = f"_{img_id}_"

    # Event tags: ti10, ti11, etc.
    for m in _TI_RE.finditer(img_id):
        tags.add(f"ti{m.group(1)}")
        tags.add("the_international")

    # Event aliases from config
    for kw, tag in cfg.get("event_aliases", {}).items():
        if f"_{kw}_" in padded or img_id.startswith(f"{kw}_") or img_id.endswith(f"_{kw}"):
            tags.add(tag)

    # Hero aliases (multi-word aliases matched first on substring boundaries)
    for alias, canonical in HERO_ALIASES.items():
        if f"_{alias}_" in padded:
            tags.add(canonical)

    # Extra per-ID tags from config
    for extra in cfg.get("extra_tags", {}).get(img_id, []):
        tags.add(extra)

    return sorted(tags)


def load_tags_config(path: Path) -> dict[str, Any]:
    if path.is_file():
        with open(path, "r", encoding="utf-8") as fp:
            return json.load(fp)
    return {"title_overrides": {}, "tag_overrides": {}, "extra_tags": {}, "event_aliases": {}}


def scan_folder(folder: Path, label: str) -> tuple[dict[str, AssetFile], list[str]]:
    """Scan a wallpaper folder and return {normalized_id: AssetFile} plus collision messages."""
    if not folder.is_dir():
        raise FileNotFoundError(f"{label} directory not found: {folder}")

    items: dict[str, AssetFile] = {}
    collisions: list[str] = []

    files = sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    for p in files:
        base_id = sanitize_base_id(p.stem)
        ext = p.suffix.lower()
        release_name = f"{base_id}_{label}{ext}"
        if base_id in items:
            collisions.append(
                f"[{label}] Collision on ID '{base_id}': '{items[base_id].src_path.name}' vs '{p.name}'"
            )
            continue
        items[base_id] = AssetFile(
            id=base_id,
            src_path=p,
            release_filename=release_name,
            size=p.stat().st_size,
        )
    return items, collisions


def generate_thumbnail(src: Path, dst: Path, force: bool = False) -> bool:
    """Resize src to 800x450 WebP q82 into dst atomically. Returns True if generated."""
    if dst.is_file() and not force:
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    try:
        with Image.open(src) as im:
            rgb = im.convert("RGB")
            thumb = ImageOps.fit(
                rgb,
                THUMB_SIZE,
                method=Image.Resampling.LANCZOS,
                centering=(0.5, 0.5),
            )
            icc = im.info.get("icc_profile")
            save_kw: dict[str, Any] = {"format": "WEBP", "quality": THUMB_QUALITY, "method": 6}
            if icc:
                save_kw["icc_profile"] = icc
            thumb.save(tmp, **save_kw)
        os.replace(tmp, dst)
        return True
    except BaseException:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def assign_shards(
    ids: list[str],
    prefix: str,
    max_per_release: int,
) -> dict[str, str]:
    """Assign each ID to a numbered release tag (e.g., 1440p-1, 1440p-2)."""
    mapping: dict[str, str] = {}
    for idx, img_id in enumerate(ids):
        shard = (idx // max_per_release) + 1
        mapping[img_id] = f"{prefix}-{shard}"
    return mapping


def plan_packs(
    assets: list[AssetFile],
    label: str,
    packs_dir: Path,
    max_pack_bytes: int,
) -> list[dict[str, Any]]:
    """Plan split ZIP archives so no archive exceeds max_pack_bytes."""
    groups: list[list[AssetFile]] = []
    current: list[AssetFile] = []
    current_bytes = 0
    zip_overhead_per_file = 256  # conservative local+central header allowance

    for asset in assets:
        entry_size = asset.size + zip_overhead_per_file
        if current and (current_bytes + entry_size > max_pack_bytes):
            groups.append(current)
            current = []
            current_bytes = 0
        current.append(asset)
        current_bytes += entry_size
    if current:
        groups.append(current)

    planned: list[dict[str, Any]] = []
    total_parts = len(groups)
    for idx, grp in enumerate(groups, start=1):
        if total_parts == 1:
            fname = f"dota2_{label}_all.zip"
            plabel = f"{label.upper()} Full Pack"
        else:
            fname = f"dota2_{label}_part{idx}of{total_parts}.zip"
            plabel = f"{label.upper()} Pack (Part {idx}/{total_parts})"
        est_size = sum(a.size for a in grp) + len(grp) * zip_overhead_per_file
        planned.append({
            "label": plabel,
            "tag": "packs",
            "file": fname,
            "path": str(packs_dir / fname),
            "size": est_size,
            "assets": grp,
        })
    return planned


def build_zip_pack(plan: dict[str, Any], force: bool = False) -> int:
    """Create a store-mode split zip archive atomically; return actual size in bytes."""
    dst = Path(plan["path"])
    if dst.is_file() and not force:
        return dst.stat().st_size

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    try:
        with zipfile.ZipFile(tmp, mode="w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
            for asset in plan["assets"]:
                zf.write(asset.src_path, arcname=asset.release_filename)
        os.replace(tmp, dst)
        return dst.stat().st_size
    except BaseException:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def _run_gh(args: list[str], max_retries: int = 5) -> subprocess.CompletedProcess[str]:
    """Run a gh CLI command with exponential backoff on transient rate limits/network errors."""
    delay = 2.0
    for attempt in range(1, max_retries + 1):
        res = subprocess.run(["gh", *args], capture_output=True, text=True)
        if res.returncode == 0:
            return res
        err = (res.stderr or res.stdout or "").lower()
        transient = any(k in err for k in ("rate limit", "secondary rate", "502", "503", "504", "timeout", "connection reset"))
        if transient and attempt < max_retries:
            print(f"  [retry {attempt}/{max_retries}] gh transient error; sleeping {delay:.0f}s...")
            time.sleep(delay)
            delay = min(delay * 2.0, 60.0)
            continue
        raise RuntimeError(f"gh {' '.join(args)} failed (exit {res.returncode}): {res.stderr.strip()}")
    raise RuntimeError("Unreachable")


def ensure_release(repo: str, tag: str, title: str, notes: str) -> set[str]:
    """Ensure a GitHub Release exists and return the set of already-uploaded asset filenames."""
    res = subprocess.run(
        ["gh", "release", "view", tag, "--repo", repo, "--json", "assets"],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        print(f"Creating release '{tag}' on {repo} ...")
        _run_gh(["release", "create", tag, "--repo", repo, "--title", title, "--notes", notes])
        return set()
    data = json.loads(res.stdout)
    return {a["name"] for a in data.get("assets", [])}


def upload_release_asset(repo: str, tag: str, src_path: Path, asset_name: str, existing: set[str], force: bool) -> None:
    if asset_name in existing and not force:
        return
    # Upload using a temporary symlink if the desired release filename differs from src_path.name.
    if src_path.name != asset_name:
        tmp_link = src_path.parent / f".upload_{asset_name}"
        if tmp_link.exists() or tmp_link.is_symlink():
            tmp_link.unlink()
        os.symlink(src_path.resolve(), tmp_link)
        try:
            cmd = ["release", "upload", tag, str(tmp_link), "--repo", repo]
            if force:
                cmd.append("--clobber")
            _run_gh(cmd)
        finally:
            if tmp_link.exists() or tmp_link.is_symlink():
                tmp_link.unlink()
    else:
        cmd = ["release", "upload", tag, str(src_path), "--repo", repo]
        if force:
            cmd.append("--clobber")
        _run_gh(cmd)
    existing.add(asset_name)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build & publish Dota 2 loading screen archive.")
    p.add_argument("--dir-1440p", type=Path, default=DEFAULT_DIR_1440P)
    p.add_argument("--dir-4k", type=Path, default=DEFAULT_DIR_4K)
    p.add_argument("--repo", type=str, default=DEFAULT_REPO)
    p.add_argument("--site-dir", type=Path, default=DEFAULT_SITE_DIR)
    p.add_argument("--packs-dir", type=Path, default=DEFAULT_PACKS_DIR)
    p.add_argument("--tags-config", type=Path, default=DEFAULT_TAGS_CONFIG)
    p.add_argument("--max-per-release", type=int, default=MAX_ASSETS_PER_RELEASE)
    p.add_argument("--max-pack-gib", type=float, default=1.8)
    p.add_argument("--dry-run", action="store_true", help="Validate, print plan, write manifest.json; no upload/zips.")
    p.add_argument("--skip-packs", action="store_true", help="Skip building & uploading split zip packs.")
    p.add_argument("--skip-upload", action="store_true", help="Skip uploading assets to GitHub Releases.")
    p.add_argument("--force", action="store_true", help="Regenerate thumbs/packs and re-upload existing assets.")
    return p


def main() -> int:
    args = build_parser().parse_args()
    max_pack_bytes = int(args.max_pack_gib * 1024 * 1024 * 1024)
    if args.max_per_release > 1000 or args.max_per_release < 1:
        print("ERROR: --max-per-release must be between 1 and 1000.", file=sys.stderr)
        return 2

    cfg = load_tags_config(args.tags_config)
    map_1440p, col_1440p = scan_folder(args.dir_1440p, "1440p")
    map_4k, col_4k = scan_folder(args.dir_4k, "4k")

    for msg in col_1440p + col_4k:
        print(f"COLLISION: {msg}", file=sys.stderr)
    if col_1440p or col_4k:
        print(f"ERROR: Found {len(col_1440p) + len(col_4k)} normalized filename collisions.", file=sys.stderr)
        return 1

    only_1440p = sorted(set(map_1440p) - set(map_4k))
    only_4k = sorted(set(map_4k) - set(map_1440p))
    matched_ids = sorted(set(map_1440p) & set(map_4k))

    print(f"=== Asset Match Summary ===")
    print(f"1440p files:    {len(map_1440p)}")
    print(f"4K files:       {len(map_4k)}")
    print(f"Matched pairs:  {len(matched_ids)}")
    if only_1440p:
        print(f"Unmatched in 1440p only ({len(only_1440p)}): {only_1440p[:10]}")
    if only_4k:
        print(f"Unmatched in 4K only ({len(only_4k)}): {only_4k[:10]}")

    shards_1440p = assign_shards(matched_ids, "1440p", args.max_per_release)
    shards_4k = assign_shards(matched_ids, "4k", args.max_per_release)

    shard_counts: dict[str, int] = {}
    for t in list(shards_1440p.values()) + list(shards_4k.values()):
        shard_counts[t] = shard_counts.get(t, 0) + 1

    print("\n=== Planned Release Shards ===")
    for tag in sorted(shard_counts):
        print(f"  {tag:10s}: {shard_counts[tag]} assets (limit {args.max_per_release})")

    # Generate thumbnails (skip in dry-run? Generate if missing? Keep dry-run side-effect-light: skip thumb writes in dry-run unless desired, but still populate manifest paths.)
    thumbs_dir = args.site_dir / "thumbs"
    thumbs_generated = 0
    if not args.dry_run:
        for img_id in matched_ids:
            dst = thumbs_dir / f"{img_id}.webp"
            if generate_thumbnail(map_4k[img_id].src_path, dst, force=args.force):
                thumbs_generated += 1
        print(f"\nThumbnails generated: {thumbs_generated} (skipped existing: {len(matched_ids) - thumbs_generated})")

    # Plan split bulk zip packs
    planned_packs: list[dict[str, Any]] = []
    if not args.skip_packs and matched_ids:
        planned_packs.extend(
            plan_packs([map_1440p[i] for i in matched_ids], "1440p", args.packs_dir, max_pack_bytes)
        )
        planned_packs.extend(
            plan_packs([map_4k[i] for i in matched_ids], "4k", args.packs_dir, max_pack_bytes)
        )
        print("\n=== Planned Bulk ZIP Packs ===")
        for pk in planned_packs:
            gib = pk["size"] / (1024 ** 3)
            print(f"  {pk['file']:32s} | {len(pk['assets']):4d} files | ~{gib:.3f} GiB (cap {args.max_pack_gib:.1f} GiB)")

    # Build zip packs when not dry-run and not skip-packs
    pack_manifest: list[dict[str, Any]] = []
    for pk in planned_packs:
        actual_size = pk["size"]
        if not args.dry_run:
            print(f"Building pack {pk['file']} ...")
            actual_size = build_zip_pack(pk, force=args.force)
            if actual_size > max_pack_bytes:
                raise RuntimeError(
                    f"Pack {pk['file']} exceeded cap: {actual_size} > {max_pack_bytes}"
                )
        pack_manifest.append({
            "label": pk["label"],
            "tag": pk["tag"],
            "file": pk["file"],
            "size": actual_size,
        })

    # Upload to GitHub Releases
    if not args.dry_run and not args.skip_upload and matched_ids:
        print(f"\n=== Uploading to GitHub Releases ({args.repo}) ===")
        release_assets: dict[str, set[str]] = {}
        for tag in sorted(shard_counts):
            release_assets[tag] = ensure_release(
                args.repo,
                tag,
                f"Dota 2 Loading Screens ({tag})",
                f"Auto-published shard `{tag}` ({shard_counts[tag]} assets).",
            )
        for img_id in matched_ids:
            t1440 = shards_1440p[img_id]
            upload_release_asset(args.repo, t1440, map_1440p[img_id].src_path, map_1440p[img_id].release_filename, release_assets[t1440], args.force)
            t4k = shards_4k[img_id]
            upload_release_asset(args.repo, t4k, map_4k[img_id].src_path, map_4k[img_id].release_filename, release_assets[t4k], args.force)

        if pack_manifest:
            existing_packs = ensure_release(
                args.repo,
                "packs",
                "Dota 2 Loading Screens (Bulk ZIP Packs)",
                "Split store-mode bulk ZIP archives (<= 1.8 GiB each).",
            )
            for pk in planned_packs:
                upload_release_asset(args.repo, "packs", Path(pk["path"]), pk["file"], existing_packs, args.force)

    # Write site/manifest.json atomically
    args.site_dir.mkdir(parents=True, exist_ok=True)
    title_overrides = cfg.get("title_overrides", {})
    manifest_items = [
        {
            "id": img_id,
            "title": make_display_title(img_id, title_overrides),
            "tags": infer_tags(img_id, cfg),
            "thumb": f"thumbs/{img_id}.webp",
            "downloads": {
                "1440p": {
                    "tag": shards_1440p[img_id],
                    "file": map_1440p[img_id].release_filename,
                    "size": map_1440p[img_id].size,
                },
                "4k": {
                    "tag": shards_4k[img_id],
                    "file": map_4k[img_id].release_filename,
                    "size": map_4k[img_id].size,
                },
            },
        }
        for img_id in matched_ids
    ]

    manifest = {
        "repo": args.repo,
        "packs": pack_manifest,
        "items": manifest_items,
    }
    manifest_path = args.site_dir / "manifest.json"
    tmp_manifest = manifest_path.with_name(manifest_path.name + ".tmp")
    with open(tmp_manifest, "w", encoding="utf-8") as fp:
        json.dump(manifest, fp, indent=2)
    os.replace(tmp_manifest, manifest_path)
    print(f"\nManifest written: {manifest_path} ({len(manifest_items)} items, {len(pack_manifest)} packs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
