"""Install a Stage 2 rig bank into BIAS FX 2's GlobalPresets.

Usage:
    python scripts/install_rig_bank.py \
        --bank-dir C:/Downloads/HOME_rig_bank \
        --bank-json C:/Downloads/HOME_rig_bank_bank.json \
        --global-presets "C:/Users/andre/OneDrive/Documents/PositiveGrid/BIAS_FX2/GlobalPresets"

Copies the bank folder into GlobalPresets and merges its LiveBanks entry into
bank.json so BIAS FX 2 registers the new bank on next launch.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def install_rig_bank(
    bank_dir: Path,
    bank_json: Path | None = None,
    global_presets_dir: Path | None = None,
) -> Path:
    """Install a rig bank folder + optional bank.json into GlobalPresets.

    Returns the resolved GlobalPresets directory used.
    """
    bank_dir = bank_dir.resolve()
    if not bank_dir.is_dir():
        raise FileNotFoundError(f"bank-dir not found: {bank_dir}")

    if global_presets_dir is None:
        candidates = [
            Path("/mnt/c/Users/andre/OneDrive/Documents/PositiveGrid/BIAS_FX2/GlobalPresets"),
            Path(r"C:\Users\andre\OneDrive\Documents\PositiveGrid\BIAS_FX2\GlobalPresets"),
        ]
        global_presets_dir = next((c for c in candidates if c.is_dir()), candidates[0])
    global_presets_dir = global_presets_dir.resolve()
    global_presets_dir.mkdir(parents=True, exist_ok=True)

    # 1) Copy the bank folder into GlobalPresets
    dest_bank = global_presets_dir / bank_dir.name
    if dest_bank.exists():
        shutil.rmtree(dest_bank)
    shutil.copytree(bank_dir, dest_bank)
    print(f"[install] copied bank -> {dest_bank}")

    # 2) Merge bank.json LiveBanks entry into GlobalPresets/bank.json
    if bank_json is not None:
        bank_json = bank_json.resolve()
        if not bank_json.is_file():
            raise FileNotFoundError(f"bank-json not found: {bank_json}")
        bank_data = json.loads(bank_json.read_text(encoding="utf-8"))
        live_banks = bank_data.get("LiveBanks", [])
        if not live_banks:
            raise ValueError("bank-json has no LiveBanks entries")

        gb_path = global_presets_dir / "bank.json"
        gb_data = {"Favorites": [], "LiveBanks": []}
        if gb_path.exists():
            gb_data = json.loads(gb_path.read_text(encoding="utf-8"))
        gb_data.setdefault("LiveBanks", [])
        gb_data.setdefault("Favorites", [])

        bank_names = {b.get("bank_name") for b in gb_data["LiveBanks"]}
        added = 0
        for b in live_banks:
            name = b.get("bank_name")
            if name and name not in bank_names:
                gb_data["LiveBanks"].append(b)
                bank_names.add(name)
                added += 1
        gb_path.write_text(json.dumps(gb_data, indent=3), encoding="utf-8")
        print(f"[install] merged {added} LiveBanks entry(s) -> {gb_path}")

    print(f"[install] done. Restart BIAS FX 2 to see bank '{bank_dir.name}'.")
    return global_presets_dir


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Install a Stage 2 rig bank into BIAS FX 2 GlobalPresets."
    )
    ap.add_argument("--bank-dir", type=Path, required=True, help="Bank folder to install")
    ap.add_argument(
        "--bank-json", type=Path, default=None, help="Optional bank.json registry file to merge"
    )
    ap.add_argument(
        "--global-presets",
        type=Path,
        default=None,
        help="BIAS FX 2 GlobalPresets dir (auto-detected if omitted)",
    )
    args = ap.parse_args(argv)

    install_rig_bank(
        bank_dir=args.bank_dir,
        bank_json=args.bank_json,
        global_presets_dir=args.global_presets,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
