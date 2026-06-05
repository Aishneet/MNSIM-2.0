#!/usr/bin/env python3
from pathlib import Path
import re
import pandas as pd

# -----------------------------
# Regex patterns
# -----------------------------
LAYER_BLOCK_RE = re.compile(
    r"^Layer\s+(\d+)\s+type:\s*(.+?)\s*$"          # layer number + type
    r"(.*?)(?=^----------------------------------------------|^Layer\s+\d+\s+type:|^\Z)",
    re.MULTILINE | re.DOTALL
)

PATTERNS = {
    "total_latency_ns": re.compile(r"total latency:\s*([\d.]+)"),
    "layer_latency_ns": re.compile(r"layer latency:\s*([\d.]+)"),
    "buffer_latency_ns": re.compile(r"Buffer latency of layer \d+\s*:\s*([\d.]+)"),
    "computing_latency_ns": re.compile(r"Computing latency of layer \d+\s*:\s*([\d.]+)"),
    "digital_latency_ns": re.compile(r"Digital part latency of layer \d+\s*:\s*([\d.]+)"),
    "intra_tile_latency_ns": re.compile(r"Intra tile communication latency of layer \d+\s*:\s*([\d.]+)"),
    "inter_tile_latency_ns": re.compile(r"Inter tile communication latency of layer \d+\s*:\s*([\d.]+)"),
}

ENTIRE_LATENCY_RE = re.compile(r"Entire latency:\s*([\d.]+)\s*ns")

# -----------------------------
# Parsing helpers
# -----------------------------
def extract_first_float(pattern: re.Pattern, text: str):
    m = pattern.search(text)
    return float(m.group(1)) if m else None

def parse_model_file(txt_path: Path, subfolder: str):
    """
    Parse one model .txt file and return a list of layer records.
    Layer 0 is skipped.
    """
    text = txt_path.read_text(encoding="utf-8", errors="ignore")
    entire_latency_ns = extract_first_float(ENTIRE_LATENCY_RE, text)

    records = []
    model_name = txt_path.stem  # e.g. gpt_small, phi2

    for match in LAYER_BLOCK_RE.finditer(text):
        layer_id = int(match.group(1))
        layer_type = match.group(2).strip()
        block = match.group(0)

        # Skip layer 0 as requested
        if layer_id == 0:
            continue

        row = {
            "subfolder": subfolder,               # dxd or ffn
            "model": model_name,                  # gpt_small, phi2, ...
            "layer": layer_id,
            "layer_type": layer_type,
            "entire_latency_ns": entire_latency_ns,
        }

        for col_name, pat in PATTERNS.items():
            row[col_name] = extract_first_float(pat, block)

        records.append(row)

    return records

# -----------------------------
# Main export
# -----------------------------
def main():
    root = Path("../../ISCA")                 # outer folder
    output_dir = Path("latency_csvs")    # output folder
    output_dir.mkdir(parents=True, exist_ok=True)

    combined_by_subfolder = []

    for subfolder in ["dxd", "ffn"]:
        subdir = root / subfolder
        if not subdir.exists():
            print(f"Skipping missing folder: {subdir}")
            continue

        subfolder_records = []

        for txt_file in sorted(subdir.glob("*.txt")):
            records = parse_model_file(txt_file, subfolder)
            if not records:
                print(f"No layer records found in: {txt_file}")
                continue

            df = pd.DataFrame(records)

            # Sort by layer number
            df = df.sort_values(["model", "layer"]).reset_index(drop=True)

            # One CSV per model per subfolder
            out_name = f"{subfolder}_{txt_file.stem}_layer_latencies.csv"
            out_path = output_dir / out_name
            df.to_csv(out_path, index=False)
            print(f"Wrote: {out_path}")

            subfolder_records.append(df)

        # Combined CSV for the whole subfolder
        if subfolder_records:
            combined_df = pd.concat(subfolder_records, ignore_index=True)
            combined_df = combined_df.sort_values(["model", "layer"]).reset_index(drop=True)
            combined_path = output_dir / f"{subfolder}_all_models_layer_latencies.csv"
            combined_df.to_csv(combined_path, index=False)
            print(f"Wrote: {combined_path}")

            combined_by_subfolder.append(combined_df)

    # Optional: one grand combined CSV for everything
    if combined_by_subfolder:
        grand_df = pd.concat(combined_by_subfolder, ignore_index=True)
        grand_df = grand_df.sort_values(["subfolder", "model", "layer"]).reset_index(drop=True)
        grand_path = output_dir / "all_layer_latencies.csv"
        grand_df.to_csv(grand_path, index=False)
        print(f"Wrote: {grand_path}")

if __name__ == "__main__":
    main()