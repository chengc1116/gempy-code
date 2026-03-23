"""
CSV Parser for GemPy geological data.
Fixed format:
  - Contact: X, Y, Z, formation
  - Orientation: X, Y, Z, dip, azimuth, polarity, formation
"""
import pandas as pd
from pathlib import Path


def detect_csv_type(filepath: Path) -> str:
    """Detect whether CSV is contact or orientation based on columns."""
    df = pd.read_csv(filepath)
    cols_lower = [c.lower().strip() for c in df.columns]

    # Orientation 必须有 dip/azimuth
    if any('dip' in c for c in cols_lower) and any('azimuth' in c for c in cols_lower):
        return 'orientation'
    # Contact 只需要 X Y Z formation
    elif any('x' in c and 'y' in c for c in cols_lower) and any('formation' in c or 'surface' in c for c in cols_lower):
        return 'contact'
    else:
        raise ValueError(f"无法识别 CSV 类型，列名: {list(df.columns)}")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names to canonical form (X, Y, Z, formation, dip, azimuth, polarity)."""
    rename_map = {}
    used_targets = set()

    for col in df.columns:
        cl = col.lower().strip()
        target = None

        if cl == 'x':
            target = 'X'
        elif cl == 'y':
            target = 'Y'
        elif cl == 'z':
            target = 'Z'
        elif 'formation' in cl or 'surface' in cl:
            target = 'formation'
        elif cl == 'dip':
            target = 'dip'
        elif cl == 'azimuth':
            target = 'azimuth'
        elif cl == 'polarity':
            target = 'polarity'

        # Only rename if target is canonical and not already taken
        if target is not None and target not in used_targets:
            rename_map[col] = target
            used_targets.add(target)

    df = df.rename(columns=rename_map)
    return df


def read_contact_csv(filepath: Path) -> pd.DataFrame:
    """Read and validate contact CSV."""
    df = pd.read_csv(filepath)
    df = normalize_columns(df)

    required = {'X', 'Y', 'Z', 'formation'}
    if not required.issubset(df.columns):
        raise ValueError(f"Contact CSV 缺少必需列。期望: {required}，实际: {set(df.columns)}")

    return df[['X', 'Y', 'Z', 'formation']].copy()


def read_orientation_csv(filepath: Path) -> pd.DataFrame:
    """Read and validate orientation CSV."""
    df = pd.read_csv(filepath)
    df = normalize_columns(df)

    required = {'X', 'Y', 'Z', 'dip', 'azimuth', 'formation'}
    if not required.issubset(df.columns):
        raise ValueError(f"Orientation CSV 缺少必需列。期望: {required}，实际: {set(df.columns)}")

    if 'polarity' not in df.columns:
        df['polarity'] = 1

    return df[['X', 'Y', 'Z', 'dip', 'azimuth', 'polarity', 'formation']].copy()


def read_all_csvs(contact_path: Path, orientation_path: Path) -> dict:
    """
    Read both CSVs and return structured dict for LLM.
    Also compute extent bounds.
    """
    contacts = read_contact_csv(contact_path)
    orientations = read_orientation_csv(orientation_path)

    all_x = pd.concat([contacts['X'], orientations['X']])
    all_y = pd.concat([contacts['Y'], orientations['Y']])
    all_z = pd.concat([contacts['Z'], orientations['Z']])

    # Add padding to extent
    x_pad = (all_x.max() - all_x.min()) * 0.1
    y_pad = (all_y.max() - all_y.min()) * 0.1
    z_pad = (all_z.max() - all_z.min()) * 0.1

    extent = [
        float(all_x.min() - x_pad), float(all_x.max() + x_pad),
        float(all_y.min() - y_pad), float(all_y.max() + y_pad),
        float(all_z.min() - z_pad), float(all_z.max() + z_pad),
    ]

    # All unique formations
    formations = sorted(set(contacts['formation'].unique()) | set(orientations['formation'].unique()))

    return {
        'contacts': contacts.to_dict('records'),
        'orientations': orientations.to_dict('records'),
        'formations': formations,
        'extent': extent,
        'n_contacts': len(contacts),
        'n_orientations': len(orientations),
    }


def csvs_to_summary(data: dict) -> str:
    """Convert parsed CSV data to a human-readable summary for LLM."""
    lines = [
        f"共 {data['n_contacts']} 个 contact 点，{data['n_orientations']} 个 orientation 点",
        f"地层/岩性: {', '.join(data['formations'])}",
        f"建模范围 (extent): X[{data['extent'][0]:.1f}, {data['extent'][1]:.1f}], "
        f"Y[{data['extent'][2]:.1f}, {data['extent'][3]:.1f}], "
        f"Z[{data['extent'][4]:.1f}, {data['extent'][5]:.1f}]",
        "",
        "Contact 点:",
    ]

    for c in data['contacts']:
        lines.append(f"  X={c['X']:.2f}, Y={c['Y']:.2f}, Z={c['Z']:.2f} -> {c['formation']}")

    lines.append("")
    lines.append("Orientation 点:")
    for o in data['orientations']:
        lines.append(f"  X={o['X']:.2f}, Y={o['Y']:.2f}, Z={o['Z']:.2f}, "
                      f"dip={o['dip']}, azimuth={o['azimuth']}, polarity={o['polarity']} -> {o['formation']}")

    return "\n".join(lines)
