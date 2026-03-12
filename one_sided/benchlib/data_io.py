# benchlib/data_io.py
import glob
import os
import pandas as pd


# =============================================================================
# Load text files from labeled folders (Normal/, MCI/, QCI/, Dementia/)
# =============================================================================

def load_text_files_from_folders(data_dir: str, max_rows: int = None) -> pd.DataFrame:
    """
    Load text files from Normal/, MCI/, QCI/, and Dementia/ subfolders.

    Expected folder structure:
        data_dir/
            Normal/
                English 1st Language/
                    file1.txt
                    ...
            MCI/
                English 1st Language/
                    file1.txt
                    ...
            QCI/
                English 1st Language/
                    file1.txt
                    ...
            Dementia/
                English 1st Language/
                    file1.txt
                    ...

    Classification:
        - Normal → NC (0)
        - MCI, QCI, Dementia → Impaired (1)
    """
    records = []

    label_folders = [
        ("Normal",   "NC"),
        ("MCI",      "MCI"),
        ("QCI",      "QCI"),
        ("Dementia", "Dementia"),
    ]

    for folder, label in label_folders:
        folder_path = os.path.join(data_dir, folder, "English 1st Language")
        if not os.path.exists(folder_path):
            print(f"Warning: {folder} folder not found at {folder_path}")
            continue
        count_before = len(records)
        for filename in os.listdir(folder_path):
            if filename.endswith(".txt"):
                filepath = os.path.join(folder_path, filename)
                with open(filepath, "r", encoding="utf-8") as f:
                    text = f.read()
                records.append({
                    "participant_id": filename.replace(".txt", ""),
                    "text":           text,
                    "label":          label,
                })
        print(f"Loaded {len(records) - count_before} files from {folder}/English 1st Language/")

    if not records:
        raise FileNotFoundError(f"No .txt files found in {data_dir}")

    df = pd.DataFrame(records)
    df["chunk_id"] = 0

    if max_rows is not None and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=42).reset_index(drop=True)
        print(f"Limited to {max_rows} samples")

    nc_count       = len(df[df['label'] == 'NC'])
    mci_count      = len(df[df['label'] == 'MCI'])
    qci_count      = len(df[df['label'] == 'QCI'])
    dementia_count = len(df[df['label'] == 'Dementia'])
    impaired_total = mci_count + qci_count + dementia_count

    print(f"Total samples: {len(df)}")
    print(f"  NC (Normal): {nc_count}")
    print(f"  Impaired: {impaired_total} (MCI={mci_count}, QCI={qci_count}, Dementia={dementia_count})")
    return df
