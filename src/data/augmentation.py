"""Manufacturing-domain text augmentation for training split class-balance & robustness."""

from __future__ import annotations

import random
import re
from typing import Dict, List, Tuple

import pandas as pd

# Domain-safe phrase substitutions that preserve defect category & polarity
DOMAIN_SYNONYMS: Dict[str, List[str]] = {
    r"\bscratches\b": ["surface abrasions", "score marks"],
    r"\bcracked\b": ["fractured", "split"],
    r"\bcrack\b": ["fracture", "fissure"],
    r"\bleaking\b": ["seeping fluid", "losing fluid"],
    r"\bunserviceable\b": ["inoperable", "non-functional"],
    r"\bmisaligned\b": ["out of alignment", "skewed"],
    r"\boverheating\b": ["running above thermal limit", "excessively hot"],
    r"\bmoisture\b": ["humidity", "dampness"],
    r"\bforeign particles\b": ["particulate contaminants", "debris"],
    r"\bexcessive vibration\b": ["abnormal oscillation", "heavy vibration"],
    r"\bworn out\b": ["severely worn", "abraded"],
    r"\btolerance\b": ["dimensional limit", "allowable range"],
    r"\bsteel sheet\b": ["rolled steel plate", "metal sheet"],
    r"\bspecifications\b": ["engineering requirements", "quality specs"],
    r"\bbearing\b": ["shaft bearing", "roller bearing"],
}

REPORT_PREFIXES: List[str] = [
    "Inspection note: ",
    "Quality log: ",
    "Line check observation: ",
    "Maintenance record: ",
]


def augment_training_dataframe(
    train_df: pd.DataFrame,
    seed: int = 42,
    augment_fraction: float = 0.35,
) -> pd.DataFrame:
    """Create domain-paraphrased copies of underrepresented/multi-label training samples.

    Strictly applied only to the training split (never validation or test).
    """
    rng = random.Random(seed)
    augmented_rows = []

    for idx, row in train_df.iterrows():
        text = str(row["text"])
        labels = str(row["defect_labels"])
        present = str(row["defect_present"])

        # Prioritize augmenting defective (especially multi-label or rarer categories) and tricky normal cases
        is_target = present == "Yes" or any(
            k in text.lower()
            for k in ("previous batch", "none were found", "no defects", "repaired", "if ")
        )
        if not is_target or rng.random() > augment_fraction:
            continue

        new_text = text
        applied = 0
        for pattern, replacements in DOMAIN_SYNONYMS.items():
            if re.search(pattern, new_text, flags=re.IGNORECASE):
                rep = rng.choice(replacements)
                new_text = re.sub(pattern, rep, new_text, count=1, flags=re.IGNORECASE)
                applied += 1
                if applied >= 2:
                    break

        if applied == 0:
            # Add realistic industrial header prefix only if no synonym matched
            prefix = rng.choice(REPORT_PREFIXES)
            if not new_text.lower().startswith(prefix.lower()):
                new_text = prefix + new_text[0].lower() + new_text[1:] if len(new_text) > 1 else prefix + new_text

        if new_text != text:
            aug_row = row.to_dict()
            aug_row["sample_id"] = f"{row['sample_id']}_aug"
            aug_row["text"] = new_text
            aug_row["annotation_source"] = f"{row['annotation_source']}_augmented"
            augmented_rows.append(aug_row)

    if not augmented_rows:
        return train_df.copy()

    return pd.concat([train_df, pd.DataFrame(augmented_rows)], ignore_index=True)
