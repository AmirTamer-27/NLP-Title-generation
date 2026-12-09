"""Central configuration and shared constants for the preprocessing pipeline."""
from dataclasses import dataclass, asdict
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

# Special tokens. Their IDs are fixed: they are always the first rows of the
# vocabulary / embedding table / decoder output layer.
PAD, UNK, START, END = "<pad>", "<unk>", "<start>", "<end>"
SPECIAL_TOKENS = [PAD, UNK, START, END]
PAD_ID, UNK_ID, START_ID, END_ID = 0, 1, 2, 3


@dataclass
class PreprocessConfig:
    # --- inputs / outputs ---
    csv_path: Path = PROJECT_DIR / "data" / "raw" / "news_summary_more.csv"
    glove_path: Path = PROJECT_DIR / "data" / "glove" / "glove.300d.txt"
    out_dir: Path = PROJECT_DIR / "data" / "processed"
    text_col: str = "text"
    title_col: str = "headlines"

    # --- split ---
    seed: int = 42
    split_ratios: tuple = (0.8, 0.1, 0.1)  # train / val / test

    # --- vocabulary ---
    min_freq: int = 3
    min_freq_sweep: tuple = (1, 2, 3, 5)  # only used for the report table

    # --- lengths ---
    length_percentile: float = 95.0

    # --- embeddings ---
    embed_dim: int = 300
    use_glove: bool = True  # False -> random embedding matrix (testing only)

    def to_jsonable(self) -> dict:
        d = asdict(self)
        return {k: str(v) if isinstance(v, Path) else v for k, v in d.items()}
