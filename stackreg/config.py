from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields

MODES = ("rigid", "similarity", "affine")


@dataclass
class AlignConfig:
    # --- input / feature extraction ---
    spatial_key: str = "spatial"      # obsm key; falls back to obs['x'], obs['y']
    n_components: int = 8             # shared PCA channels used for matching
    max_features: int = 2000          # most variable features kept before PCA
    max_pca_samples: int = 40000      # pooled pixels used to fit the PCA
    bin_size: float | None = None     # raster pixel size in coordinate units (None = auto)

    # --- linear registration ---
    mode: str = "rigid"               # rigid | similarity | affine
    allow_flip: bool = False          # also test mirrored sections
    max_rotation: float = 180.0       # coarse rotation search range (+/- degrees)
    angle_step: float = 3.0           # coarse rotation search step (degrees)
    mask_weight: float = 0.3          # weight of tissue-shape overlap vs. molecular similarity
    n_neighbors: int = 2              # already-aligned sections blended into the target
    reference: int | None = None      # anchor section (None = middle of the stack)
    scale_penalty: float = 1.0        # keeps scale/shear near identity in similarity/affine mode

    # --- stack geometry and damaged sections ---
    z_positions: list[float] | None = None   # physical position per section (None = from file names)
    z_spacing: float = 1.0            # x/y coordinate units per z-position unit (for 3-D export)
    exclude: list[int] = field(default_factory=list)  # sections never used as a registration target
    auto_damaged: bool = True         # detect damaged sections and re-register the sections beyond them

    # --- optional non-rigid refinement ---
    nonrigid: bool = False
    nonrigid_smooth: float = 2.0      # Gaussian regularisation of the displacement field (pixels)
    nonrigid_iters: int = 50          # demons iterations per pyramid level

    seed: int = 0

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "AlignConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})
