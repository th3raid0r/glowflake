"""Validated, strictly named TOML profiles; all distances are millimeters."""
from dataclasses import asdict, dataclass, field, fields
import math
from pathlib import Path
import tomllib


def number(value, name, minimum=0, strict=True):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if value < minimum or (strict and value == minimum):
        raise ValueError(f"{name} must be {'greater than' if strict else 'at least'} {minimum}")


def integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True)
class Printer:
    id: str = "ad5m-ruby-04"
    name: str = "Flashforge Adventurer 5M — user configured hardened/ruby nozzle"
    build_x_mm: float = 220.0
    build_y_mm: float = 220.0
    build_z_mm: float = 220.0
    nozzle_mm: float = 0.4
    extrusion_width_mm: float = 0.45
    first_layer_mm: float = 0.20
    layer_height_mm: float = 0.12
    min_structural_mm: float = 0.80
    min_branch_width_mm: float = 0.90
    min_gap_mm: float = 0.45
    raster_pitch_mm: float = 0.05
    contour_tolerance_mm: float = 0.05
    solid_fill: bool = True

    def __post_init__(self):
        for f in fields(self):
            if f.name.endswith('_mm'):
                number(getattr(self, f.name), f.name)
        if self.solid_fill is not True:
            raise ValueError("The thickness response requires solid_fill = true")
        if self.min_branch_width_mm < self.extrusion_width_mm:
            raise ValueError("min_branch_width_mm must be >= extrusion_width_mm")
        if self.raster_pitch_mm > min(self.extrusion_width_mm, self.min_gap_mm) / 3:
            raise ValueError("Raster pitch must sample extrusion width and minimum gap at least 3 times")


@dataclass(frozen=True)
class Material:
    id: str
    name: str
    glow_saturation_mm: float
    model: str
    calibration_status: str
    curvature: float = 0.0
    manufacturer: str = "unspecified"
    color: str = "unspecified"
    batch: str = "unspecified"
    reference: dict = field(default_factory=dict)
    print_settings: dict = field(default_factory=lambda: {"solid_fill": True})
    samples: list = field(default_factory=list)

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id or not isinstance(self.name, str) or not self.name:
            raise ValueError("Material id and name must be nonempty strings")
        number(self.glow_saturation_mm, 'glow_saturation_mm')
        number(self.curvature, 'curvature', strict=False)
        if self.model not in ('logarithmic', 'linear', 'measured'):
            raise ValueError("model must be logarithmic, linear, or measured")
        if self.calibration_status not in ('illustrative', 'estimated', 'measured'):
            raise ValueError("calibration_status must be illustrative, estimated, or measured")
        if not isinstance(self.reference, dict) or not isinstance(self.print_settings, dict):
            raise ValueError("reference and print_settings must be TOML tables")
        if self.print_settings.get('solid_fill', True) is not True:
            raise ValueError("Material response requires solid fill")
        if self.model == 'linear' and self.curvature != 0:
            raise ValueError("Linear material must have curvature = 0")
        if self.model == 'measured':
            if len(self.samples) < 2:
                raise ValueError("Measured response requires at least two [thickness, brightness] pairs")
            previous = (-1.0, -1.0)
            for pair in self.samples:
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    raise ValueError("Each measured sample must be [thickness_mm, brightness]")
                h, b = pair
                number(h, 'sample thickness', strict=False)
                number(b, 'sample brightness', strict=False)
                if h <= previous[0] or b < previous[1] or b > 1:
                    raise ValueError("Measured heights must increase and brightness must be monotone within [0,1]")
                previous = (h, b)
            if tuple(self.samples[0]) != (0, 0) or tuple(self.samples[-1]) != (self.glow_saturation_mm, 1):
                raise ValueError("Measured samples must span (0,0) through (glow_saturation_mm,1)")


@dataclass(frozen=True)
class Backing:
    enabled: bool = False
    thickness_mm: float = 0.44
    wrap_radius_mm: float = 2.0
    margin_mm: float = 0.0
    fill_holes: bool = True
    min_relief_layers: int = 2

    def __post_init__(self):
        for name in ('enabled', 'fill_holes'):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"backing.{name} must be boolean")
        number(self.thickness_mm, 'backing.thickness_mm')
        number(self.wrap_radius_mm, 'backing.wrap_radius_mm', strict=False)
        number(self.margin_mm, 'backing.margin_mm', strict=False)
        integer(self.min_relief_layers, 'backing.min_relief_layers', 1)


@dataclass(frozen=True)
class Design:
    seed: int = 42
    diameter_mm: float = 100.0
    max_height_mm: float = 3.0
    max_levels: int | None = None
    brightness_floor: float = 0.18
    brightness_peak: float = 0.96
    max_footprint_change_fraction: float = 0.06
    max_footprint_displacement_mm: float = 0.60
    max_relief_removed_fraction: float = 0.15
    max_pixels: int = 16_000_000  # Retained for saved vector/2 profile compatibility; no raster is allocated.
    backing: Backing = field(default_factory=Backing)
    branch_pairs: int | None = None
    secondary_branches: bool | None = None
    terminal_plates: bool | None = None

    def __post_init__(self):
        integer(self.seed, 'seed')
        if self.branch_pairs is not None and (type(self.branch_pairs) is not int or not 1 <= self.branch_pairs <= 8):
            raise ValueError('branch_pairs must be an integer from 1 to 8')
        for name in ('secondary_branches', 'terminal_plates'):
            value = getattr(self, name)
            if value is not None and type(value) is not bool:
                raise ValueError(f'{name} must be boolean')
        for name in ('diameter_mm', 'max_height_mm', 'max_footprint_displacement_mm'):
            number(getattr(self, name), name)
        for name in ('brightness_floor', 'brightness_peak', 'max_footprint_change_fraction', 'max_relief_removed_fraction'):
            number(getattr(self, name), name, strict=False)
            if getattr(self, name) > 1:
                raise ValueError(f"{name} must be <= 1")
        if self.brightness_floor >= self.brightness_peak:
            raise ValueError("brightness_floor must be less than brightness_peak")
        integer(self.max_pixels, 'max_pixels', 1)
        if self.max_levels is not None:
            integer(self.max_levels, 'max_levels', 1)



def from_dict(cls, data):
    if not isinstance(data, dict):
        raise ValueError(f"{cls.__name__} profile must be a table")
    unknown = set(data) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} fields: {', '.join(sorted(unknown))}")
    data = dict(data)
    if cls is Design and 'backing' in data:
        data['backing'] = from_dict(Backing, data['backing'])
    try:
        return cls(**data)
    except TypeError as exc:
        raise ValueError(f"Invalid {cls.__name__} profile: {exc}") from exc


def read_profile(path, cls):
    with Path(path).open('rb') as stream:
        return from_dict(cls, tomllib.load(stream))


def config_dict(printer, material, design):
    saved_design = asdict(design)
    # Unset motif controls must not change legacy configuration checksums.
    for name in ('branch_pairs', 'secondary_branches', 'terminal_plates'):
        if saved_design[name] is None:
            del saved_design[name]
    return {"printer": asdict(printer), "material": asdict(material), "design": saved_design}
