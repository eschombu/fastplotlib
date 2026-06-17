from dataclasses import dataclass

# this MUST be imported as early as possible in fpl.__init__ before any other wgpu stuff
from .gui import loop
from .functions import *
from .gpu import enumerate_adapters, select_adapter, print_wgpu_report
from ._plot_helpers import *
from .enums import *


@dataclass
class _Config:
    party_parrot: bool
    global_view_state: Optional[dict] = None
    last_view_state: Optional[dict] = None
    last_save_path_prefix: Optional[str] = None


config = _Config(party_parrot=False)
