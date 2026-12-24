from hareskip.callbacks import register_callbacks
from hareskip.script import Script

__all__ = ["Script"]

# Called here because Reload UI re-executes only this file; the hareskip
# package stays cached.
register_callbacks()
