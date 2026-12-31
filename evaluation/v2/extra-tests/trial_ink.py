"""Trial of the reader alone, on noise. No papyrus data, no measurement. A CPU session is enough."""
from pathlib import Path
import sys
import tempfile
from run_ink import preflight
from sources import save

out = Path(sys.argv[1])
state = {'status': 'incomplete', 'stage': 'reader-trial'}
try:
    with tempfile.TemporaryDirectory(prefix='trial-') as folder:
        preflight(Path(folder)/'preflight', float(sys.argv[2]))
    state['status'] = 'complete'
except Exception as err:
    state.update(error_class=type(err).__name__, detail=str(err)[:600])
save(out/'result.json', state)
raise SystemExit(0 if state['status'] == 'complete' else 1)
