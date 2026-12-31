"""Build the standalone private Kaggle notebook from auditable source files."""
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parent
ASSETS=['locais-500.json','frozen.py','sources.py','models.py','proof1.py','run_proofs.py','supervise.py']
ASSETS+=['fontes-139.json','geometria.json','locais-tinta.json','sites.py','coverage139.py','proof2.py']
def cell(text,kind='code'):
    row={'cell_type':kind,'metadata':{},'source':text.splitlines(True)}
    if kind=='code':
        row.update(execution_count=None,outputs=[])
    return row

def build(ink_only=False,trial=False):
    folder='tight-sheets-v2-ink-results' if ink_only else 'tight-sheets-v2-results'
    assets=ASSETS+['run_ink.py'] if ink_only else ASSETS
    program='run_ink.py' if ink_only else 'run_proofs.py'
    if trial:
        folder,assets,program='reader-trial',ASSETS+['run_ink.py','trial_ink.py'],'trial_ink.py'
    intro="""# Tight Sheets V2 · PHerc. 500P2 and PHerc. 139
Private, one run only **after review**. Attach the output of the private notebook
`folhas-kaggle` under Inputs. Use exactly two T4 cards and enable internet for
public read-only data and Python dependencies. No training or threshold selection.
A missing object stops the run. Save the JSON files, including incomplete results.
Do not re-run after a partial execution. Geometry runs first and is saved separately.
The second proof compares seven views with a single frozen reader. The native
annotations overlap its training material. No image or text is exported.
"""
    start="""import hashlib, json, os, sys, tempfile, time
from pathlib import Path
started_proofs = time.monotonic()
results_dir = Path('/kaggle/working/tight-sheets-v2-results')
results_dir.mkdir(exist_ok=False)
(results_dir/'started.json').write_text(json.dumps(dict(started=time.time(),single_use=True)))
pkg = Path(tempfile.mkdtemp(prefix='tight-sheets-'))
def install_source(name, text, expected):
    data=text.encode('utf8')
    if hashlib.sha256(data).hexdigest()!=expected:
        raise ValueError('source mismatch')
    with (pkg/name).open('xb') as f:
        f.write(data)
"""
    if ink_only:
        intro=intro.replace('# Tight Sheets V2','# Ink proof only (proof 1 is done and not repeated) · Tight Sheets V2')
    start=start.replace('tight-sheets-v2-results',folder)
    cells=[cell(intro,'markdown'),cell(start)]
    for name in assets:
        raw=(ROOT/name).read_bytes()
        source=raw.decode('utf8')
        if name.endswith('.py'):
            compile(source,name,'exec')
        assert "'''" not in source and source.endswith('\n')
        cells.append(cell("install_source("+repr(name)+",r'''"+source+"''',"+repr(hashlib.sha256(raw).hexdigest())+")\n"))
    cells.append(cell("""import runpy
runpy.run_path(str(pkg/'supervise.py'))['supervise'](started_proofs,pkg,results_dir,'PROGRAM')
""".replace('PROGRAM',program)))
    for i,c in enumerate(cells):
        if c['cell_type']=='code':
            compile(''.join(c['source']),f'cell-{i}','exec')
    if trial:
        cells[0]=cell('# Reader trial on noise. No papyrus data, nothing is measured.\n','markdown')
    return dict(cells=cells,nbformat=4,nbformat_minor=4,metadata={
        'kernelspec':{'name':'python3','language':'python','display_name':'Python 3'},
        'language_info':{'name':'python'},
        'kaggle':{'accelerator':'none' if trial else 'nvidiaTeslaT4','isGpuEnabled':not trial,'isInternetEnabled':True,
                  'language':'python','sourceType':'notebook'}})

if __name__=='__main__':
    (ROOT/'tight-sheets-v2-provas.ipynb').write_text(
        json.dumps(build(),ensure_ascii=False,indent=1)+'\n',encoding='utf8',newline='\n')
    (ROOT/'tight-sheets-v2-tinta.ipynb').write_text(
        json.dumps(build(True),ensure_ascii=False,indent=1)+'\n',encoding='utf8',newline='\n')
    (ROOT/'teste-do-leitor.ipynb').write_text(
        json.dumps(build(trial=True),ensure_ascii=False,indent=1)+'\n',encoding='utf8',newline='\n')
