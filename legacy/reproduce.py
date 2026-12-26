"""Regenerate tables in the current package. Run on an extracted working copy."""
from pathlib import Path
import os,sys,subprocess
root=Path(__file__).resolve().parent
os.chdir(root)
# summary creates pairs.csv for uncertainty and sizes.csv for decisions.
for script in ('run','validate','mechanism','local','sizing','refine','light','summary','uncertainty','decisions','transfer','check'):
    print('Starting '+script,flush=True)
    log={'summary':'summary','uncertainty':'offsets','decisions':'detail','transfer':'transfer'}.get(script)
    cmd=[sys.executable,script+'.py']
    if log:
        with open(root/'results'/(log+'.txt'),'w',encoding='utf-8') as f:
            subprocess.run(cmd,check=True,stdout=f)
    else:
        subprocess.run(cmd,check=True)
print('Finished')
