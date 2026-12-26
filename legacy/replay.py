"""Run in a copy. Use --all to rebuild the benchmark stage before the pilot."""
import subprocess,sys
from pathlib import Path
cwd=Path(__file__).resolve().parent
def call(script,*args):
    print('Running',script,*args,flush=True)
    subprocess.run([sys.executable,script+'.py',*args],check=True,cwd=cwd)
if __name__=='__main__':
    if '--all' in sys.argv:call('reproduce')
    call('check')
    call('grid/verify_grid')
    call('grid/screen')
    if '--check' not in sys.argv:
        nets=['R','C','10_4','17_2','14_2','1_2','4_6']
        call('external','CA','128',*nets[:2])
        call('external','CA','64',*nets[2:])
        for src in ['AU','HR']:call('external',src,'64',*nets)
        for script in ['engineering','summarise_external','influence','independent']:call(script)
    call('check_pilot')
