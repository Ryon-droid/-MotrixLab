"""Take real desktop screenshots of terminals displaying this run's evidence."""
import json
import subprocess
import tempfile
import time
from pathlib import Path
from PIL import ImageGrab
ROOT=Path(__file__).resolve().parents[1]


def capture(name,commands):
    with tempfile.NamedTemporaryFile(mode='w',suffix='.sh') as script:
        script.write('#!/bin/bash\nset -e\n'+commands+'\n');script.flush()
        proc=subprocess.Popen(['konsole','--separate','--hold','--hide-menubar','--hide-tabbar','--notransparency',
            '--workdir',str(ROOT),'-p','Font=DejaVu Sans Mono,11,-1,5,50,0,0,0,0,0',
            '-p','TerminalColumns=135','-p','TerminalRows=42','-e','/bin/bash',script.name],
            stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            time.sleep(2)
            ids=subprocess.check_output(['xdotool','search','--pid',str(proc.pid),'--class','konsole'],text=True).splitlines();wid=ids[-1]
            subprocess.run(['wmctrl','-ir',wid,'-b','remove,maximized_vert,maximized_horz'],check=True)
            subprocess.run(['wmctrl','-ir',wid,'-e','0,20,20,1380,900'],check=True)
            subprocess.run(['xdotool','windowactivate','--sync',wid],check=True)
            time.sleep(2)
            values=subprocess.check_output(['xdotool','getwindowgeometry','--shell',wid],text=True)
            geom=dict(line.split('=',1) for line in values.splitlines())
            x,y,w,h=(int(geom[k]) for k in ['X','Y','WIDTH','HEIGHT'])
            ImageGrab.grab(xdisplay=':20').crop((x,y,x+w,y+min(h,800 if name=='training_terminal' else 390 if name.startswith('parameters_') else 440))).save(ROOT/'evidence'/f'{name}.png')
        finally:proc.terminate();proc.wait(timeout=10)


def main():
    run=json.loads((ROOT/'evidence/ab_runs.json').read_text())['checkpoint']
    checkpoint=Path(run).relative_to(ROOT)
    capture('training_terminal',"cat evidence/train/command.txt\nprintf '\\n--- Actual saved training output (tail) ---\\n'\ntail -31 evidence/train/train_terminal.log\nprintf '\\nExit code: ';cat evidence/train/exit_code.txt")
    capture('run_files_terminal',f"ls -lh '{checkpoint.parent.parent}'\nprintf '\\n--- checkpoints ---\\n'\nls -lh '{checkpoint.parent}'\nprintf '\\n--- checkpoint SHA-256 ---\\n'\nsha256sum '{checkpoint}'")
    for group in 'AB':
        capture(f'parameters_{group}_terminal',f"printf 'Group {group}: actual stdout from a fresh replay process\\n'\nrg 'slow-radius-check|EVIDENCE|Loading|model|policy' evidence/replay_{group}/terminal.log\nprintf '\\n--- Actual configuration snapshot ---\\n'\nrg -n 'class WaypointTaskCfg|slow_radius' evidence/replay_{group}/cfg.py")


if __name__=='__main__':main()
