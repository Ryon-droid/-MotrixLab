"""Plot recorded physical trajectories and commands, preserving raw evidence."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[1]


def main():
    meta=json.loads((ROOT/'evidence/ab_runs.json').read_text())
    fig,axs=plt.subplots(1,3,figsize=(14,4.2),constrained_layout=True)
    route=np.array([[0,0],[2,0],[2,2],[0,2]])
    axs[0].plot(*route.T,'k--',alpha=.4,label='reconstructed route')
    for i,label in enumerate('ABC',1):axs[0].annotate(label,route[i]+.06)
    for g,color in [('A','#2476b7'),('B','#e07724')]:
        a=np.load(ROOT/f'evidence/replay_{g}/trajectory.npz');pos=a['base_pos'][:,0]
        t=np.arange(1,len(pos)+1)*meta[g]['control_dt']
        label=f'{g}: slow_radius={meta[g]["slow_radius"]} m'
        axs[0].plot(pos[:,0],pos[:,1],color=color,label=label)
        axs[1].plot(t,a['commands_used'][:,0,0],color=color,label=g)
        axs[2].plot(t,a['local_linvel'][:,0,0],color=color,label=g)
    axs[0].set(xlabel='world x (m)',ylabel='world y (m)',title='Actual base trajectory');axs[0].axis('equal')
    axs[1].set(xlabel='simulation time (s)',ylabel='vx command (m/s)',title='Command supplied to actor')
    axs[2].set(xlabel='simulation time (s)',ylabel='actual body vx (m/s)',title='Measured physical velocity')
    for ax in axs:ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Week 7 | Authorized reconstruction | Same checkpoint, seed=42, num_envs=1')
    fig.savefig(ROOT/'evidence/ab_trajectory.png',dpi=170);plt.close(fig)


if __name__=='__main__':main()
