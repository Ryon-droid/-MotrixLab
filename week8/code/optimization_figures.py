"""Present the complete stress test outcomes and measured standing evidence."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,'font.size':10})


def main():
    a=json.loads((ROOT/'evidence/robustness/summary.json').read_text())
    b=json.loads((ROOT/'evidence/robustness_speed05/summary.json').read_text())
    labels=[r['id'] for r in a['results']]
    values=np.array([[0 if not r['two_regions_and_platform'] else 2 if r['strict_standing_3s'] else 1 for r in s['results']] for s in [a,b]])
    from matplotlib.colors import ListedColormap,BoundaryNorm
    fig,ax=plt.subplots(figsize=(12,3.5))
    ax.imshow(values,cmap=ListedColormap(['#c7756e','#e2bf77','#609b83']),norm=BoundaryNorm([-.5,.5,1.5,2.5],3),aspect='auto')
    for i in range(2):
        for j in range(len(labels)):ax.text(j,i,['未完成','到达','停稳'][values[i,j]],ha='center',va='center',fontsize=8,color='#142330')
    ax.set_xticks(np.arange(len(labels)),labels,rotation=60,ha='right',fontsize=8)
    ax.set_yticks([0,1],['0.6 m/s（保留）','0.5 m/s（对照）'])
    ax.set_title('同一模型、同一 21 组起点：完整记录；“停稳”包含两区进入、平台到达和 3 秒附加标准')
    fig.tight_layout();fig.savefig(ROOT/'evidence/robustness_comparison.png',dpi=180);plt.close(fig)

    p=np.load(ROOT/'evidence/optimized_baseline/trajectory.npz');t=p['time']
    linear=np.linalg.norm(p['linear_velocity'],axis=1);angular=np.linalg.norm(p['angular_velocity'],axis=1)
    fig,axs=plt.subplots(3,1,figsize=(10,6.5),sharex=True)
    axs[0].plot(t,linear,color='#245a82',label='实际线速度');axs[0].axhline(.1,color='#ba7950',ls='--',label='阈值 0.10 m/s');axs[0].set_ylabel('m/s')
    axs[1].plot(t,angular,color='#245a82',label='实际角速度');axs[1].axhline(.2,color='#ba7950',ls='--',label='阈值 0.20 rad/s');axs[1].set_ylabel('rad/s')
    axs[2].step(t,p['contacts'].sum(axis=1),where='post',color='#245a82',label='真实接触脚数');axs[2].axhline(3,color='#ba7950',ls='--',label='至少 3 脚');axs[2].set_ylabel('脚数');axs[2].set_ylim(-.2,4.3)
    for ax in axs:
        ax.axvspan(17.22,20.2,color='#83b69a',alpha=.25,label='首个连续停稳 3 秒区间')
        ax.axvline(20.2,color='#3a775d',ls=':');ax.grid(alpha=.2);ax.legend(loc='upper right',fontsize=8)
    axs[0].set_title('原起点延长回放至 30 秒：20.20 秒确认连续停稳 3 秒')
    axs[-1].set_xlabel('仿真时间 / s');axs[-1].set_xlim(0,30)
    fig.tight_layout();fig.savefig(ROOT/'evidence/standing_validation.png',dpi=180);plt.close(fig)


if __name__=='__main__':main()
