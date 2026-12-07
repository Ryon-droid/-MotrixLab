"""Plot the corrected policy's complete contacts, slip and ramp posture."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1]
plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,'font.size':10})


def main():
    p=np.load(ROOT/'evidence/gait_final/trajectory.npz');t=p['time'];q=p['pose'][:,3:7]
    fig,axs=plt.subplots(3,1,figsize=(11,7),sharex=True)
    axs[0].imshow(p['contacts'].T,origin='upper',aspect='auto',interpolation='none',extent=[t[0],t[-1],3.5,-.5],cmap='Blues',vmin=0,vmax=1)
    axs[0].set_yticks(range(4),['FR','FL','RR','RL']);axs[0].set_title('步态修正版：四脚交替支撑；终点过渡到四脚站立')
    speed=np.linalg.norm(p['linear_velocity'],axis=1);angular=np.linalg.norm(p['angular_velocity'],axis=1)
    axs[1].plot(t,speed,label='实际三维线速度 / m/s');axs[1].plot(t,angular,label='实际角速度 / rad/s',alpha=.6)
    axs[1].axvline(31.92,color='#42956d',ls='--',label='连续停稳 3 秒确认');axs[1].legend(fontsize=8);axs[1].grid(alpha=.2)
    pitch=np.arcsin(np.clip(2*(q[:,3]*q[:,1]-q[:,2]*q[:,0]),-1,1))*180/np.pi
    axs[2].plot(t,pitch,color='#28627d',label='机身俯仰 / °');axs[2].plot(t,p['pose'][:,2]*10,color='#ac7453',label='机身高度 ×10 / m')
    axs[2].set_xlabel('仿真时间 / s');axs[2].legend(fontsize=8);axs[2].grid(alpha=.2)
    fig.tight_layout();fig.savefig(ROOT/'evidence/gait_review/final_gait_measurements.png',dpi=180);plt.close(fig)
    frames=[(35,'平地交替步态 · 1.40 s'),(250,'坑洼区域 · 10.00 s'),(500,'斜坡 · 20.00 s'),(875,'四脚站立 · 35.00 s')]
    font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',25)
    sheet=Image.new('RGB',(1280,1140),'white');draw=ImageDraw.Draw(sheet)
    for i,(index,label) in enumerate(frames):
        path=ROOT/f'videos/VBot_步态修正版_近景_{index:03d}.png'
        img=Image.open(path).convert('RGB').resize((640,533),Image.Resampling.LANCZOS)
        x=(i%2)*640;y=(i//2)*570;sheet.paste(img,(x,y+35));draw.text((x+12,y+3),label,font=font,fill='#16445d')
    sheet.save(ROOT/'evidence/gait_review/final_gait_keyframes.png')


if __name__=='__main__':main()
