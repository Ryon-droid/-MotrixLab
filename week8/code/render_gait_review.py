"""Render a candidate side/close view from exact saved link poses for review."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import imageio_ffmpeg
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import task
from motrixsim.render import RenderApp,RenderSettings


def main():
    p=argparse.ArgumentParser();p.add_argument('trajectory',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--seconds',type=float,default=8);p.add_argument('--start-seconds',type=float,default=0);p.add_argument('--label',default='步态候选复核（未验收）');args=p.parse_args()
    states=np.load(args.trajectory)
    e=task.ArenaEnv(task.ArenaCfg(training=False,model_file=str(task.XML/'scene_week8_presentation.xml')),1);e.init_state()
    camera=next(c for c in e.model.cameras if c.name=='week8_close');camera.set_render_target('image',960,720)
    camera.position_track='fixed_world';camera.rotation_track='look_at_link';camera.track_target_link=e.model.get_link('base')
    r=RenderApp(headless=True,fps=50);r.launch(e.model,batch=1,render_settings=RenderSettings.performance())
    for _ in range(40):r.sync(e.state.data);time.sleep(.025)
    proc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','960x800','-r','25','-i','-','-an','-c:v','libx264','-threads','4','-preset','fast','-crf','19','-pix_fmt','yuv420p',str(args.output)],stdin=subprocess.PIPE)
    font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',21)
    samples=np.flatnonzero((states['time']>=args.start_seconds)&(states['time']<=args.seconds))[::2]
    for j,i in enumerate(samples):
        e.state.data.set_dof_pos(states['qpos'][i:i+1],e.model);e.model.forward_kinematic(e.state.data)
        r.sync(e.state.data);r.sync(states['link_poses'][i:i+1]);cap=r.get_camera(camera.index).capture();r.sync(None)
        deadline=time.monotonic()+10
        while True:
            r.sync(None);im=cap.take_image()
            if im is not None:break
            if time.monotonic()>deadline:raise RuntimeError('timeout')
            time.sleep(.002)
        canvas=Image.new('RGB',(960,800),'#142333');canvas.paste(Image.fromarray(im.pixels[:,:,:3]),(0,0));d=ImageDraw.Draw(canvas)
        c=states['contacts'][i]
        d.text((15,732),f"{args.label}  t={states['time'][i]:.2f}s  接触 FR/FL/RR/RL={''.join(str(int(v)) for v in c)}",font=font,fill='white')
        d.text((15,768),'参考步态 + 残差 PPO；真实轨迹近景重渲染，另附原始连续录像。',font=font,fill='#bed4df')
        proc.stdin.write(canvas.tobytes())
        if j in [25,30,35,40,45,50,55,60,250,500,625,750,875,1000]:canvas.save(args.output.parent/f'{args.output.stem}_{j:03d}.png')
    proc.stdin.close();assert proc.wait()==0
    print('SAVED',args.output,flush=True);os._exit(0)


if __name__=='__main__':main()
