"""Render two native views of the same saved states, with measured HUD values."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg
import task
from motrixsim.render import RenderApp,RenderSettings

ROOT=task.ROOT


def main():
    source=ROOT/'evidence/optimized_baseline'
    states=np.load(source/'trajectory.npz')
    summary=json.loads((source/'summary.json').read_text())
    audit=json.loads((ROOT/'evidence/optimization_verification.json').read_text())
    e=task.ArenaEnv(task.ArenaCfg(training=False,model_file=str(task.XML/'scene_week8_presentation.xml')),1)
    e.init_state()
    for camera in e.model.cameras:camera.set_render_target('image',960,720)
    close=next(c for c in e.model.cameras if c.name=='week8_close')
    close.position_track='fixed_world';close.rotation_track='look_at_link';close.track_target_link=e.model.get_link('base')
    render=RenderApp(headless=True,fps=50)
    render.launch(e.model,batch=1,render_settings=RenderSettings.performance())
    for _ in range(40):render.sync(e.state.data);time.sleep(.025)
    output=ROOT/'videos/VBot_双视角_状态展示.mp4'
    proc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
                           '-s','1920x1080','-r','25','-i','-','-an','-c:v','libx264','-threads','4','-preset','fast',
                           '-crf','19','-pix_fmt','yuv420p',str(output)],stdin=subprocess.PIPE)
    fonts='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    title=ImageFont.truetype(fonts,30);normal=ImageFont.truetype(fonts,27);small=ImageFont.truetype(fonts,22)
    samples=np.arange(0,len(states['time']),2)
    standing_steps=0;standing_times=[]
    for valid in states['strict_standing']:
        standing_steps=standing_steps+1 if valid else 0;standing_times.append(standing_steps*.02)
    manifest_frames=[]
    for frame,i in enumerate(samples):
        # State restoration is visual playback only: there is no physics integration here.
        e.state.data.set_dof_pos(states['qpos'][i:i+1],e.model)
        e.state.data.set_dof_vel(states['qvel'][i:i+1])
        e.model.forward_kinematic(e.state.data)
        if not np.array_equal(e.state.data.dof_pos[0],states['qpos'][i]):raise RuntimeError('state mismatch')
        # The old solver's cached post-step link transforms can differ slightly
        # from forward kinematics. Use the exact saved link poses for geometry;
        # generalized coordinates are restored only to update the follow camera.
        render.sync(e.state.data)
        render.sync(states['link_poses'][i:i+1])
        captures=[render.get_camera(c.index).capture() for c in e.model.cameras]
        render.sync(None);images=[None,None];deadline=time.monotonic()+10
        while any(im is None for im in images):
            render.sync(None)
            for j,cap in enumerate(captures):
                if images[j] is None:
                    raw=cap.take_image()
                    if raw is not None:images[j]=Image.fromarray(raw.pixels[:,:,:3])
            if time.monotonic()>deadline:raise RuntimeError('capture timeout')
            if any(im is None for im in images):time.sleep(.002)
        t=float(states['time'][i]);pose=states['pose'][i]
        canvas=Image.new('RGB',(1920,1080),'#101d2c');draw=ImageDraw.Draw(canvas)
        canvas.paste(images[0],(0,100));canvas.paste(images[1],(960,100))
        draw.text((28,12),'VBot 越障导航  |  全景 + 跟随近景',font=title,fill='#f0f6fb')
        draw.text((28,57),'同一真实轨迹逐帧重渲染 · 正常速度 · 原始连续录像另附',font=small,fill='#c1d0e0')
        draw.text((1440,25),f'仿真时间  {t:05.2f} s',font=title,fill='#8fe0ca')
        target=['中央笑脸','中央 GO','2026 平台'][int(states['target_index'][i])]
        collected=sum(ev['event']=='scoring_region_entered' and ev['time']<=t+1e-7 for ev in summary['events'])
        speed=float(np.linalg.norm(states['linear_velocity'][i]));angular=float(np.linalg.norm(states['angular_velocity'][i]))
        draw.text((28,842),f'当前目标：{target}     区域进入记录：{collected}/2     真实接触：{states["contacts"][i].sum()}/4 脚',font=normal,fill='#f0f6fb')
        draw.text((28,889),f'机身位置 x={pose[0]:+.2f}  y={pose[1]:+.2f}  z={pose[2]:.2f} m',font=normal,fill='#c1d0e0')
        draw.text((1000,842),f'实际线速度 {speed:.3f} m/s     角速度 {angular:.3f} rad/s',font=normal,fill='#f0f6fb')
        confirmed=audit['standing']['confirmed_time']
        status='已确认连续停稳 3 秒' if t>=confirmed else f'当前连续停稳：{standing_times[i]:.2f}/3.00 s'
        draw.text((1000,889),status,font=normal,fill='#8fe0ca' if t>=confirmed else '#f2ca83')
        draw.text((28,953),'停稳标准：四脚在平台内、至少三脚接触、线速度 ≤ 0.10 m/s、角速度 ≤ 0.20 rad/s',font=small,fill='#c1d0e0')
        draw.text((28,996),'区域进入为课程作业记录；附加停稳和接触标准为本地核验，不代表赛事正式计分。',font=small,fill='#c1d0e0')
        proc.stdin.write(canvas.tobytes())
        if frame in [0,102,289,505,750]:canvas.save(ROOT/f'evidence/presentation_{frame:04d}.png')
        manifest_frames.append({'frame':frame,'trajectory_sample':int(i),'simulation_time':t})
        if frame%125==0:print('rendered',frame,'t',t,flush=True)
    proc.stdin.close()
    if proc.wait()!=0:raise RuntimeError('ffmpeg failed')
    manifest={'video':str(output.relative_to(ROOT)),'frames':len(samples),'fps':25,'resolution':[1920,1080],
              'source_trajectory':'evidence/optimized_baseline/trajectory.npz',
              'source_trajectory_sha256':hashlib.sha256((source/'trajectory.npz').read_bytes()).hexdigest(),
              'video_sha256':hashlib.sha256(output.read_bytes()).hexdigest(),
              'method':'Both views render the exact saved link poses at each timestamp; generalized coordinates update the follow camera. No physics integration, skipped periods, interpolation or speed changes. Original raw live replay retained separately.',
              'mapping':manifest_frames}
    (ROOT/'evidence/presentation_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print('completed',output,flush=True);os._exit(0)


if __name__=='__main__':main()
