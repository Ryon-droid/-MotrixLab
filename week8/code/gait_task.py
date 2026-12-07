"""Candidate gait-conditioned residual PPO; all locomotion comes from joint torques.

A diagonal trot reference supplies a bounded kinematic prior. PPO learns residual
joint offsets; this hybrid controller must be disclosed, not called an unguided
policy. The old navigation checkpoint is not compatible with the added phase obs.
"""
from dataclasses import dataclass
import os
import gymnasium as gym
import numpy as np
from motrix_envs import registry
from motrix_envs.math.quaternion import Quaternion
import task as original

ROOT, XML = original.ROOT, original.XML
TASK = 'vbot-week8-gait'


@registry.envcfg(TASK)
@dataclass
class ArenaCfg(original.ArenaCfg):
    sim_dt: float = .005
    ctrl_dt: float = .02
    max_speed: float = .35
    action_scale: float = .18
    kp: float = 80.
    kd: float = 3.
    solver_iterations: int = 40
    max_episode_seconds: float = 12.
    gait_period: float = .5
    stance_ratio: float = .6
    foot_clearance: float = .10
    standing_height: float = .30
    terrain_aware: bool = False
    pitch_feedback_sign: float = -1.
    stop_radius: float = .3
    stand_residual_scale: float = 0.


@registry.env(TASK,'np')
class ArenaEnv(original.ArenaEnv):
    def __init__(self,cfg,num_envs=1):
        super().__init__(cfg,num_envs)
        self._observation_space=gym.spaces.Box(-np.inf,np.inf,(50,),dtype=np.float32)
        self.foot_links=[self.model.get_link(n+'_foot') for n in ['FR','FL','RR','RL']]
        self.stage=int(os.environ.get('WEEK8_GAIT_STAGE','0'))
        self.phase_offsets=np.array([0.,.5,.5,0.],dtype=np.float32)

    def phase(self,info):
        return (info['elapsed'][:,None]/self.cfg.gait_period+self.phase_offsets)%1.

    def commands(self,data,info):
        cmd=super().commands(data,info)
        distance=np.linalg.norm(info['target']-self.pose(data)[:,:2],axis=1)
        cmd[distance<self.cfg.stop_radius]=0.
        return cmd

    def reference(self,data,info):
        cfg=self.cfg;cmd=self.commands(data,info)
        phase=self.phase(info);stance=phase<cfg.stance_ratio
        swing=np.clip((phase-cfg.stance_ratio)/(1-cfg.stance_ratio),0,1)
        # Keep the trot oscillator active during in-place turns. Stopping it
        # whenever vx approached zero prevented the robot from correcting yaw.
        moving=((cmd[:,0]>.035)|(np.abs(cmd[:,2])>.08)).astype(float)
        startup=np.clip((info['elapsed']-.3)/.4,0.,1.)
        gain=moving*startup
        speed=cmd[:,0,None] + cmd[:,2,None]*np.array([.15,-.15,.15,-.15])
        length=np.clip(speed*cfg.gait_period*cfg.stance_ratio,-.14,.14)*gain[:,None]
        x=np.where(stance,.5-phase/cfg.stance_ratio,-.5+.5*(1-np.cos(np.pi*swing)))*length
        z=-cfg.standing_height+cfg.foot_clearance*np.sin(np.pi*swing)*gain[:,None]
        q=self.pose(data)[:,3:7]
        gravity=Quaternion.rotate_inverse(q,np.tile([0.,0.,-1.],(data.shape[0],1)))
        # A small bounded geometric attitude feedback helps the seed gait remain
        # upright before PPO learning. It changes only desired joint positions.
        z=z+cfg.pitch_feedback_sign*np.clip(gravity[:,0,None]*np.array([.18,.18,-.18,-.18]),-.03,.03)
        if cfg.terrain_aware:
            pose=self.pose(data)
            yaw=np.arctan2(2*(q[:,3]*q[:,2]+q[:,0]*q[:,1]),1-2*(q[:,1]**2+q[:,2]**2))
            xbody=x+np.array([.18453,.18453,-.18453,-.18453])
            ybody=np.array([-.1485,.1485,-.1485,.1485])[None,:]
            wx=pose[:,0,None]+np.cos(yaw)[:,None]*xbody-np.sin(yaw)[:,None]*ybody
            wy=pose[:,1,None]+np.sin(yaw)[:,None]*xbody+np.cos(yaw)[:,None]*ybody
            height=self.terrain_height(wx,wy)
            z+=np.clip(height-height.mean(axis=1,keepdims=True),-.07,.10)
        z=np.clip(z,-.39,-.16)
        l1,l2=.1985,.214
        knee=-np.arccos(np.clip((x*x+z*z-l1*l1-l2*l2)/(2*l1*l2),-.98,.98))
        thigh=np.arctan2(-x,-z)-np.arctan2(l2*np.sin(knee),l1+l2*np.cos(knee))
        hip=np.clip(-.3*gravity[:,1,None],-.1,.1)*np.ones_like(thigh)
        return np.stack([hip,thigh,knee],axis=-1).reshape(-1,12).astype(np.float32)

    def reset(self,data,done=None):
        if self.cfg.training and self.stage==0:
            self.total_steps=0
        obs,info=super().reset(data,done)
        if self.cfg.training and self.stage>=2:
            yaw=np.pi/2+np.random.uniform(-.45,.45,data.shape[0])
            qpos=data.dof_pos.copy()
            qpos[:,6:10]=np.stack([np.zeros(len(yaw)),np.zeros(len(yaw)),np.sin(yaw/2),np.cos(yaw/2)],axis=1)
            data.set_dof_pos(qpos,self.model);self.model.forward_kinematic(data)
        info['elapsed']=np.zeros(data.shape[0],dtype=np.float32)
        info['foot_position']=np.stack([f.get_position(data) for f in self.foot_links],axis=1)
        return self.observation(data,info),info

    def observation(self,data,info):
        base=super().observation(data,info)
        elapsed=info.get('elapsed',np.zeros(data.shape[0]))
        angle=elapsed*2*np.pi/self.cfg.gait_period
        return np.concatenate([base,np.sin(angle)[:,None],np.cos(angle)[:,None]],axis=1).astype(np.float32)

    def apply_action(self,actions,state):
        super().apply_action(np.clip(actions,-1.,1.),state)
        state.info['elapsed']+=self.cfg.ctrl_dt
        return state

    def physics_step(self):
        data=self.state.data
        self.reference_target=self.reference(data,self.state.info)
        cmd=self.commands(data,self.state.info)
        moving=(cmd[:,0]>.035)|(np.abs(cmd[:,2])>.08)
        gain=np.where(moving,1.,self.cfg.stand_residual_scale)
        self.applied_residual=self.state.info['actions']*gain[:,None]
        target=self.reference_target+self.cfg.action_scale*self.applied_residual
        for _ in range(self.cfg.sim_substeps):
            tau=self.cfg.kp*(target-self._body.get_joint_dof_pos(data))-self.cfg.kd*self._body.get_joint_dof_vel(data)
            data.actuator_ctrls=np.clip(tau,-self.limits,self.limits)
            self.model.step(data)

    def update_state(self,state):
        super().update_state(state)
        data,info=state.data,state.info
        _,contacts=self.contacts(data)
        feet=np.stack([f.get_position(data) for f in self.foot_links],axis=1)
        foot_velocity=(feet-info['foot_position'])/self.cfg.ctrl_dt
        slip=np.square(foot_velocity[:,:,:2]).sum(axis=2)*contacts*info['last_gait_contacts'] if 'last_gait_contacts' in info else np.zeros_like(contacts,dtype=float)
        info['last_gait_contacts']=contacts.copy()
        info['foot_position']=feet.copy()
        phase=self.phase(info);expected=phase<self.cfg.stance_ratio
        moving=self.commands(data,info)[:,0]>.035
        gait_match=np.mean(contacts==expected,axis=1)
        joint_error=np.mean(np.square(self._body.get_joint_dof_pos(data)-self.reference_target),axis=1)
        action=np.mean(np.square(info['actions']),axis=1)
        terms={
            'gait_contact':1.5*gait_match*moving,
            'foot_slip':-2.*np.clip(slip.sum(axis=1),0,4.),
            'reference_tracking':.8*np.exp(-joint_error/.04),
            'bounded_residual':-.1*action,
            'flight':-1.*(~contacts.any(axis=1))*moving,
            'four_feet_standing':.8*(contacts.sum(axis=1)==4)*(~moving),
        }
        if self.stage>=2:
            pose=self.pose(data);q=pose[:,3:7]
            yaw=np.arctan2(2*(q[:,3]*q[:,2]+q[:,0]*q[:,1]),1-2*(q[:,1]**2+q[:,2]**2))
            delta=info['target']-pose[:,:2]
            desired=np.arctan2(delta[:,1],delta[:,0])
            up=np.stack([2*(q[:,0]*q[:,2]+q[:,3]*q[:,1]),
                         2*(q[:,1]*q[:,2]-q[:,3]*q[:,0]),
                         1-2*(q[:,0]**2+q[:,1]**2)],axis=1)
            slope=np.where((pose[:,1]>2.)&(pose[:,1]<6.83),np.pi/12,0.)
            normal=np.stack([np.zeros_like(slope),-np.sin(slope),np.cos(slope)],axis=1)
            terms['heading_alignment']=1.5*np.cos(desired-yaw)*moving
            terms['surface_alignment']=-3.*np.square(up-normal).sum(axis=1)
            terms['four_feet_stance_deficit']=-1.*(4-contacts.sum(axis=1))*(~moving)
        state.reward+=sum(terms.values()).astype(np.float32)*self.cfg.ctrl_dt
        info['Reward'].update({k:(v*self.cfg.ctrl_dt).astype(np.float32) for k,v in terms.items()})
        info['metrics'].update({'gait_match':gait_match,'foot_slip':np.sqrt(slip).mean(axis=1),'reference_error':joint_error})
        state.obs=self.observation(data,info)
        return state


def register_training():
    from motrix_rl.registry import rlcfg
    from motrix_rl.skrl.cfg import PPOCfg

    @rlcfg(TASK,backend='torch')
    @dataclass
    class GaitPPO(PPOCfg):
        seed:int=42
        num_envs:int=256
        play_num_envs:int=1
        max_env_steps:int=256*24000
        check_point_interval:int=1200
        rollouts:int=24
        learning_epochs:int=5
        mini_batches:int=4
        learning_rate:float=3e-4
        learning_rate_scheduler_kl_threshold:float=.01
        policy_hidden_layer_sizes:tuple=(256,128,64)
        value_hidden_layer_sizes:tuple=(256,128,64)
        share_policy_value_features:bool=False
        entropy_loss_scale:float=.001
