"""Reconstructed navigation rules; the course package was not available."""
import numpy as np


def command_from_target(position, yaw, target, *, slow_radius=0.8,
                        linear_kp=0.8, max_forward=0.6, max_lateral=0.4,
                        stop_radius=0.25, heading_kp=1.2, max_yaw_rate=0.8):
    delta = np.asarray(target) - np.asarray(position)
    distance = np.linalg.norm(delta, axis=-1)
    c, s = np.cos(yaw), np.sin(yaw)
    body_x = c * delta[..., 0] + s * delta[..., 1]
    body_y = -s * delta[..., 0] + c * delta[..., 1]
    heading = np.arctan2(body_y, body_x)
    heading_factor = np.clip(np.cos(heading), 0.0, 1.0)
    approach_factor = np.clip(distance / slow_radius, 0.0, 1.0)
    vx = np.clip(linear_kp * body_x, -max_forward, max_forward) * heading_factor * approach_factor
    vy = np.clip(linear_kp * body_y, -max_lateral, max_lateral) * heading_factor * approach_factor
    wz = np.clip(heading_kp * heading, -max_yaw_rate, max_yaw_rate)
    commands = np.stack([vx, vy, wz], axis=-1).astype(np.float32)
    commands[distance <= stop_radius] = 0.0
    return commands, distance


def advance_route(index, completed, distance, arrival_radius):
    reached = distance <= arrival_radius
    next_index = np.where(reached & (index < 2), index + 1, index)
    next_completed = np.maximum(completed, np.where(reached, index + 1, 0))
    return next_index.astype(np.int32), next_completed.astype(np.int32)


def consecutive_stand(previous, stable, final_stage, required_steps):
    steps = np.where(stable & final_stage, previous + 1, 0).astype(np.int32)
    return steps, steps >= required_steps
