#!/usr/bin/env python3
# Copyright (c) 2026 BeingBeyond Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

"""
Being-H Deployment Script for LeRobot
使用Being-H远程服务器进行推理，控制本地机器人
"""

import argparse
import time
from collections import deque
from pathlib import Path
from typing import Dict, Any

import numpy as np
import torch
from PIL import Image
import cv2

from beingh_client import BeingHInferenceClient
from lerobot.robots import make_robot_from_config
from lerobot.robots.bi_so_follower import BiSOFollowerConfig
from lerobot.robots.so_follower import SOFollowerConfig
from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.utils.visualization_utils import init_rerun, log_rerun_data


class BeingHPolicy:
    """
    Being-H策略包装器，实现与lerobot兼容的接口
    内部维护action queue，类似pi0的实现
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 5555,
        action_chunk_size: int = 50,
        timeout_ms: int = 15000,
        api_token: str = None,
        task_instruction: str = "Complete the task",
    ):
        """
        初始化Being-H策略

        Args:
            host: Being-H服务器地址
            port: Being-H服务器端口
            action_chunk_size: 动作chunk大小（应与训练时一致）
            timeout_ms: 超时时间（毫秒）
            api_token: API token（可选）
            task_instruction: 任务指令（必需）
        """
        self.client = BeingHInferenceClient(
            host=host,
            port=port,
            timeout_ms=timeout_ms,
            api_token=api_token,
        )

        self.action_chunk_size = action_chunk_size
        self.task_instruction = task_instruction
        self._action_queue = deque(maxlen=action_chunk_size)

        # 测试连接
        if not self.client.ping():
            raise RuntimeError(f"无法连接到Being-H服务器: {host}:{port}")

        print(f"✅ Being-H策略已初始化")
        print(f"   服务器: {host}:{port}")
        print(f"   Action chunk size: {action_chunk_size}")
        print(f"   Task instruction: {task_instruction}")

    def _convert_observation(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        """
        转换lerobot观测格式到Being-H格式

        lerobot格式:
        - 'left_shoulder_pan.pos', 'left_shoulder_lift.pos', ..., 'left_gripper.pos'
        - 'right_shoulder_pan.pos', 'right_shoulder_lift.pos', ..., 'right_gripper.pos'
        - 'left_handeye', 'left_front', 'right_handeye', 'right_global' (images)

        Being-H格式 (按照BiSOFollowerDataConfig):
        - 'state.left_arm_joints': numpy array (5,)
        - 'state.left_gripper': numpy array (1,)
        - 'state.right_arm_joints': numpy array (5,)
        - 'state.right_gripper': numpy array (1,)
        - 'video.left_handeye', 'video.left_front', etc. (PIL Images)
        """
        # 首次调用时打印观测键，帮助调试
        if not hasattr(self, '_printed_obs_keys'):
            print(f"\n📋 lerobot观测键: {list(observation.keys())}")
            self._printed_obs_keys = True

        beingh_obs = {}

        # 收集关节状态并分组
        # Left arm: 5 joints
        left_arm_joints = [
            observation.get('left_shoulder_pan.pos', 0.0),
            observation.get('left_shoulder_lift.pos', 0.0),
            observation.get('left_elbow_flex.pos', 0.0),
            observation.get('left_wrist_flex.pos', 0.0),
            observation.get('left_wrist_roll.pos', 0.0),
        ]
        beingh_obs['state.left_arm_joints'] = np.array(left_arm_joints, dtype=np.float32)

        # Left gripper: 1 dimension
        beingh_obs['state.left_gripper'] = np.array([observation.get('left_gripper.pos', 0.0)], dtype=np.float32)

        # Right arm: 5 joints
        right_arm_joints = [
            observation.get('right_shoulder_pan.pos', 0.0),
            observation.get('right_shoulder_lift.pos', 0.0),
            observation.get('right_elbow_flex.pos', 0.0),
            observation.get('right_wrist_flex.pos', 0.0),
            observation.get('right_wrist_roll.pos', 0.0),
        ]
        beingh_obs['state.right_arm_joints'] = np.array(right_arm_joints, dtype=np.float32)

        # Right gripper: 1 dimension
        beingh_obs['state.right_gripper'] = np.array([observation.get('right_gripper.pos', 0.0)], dtype=np.float32)

        # 转换相机图像 (使用video.前缀，与训练时的VIDEO_KEYS一致)
        camera_mapping = {
            'left_handeye': 'video.left_handeye',
            'left_front': 'video.left_front',
            'right_handeye': 'video.right_handeye',
            'right_global': 'video.right_global',
        }

        for lerobot_key, beingh_key in camera_mapping.items():
            if lerobot_key in observation:
                img = observation[lerobot_key]
                # 转换为numpy array格式 (Being-H期望numpy array，不是PIL Image)
                if isinstance(img, Image.Image):
                    img = np.array(img)
                elif not isinstance(img, np.ndarray):
                    print(f"⚠️  警告: 相机 {lerobot_key} 格式不支持")
                    continue
                beingh_obs[beingh_key] = img

        return beingh_obs


    def select_action(self, observation: Dict[str, Any]) -> np.ndarray:
        """
        选择动作（与lerobot策略接口兼容）

        Args:
            observation: 观测字典，包含:
                - motor states: 'left_shoulder_pan', 'left_shoulder_lift', etc.
                - camera images: 'left_handeye', 'left_front', etc.

        Returns:
            action: numpy array (12,) - 单步动作
        """
        # 如果action queue为空，从服务器获取新的action chunk
        if len(self._action_queue) == 0:
            # 转换lerobot观测格式到Being-H格式
            beingh_observation = self._convert_observation(observation)

            # 添加任务指令
            beingh_observation['language.instruction'] = self.task_instruction

            action_dict = self.client.get_action(beingh_observation)

            # Being-H返回的是字典，包含各个modality的动作（已反归一化）
            # 需要按照正确顺序拼接成12维动作
            # 顺序：[left_arm(5), left_gripper(1), right_arm(5), right_gripper(1)]

            # 提取各部分（每部分shape: (chunk_size, dim)）
            left_arm = np.array(action_dict['action.left_arm_joints'])      # (chunk_size, 5)
            left_gripper = np.array(action_dict['action.left_gripper'])     # (chunk_size, 1)
            right_arm = np.array(action_dict['action.right_arm_joints'])    # (chunk_size, 5)
            right_gripper = np.array(action_dict['action.right_gripper'])   # (chunk_size, 1)

            # 拼接成完整的12维动作
            # actions shape: (chunk_size, 12)
            actions = np.concatenate([
                left_arm,      # dims 0-4
                left_gripper,  # dim 5
                right_arm,     # dims 6-10
                right_gripper, # dim 11
            ], axis=1)

            # 将chunk中的每个action加入队列
            for i in range(len(actions)):
                self._action_queue.append(actions[i])

            print(f"🔄 从Being-H获取新的action chunk: {len(actions)} actions")

        # 从队列中取出一个action (numpy array, shape: (12,))
        action_array = self._action_queue.popleft()

        # 转换为lerobot期望的字典格式
        action_dict = {
            'left_shoulder_pan.pos': float(action_array[0]),
            'left_shoulder_lift.pos': float(action_array[1]),
            'left_elbow_flex.pos': float(action_array[2]),
            'left_wrist_flex.pos': float(action_array[3]),
            'left_wrist_roll.pos': float(action_array[4]),
            'left_gripper.pos': float(action_array[5]), 
            'right_shoulder_pan.pos': float(action_array[6]),
            'right_shoulder_lift.pos': float(action_array[7]),
            'right_elbow_flex.pos': float(action_array[8]),
            'right_wrist_flex.pos': float(action_array[9]),
            'right_wrist_roll.pos': float(action_array[10]),
            'right_gripper.pos': float(action_array[11]),  
        }

        return action_dict

    def reset(self):
        """重置策略状态"""
        self._action_queue.clear()
        print("🔄 策略状态已重置")


def display_cameras(observation: Dict[str, Any], window_name: str = "Robot Cameras"):
    """
    显示相机画面

    Args:
        observation: 观测字典，包含相机图像
        window_name: OpenCV窗口名称
    """
    # 收集所有相机图像
    camera_images = []
    camera_names = []

    for key, value in observation.items():
        if key.startswith("observation.images."):
            camera_name = key.replace("observation.images.", "")
            camera_names.append(camera_name)

            # 转换为numpy array (OpenCV格式)
            if isinstance(value, Image.Image):
                img = np.array(value)
            else:
                img = value

            # 转换RGB到BGR (OpenCV使用BGR)
            if len(img.shape) == 3 and img.shape[2] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

            # 添加相机名称标签
            img_with_label = img.copy()
            cv2.putText(
                img_with_label,
                camera_name,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

            camera_images.append(img_with_label)

    if not camera_images:
        return

    # 根据相机数量排列显示
    num_cameras = len(camera_images)

    if num_cameras == 1:
        combined = camera_images[0]
    elif num_cameras == 2:
        # 横向排列
        combined = np.hstack(camera_images)
    elif num_cameras == 3:
        # 上1下2排列
        top = camera_images[0]
        bottom = np.hstack(camera_images[1:3])
        # 调整尺寸使宽度一致
        if top.shape[1] != bottom.shape[1]:
            scale = bottom.shape[1] / top.shape[1]
            new_height = int(top.shape[0] * scale)
            top = cv2.resize(top, (bottom.shape[1], new_height))
        combined = np.vstack([top, bottom])
    elif num_cameras == 4:
        # 2x2排列
        top = np.hstack(camera_images[0:2])
        bottom = np.hstack(camera_images[2:4])
        combined = np.vstack([top, bottom])
    else:
        # 更多相机：尽量排成方形
        cols = int(np.ceil(np.sqrt(num_cameras)))
        rows = int(np.ceil(num_cameras / cols))

        # 填充空白图像
        while len(camera_images) < rows * cols:
            camera_images.append(np.zeros_like(camera_images[0]))

        # 按行组合
        row_images = []
        for i in range(rows):
            row = np.hstack(camera_images[i * cols : (i + 1) * cols])
            row_images.append(row)
        combined = np.vstack(row_images)

    # 显示
    cv2.imshow(window_name, combined)
    cv2.waitKey(1)  # 非阻塞，1ms延迟


def deploy_beingh(
    left_arm_port: str,
    right_arm_port: str,
    robot_id: str = "bi_so_101",
    task_instruction: str = "Complete the task",
    beingh_host: str = "localhost",
    beingh_port: int = 5555,
    action_chunk_size: int = 50,
    fps: int = 30,
    num_episodes: int = 10,
    max_steps_per_episode: int = 500,
    warmup_steps: int = 10,
    display_cameras_flag: bool = True,
    camera_indices: dict = None,
    display_data: int = 1,
    display_ip: str = None,
    display_port: int = None,
    display_compressed_images: int = 0,
):
    """
    使用Being-H策略部署到真实机器人

    Args:
        left_arm_port: 左臂串口 (e.g., /dev/ttyACM0)
        right_arm_port: 右臂串口 (e.g., /dev/ttyACM1)
        robot_id: 机器人ID
        beingh_host: Being-H服务器地址
        beingh_port: Being-H服务器端口
        action_chunk_size: 动作chunk大小
        fps: 控制频率 (默认30Hz，与lerobot_record一致)
        num_episodes: 运行的episode数量
        max_steps_per_episode: 每个episode的最大步数
        warmup_steps: 预热步数（不执行动作）
        display_cameras_flag: 是否显示相机画面
        camera_indices: 相机索引字典 (e.g., {"left_handeye": 0, "right_handeye": 1, ...})
    """
    print("=" * 60)
    print("Being-H Real Robot Deployment")
    print("=" * 60)
    print(f"Robot ID: {robot_id}")
    print(f"Left arm port: {left_arm_port}")
    print(f"Right arm port: {right_arm_port}")
    print(f"Being-H server: {beingh_host}:{beingh_port}")
    print(f"Action chunk size: {action_chunk_size}")
    print(f"Control frequency: {fps} Hz")
    print(f"Episodes: {num_episodes}")
    print("=" * 60)

    # 配置相机
    if camera_indices is None:
        # 默认相机配置（根据你的实际相机索引调整）
        camera_indices = {
            "left_handeye": 6, 
            "left_front": 0,
            "right_handeye": 4, 
            "right_global": 2, 
        }

    left_cameras = {}
    right_cameras = {}

    for cam_name, cam_idx in camera_indices.items():
        cam_config = OpenCVCameraConfig(
            index_or_path=cam_idx,
            width=640,
            height=480,
            fps=fps,
        )
        if cam_name.startswith("left_"):
            left_cameras[cam_name.replace("left_", "")] = cam_config
        elif cam_name.startswith("right_"):
            right_cameras[cam_name.replace("right_", "")] = cam_config

    # 创建机器人配置
    left_arm_config = SOFollowerConfig(
        port=left_arm_port,
        cameras=left_cameras,
    )

    right_arm_config = SOFollowerConfig(
        port=right_arm_port,
        cameras=right_cameras,
    )

    robot_config = BiSOFollowerConfig(
        id=robot_id,
        left_arm_config=left_arm_config,
        right_arm_config=right_arm_config,
    )

    # 初始化机器人
    print("\n📡 连接机器人...")
    robot = make_robot_from_config(robot_config)
    robot.connect()

    # 初始化Being-H策略
    print("\n🤖 初始化Being-H策略...")
    policy = BeingHPolicy(
        host=beingh_host,
        port=beingh_port,
        action_chunk_size=action_chunk_size,
        task_instruction=task_instruction,
    )

    # 初始化Rerun可视化
    if display_data:
        print("\n📊 初始化Rerun可视化...")
        init_rerun(session_name="deployment", ip=display_ip, port=display_port)

    # 控制循环参数
    dt = 1.0 / fps

    # 创建OpenCV窗口（仅在有GUI支持时）
    if display_cameras_flag:
        try:
            cv2.namedWindow("Robot Cameras", cv2.WINDOW_NORMAL)
        except cv2.error:
            print("⚠️  警告: 无法创建OpenCV窗口（无GUI支持），禁用相机显示")
            display_cameras_flag = False

    try:
        for episode_idx in range(num_episodes):
            print(f"\n{'=' * 60}")
            print(f"Episode {episode_idx + 1}/{num_episodes}")
            print(f"{'=' * 60}")

            # 重置策略和机器人
            policy.reset()

            # 等待用户准备
            input("按Enter开始episode...")

            step = 0
            episode_start_time = time.time()

            while step < max_steps_per_episode:
                step_start_time = time.time()

                # 获取观测
                observation = robot.get_observation()
                # print(observation)

                # 显示相机画面
                if display_cameras_flag:
                    display_cameras(observation, window_name="Robot Cameras")

                # 预热阶段：只观测，不执行动作
                if step < warmup_steps:
                    print(f"⏳ 预热中... ({step + 1}/{warmup_steps})")
                    time.sleep(dt)
                    step += 1
                    continue

                # 使用Being-H策略选择动作
                action = policy.select_action(observation)
                # print(action)

                # 记录到Rerun
                if display_data:
                    log_rerun_data(
                        observation=observation,
                        action=action,
                        compress_images=bool(display_compressed_images),
                    )

                # 执行动作
                robot.send_action(action)

                # 显示信息
                if step % 10 == 0:
                    elapsed = time.time() - episode_start_time
                    print(f"Step {step}/{max_steps_per_episode} | "
                          f"Time: {elapsed:.1f}s | "
                          f"Queue size: {len(policy._action_queue)}")

                # 控制频率
                step_time = time.time() - step_start_time
                if step_time < dt:
                    time.sleep(dt - step_time)

                step += 1

            episode_time = time.time() - episode_start_time
            print(f"\n✅ Episode {episode_idx + 1} 完成!")
            print(f"   总步数: {step}")
            print(f"   总时间: {episode_time:.1f}s")
            print(f"   平均频率: {step / episode_time:.1f} Hz")

    except KeyboardInterrupt:
        print("\n\n⚠️  用户中断")

    except Exception as e:
        print(f"\n\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()

    finally:
        print("\n🔌 断开机器人连接...")
        robot.disconnect()

        # 关闭OpenCV窗口
        if display_cameras_flag:
            cv2.destroyAllWindows()

        print("✅ 部署结束")


def main():
    parser = argparse.ArgumentParser(description="Deploy Being-H policy to real robot")

    # 机器人配置
    parser.add_argument(
        "--left-arm-port",
        type=str,
        required=True,
        help="Left arm serial port (e.g., /dev/ttyACM0)",
    )
    parser.add_argument(
        "--right-arm-port",
        type=str,
        required=True,
        help="Right arm serial port (e.g., /dev/ttyACM1)",
    )
    parser.add_argument(
        "--robot-id",
        type=str,
        default="bi_so_follower",
        help="Robot ID (default: bi_so_follower)",
    )
    parser.add_argument(
        "--task-instruction",
        type=str,
        default="Open the electrical panel door and press the red button below",
        help="Task instruction for the robot (default: 'Complete the task')",
    )

    # 相机配置
    parser.add_argument(
        "--camera-left-handeye",
        type=int,
        default=6,
        help="Left handeye camera index (default: 0)",
    )
    parser.add_argument(
        "--camera-left-front",
        type=int,
        default=0,
        help="Left front camera index (default: 1)",
    )
    parser.add_argument(
        "--camera-right-handeye",
        type=int,
        default=4,
        help="Right handeye camera index (default: 2)",
    )
    parser.add_argument(
        "--camera-right-global",
        type=int,
        default=2,
        help="Right global camera index (default: 3)",
    )

    # Being-H服务器配置
    parser.add_argument(
        "--beingh-host",
        type=str,
        default="localhost",
        help="Being-H server host (default: localhost)",
    )
    parser.add_argument(
        "--beingh-port",
        type=int,
        default=5555,
        help="Being-H server port (default: 5555)",
    )
    parser.add_argument(
        "--action-chunk-size",
        type=int,
        default=50,
        help="Action chunk size (should match training config, default: 16)",
    )

    # 控制参数
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Control frequency in Hz (default: 30, same as lerobot_record)",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=10,
        help="Number of episodes to run (default: 10)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=10000,
        help="Maximum steps per episode (default: 10000)",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=10,
        help="Number of warmup steps (default: 10)",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable camera display",
    )

    # Rerun visualization options
    parser.add_argument(
        "--display-data",
        type=int,
        default=1,
        help="Display data with rerun (0 for no display, 1 for display).",
    )
    parser.add_argument(
        "--display-ip",
        type=str,
        default=None,
        help="IP address for rerun server (None for local display).",
    )
    parser.add_argument(
        "--display-port",
        type=int,
        default=None,
        help="Port for rerun server.",
    )
    parser.add_argument(
        "--display-compressed-images",
        type=int,
        default=0,
        help="Compress images for rerun display (0 for no compression, 1 for compression).",
    )

    args = parser.parse_args()

    # 构建相机索引字典
    camera_indices = {
        "left_handeye": args.camera_left_handeye,
        "left_front": args.camera_left_front,
        "right_handeye": args.camera_right_handeye,
        "right_global": args.camera_right_global,
    }

    deploy_beingh(
        left_arm_port=args.left_arm_port,
        right_arm_port=args.right_arm_port,
        robot_id=args.robot_id,
        task_instruction=args.task_instruction,
        beingh_host=args.beingh_host,
        beingh_port=args.beingh_port,
        action_chunk_size=args.action_chunk_size,
        fps=args.fps,
        num_episodes=args.num_episodes,
        max_steps_per_episode=args.max_steps,
        warmup_steps=args.warmup_steps,
        display_cameras_flag=not args.no_display,
        camera_indices=camera_indices,
        display_data=args.display_data,
        display_ip=args.display_ip,
        display_port=args.display_port,
        display_compressed_images=args.display_compressed_images,
    )


if __name__ == "__main__":
    main()
