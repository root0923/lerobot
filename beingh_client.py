# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# Copyright (c) 2026 BeingBeyond Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

"""
Being-H客户端 - 轻量级版本，用于lerobot环境

只包含客户端代码，不依赖Being-H的其他模块
"""

from dataclasses import dataclass
from io import BytesIO
from typing import Any, Dict

import torch
import zmq


class TorchSerializer:
    """序列化工具"""
    @staticmethod
    def to_bytes(data: dict) -> bytes:
        buffer = BytesIO()
        torch.save(data, buffer)
        return buffer.getvalue()

    @staticmethod
    def from_bytes(data: bytes) -> dict:
        buffer = BytesIO(data)
        obj = torch.load(buffer, weights_only=False)
        return obj


class BeingHInferenceClient:
    """
    Being-H推理客户端

    用于连接远程Being-H服务器并获取动作预测
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 5555,
        timeout_ms: int = 15000,
        api_token: str = None,
    ):
        """
        初始化客户端

        Args:
            host: 服务器地址
            port: 服务器端口
            timeout_ms: 超时时间（毫秒）
            api_token: API token（可选）
        """
        self.context = zmq.Context()
        self.host = host
        self.port = port
        self.timeout_ms = timeout_ms
        self.api_token = api_token
        self._init_socket()

        print(f"🔗 Being-H客户端已连接: tcp://{host}:{port}")

    def _init_socket(self):
        """初始化socket连接"""
        self.socket = self.context.socket(zmq.REQ)
        self.socket.connect(f"tcp://{self.host}:{self.port}")
        self.socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        self.socket.setsockopt(zmq.SNDTIMEO, self.timeout_ms)

    def ping(self) -> bool:
        """测试服务器连接"""
        try:
            self.call_endpoint("ping", requires_input=False)
            return True
        except zmq.error.ZMQError:
            self._init_socket()
            return False

    def get_action(self, observations: Dict[str, Any]) -> Dict[str, Any]:
        """
        获取动作预测

        Args:
            observations: 观测字典，包含:
                - 'observation.state': numpy array (12,)
                - 'observation.images.xxx': PIL Image 或 numpy array

        Returns:
            action_dict: 包含 'action' key，shape (chunk_size, 12)
        """
        return self.call_endpoint("get_action", observations)

    def get_modality_config(self) -> Dict[str, Any]:
        """获取模型的modality配置"""
        return self.call_endpoint("get_modality_config", requires_input=False)

    def call_endpoint(
        self,
        endpoint: str,
        data: dict = None,
        requires_input: bool = True
    ) -> dict:
        """
        调用服务器端点

        Args:
            endpoint: 端点名称
            data: 输入数据
            requires_input: 是否需要输入数据

        Returns:
            响应字典
        """
        request = {"endpoint": endpoint}
        if requires_input:
            request["data"] = data
        if self.api_token:
            request["api_token"] = self.api_token

        try:
            # 发送请求
            self.socket.send(TorchSerializer.to_bytes(request))

            # 接收响应
            message = self.socket.recv()
            response = TorchSerializer.from_bytes(message)

            if "error" in response:
                raise RuntimeError(f"服务器错误: {response['error']}")

            return response

        except zmq.error.Again:
            raise TimeoutError(f"请求超时 ({self.timeout_ms}ms)")
        except Exception as e:
            raise RuntimeError(f"通信错误: {e}")

    def __del__(self):
        """清理资源"""
        if hasattr(self, 'socket'):
            self.socket.close()
        if hasattr(self, 'context'):
            self.context.term()
