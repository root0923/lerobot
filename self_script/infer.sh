  #rsync -avzP jz-5:/storage/robotics/code/lerobot/outputs /home/ysy/data/weights
export HF_ENDPOINT=https://hf-mirror.com
rm -rf /home/ysy/.cache/huggingface/lerobot/Jezetek/eval_Huaneng5_v4
# conda activate lerobot_4.0
lerobot-record \
--robot.type=bi_so_follower \
--robot.id=bi_so_follower \
--robot.left_arm_config.port=/dev/ttyACM3 \
--robot.left_arm_config.cameras='{"left_handeye": {"type": "opencv", "index_or_path": 4, "width": 640, "height": 480, "fps": 30}}' \
--robot.right_arm_config.port=/dev/ttyACM1 \
--robot.right_arm_config.cameras='{"right_handeye": {"type": "opencv", "index_or_path": 2, "width": 640, "height": 480, "fps": 30}, "global": {"type": "opencv", "index_or_path": 0, "width": 640, "height": 480, "fps": 30}}' \
--policy.type=pi05 \
--policy.pretrained_path=/home/ysy/data/weights/pi05_electricalbox-3_full/checkpoints/030000/pretrained_model/ \
--dataset.repo_id=Jezetek/eval_Huaneng5_v4 \
--dataset.single_task="Open the electrical panel door and press the red button below" \
--dataset.push_to_hub=false \
--dataset.episode_time_s=100 \
--dataset.num_episodes=20 \
--display_data=true

# export HF_ENDPOINT=https://hf-mirror.com
# rm -rf /home/ysy/.cache/huggingface/lerobot/Jezetek/eval_Huaneng5_v4
# lerobot-record \
# --robot.type=bi_so_follower \
# --robot.id=bi_so_follower \
# --robot.left_arm_config.port=/dev/ttyACM3 \
# --robot.left_arm_config.cameras='{"left_handeye": {"type": "opencv", "index_or_path": 4, "width": 640, "height": 480, "fps": 30}}' \
# --robot.right_arm_config.port=/dev/ttyACM1 \
# --robot.right_arm_config.cameras='{"right_handeye": {"type": "opencv", "index_or_path": 2, "width": 640, "height": 480, "fps": 30}, "global": {"type": "opencv", "index_or_path": 0, "width": 640, "height": 480, "fps": 30}}' \
# --policy.type=pi05 \
# --policy.pretrained_path=/home/ysy/yzc/robots/lerobot/outputs/pi05_electricalbox-1_full/checkpoints/040000/pretrained_model/ \
# --dataset.repo_id=Jezetek/eval_Huaneng5_v4 \
# --dataset.single_task="Open the electrical panel door and press the red button below" \
# --dataset.push_to_hub=false \
# --dataset.episode_time_s=60 \
# --dataset.num_episodes=20 \
# --display_data=true

export HF_ENDPOINT=https://hf-mirror.com
rm -rf /home/ysy/.cache/huggingface/lerobot/Jezetek/eval_Huaneng5_v4
# conda activate lerobot_4.0
lerobot-record \
--robot.type=bi_so_follower \
--robot.id=bi_so_follower \
--robot.left_arm_config.port=/dev/ttyACM3 \
--robot.left_arm_config.cameras='{"handeye": {"type": "opencv", "index_or_path": 4, "width": 640, "height": 480, "fps": 30}}' \
--robot.right_arm_config.port=/dev/ttyACM1 \
--robot.right_arm_config.cameras='{"handeye": {"type": "opencv", "index_or_path": 2, "width": 640, "height": 480, "fps": 30}, "global": {"type": "opencv", "index_or_path": 0, "width": 640, "height": 480, "fps": 30}}' \
--policy.type=pi05 \
--policy.pretrained_path=/home/ysy/data/weights/pi05_milk/checkpoints/020000/pretrained_model/ \
--dataset.repo_id=Jezetek/eval_Huaneng5_v4 \
--dataset.single_task="Pick up the milk carton and place it inside the shipping box" \
--dataset.push_to_hub=false \
--dataset.episode_time_s=1200 \
--dataset.num_episodes=20 \
--display_data=true