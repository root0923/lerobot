# path1=1
# path2=2
# mkdir -p 2
# rsync -avzP jz-5:/storage/robotics/code/lerobot/outputs/pi05_electricalbox-3_full/checkpoints/005000/pretrained_model /home/ysy/data/weights/pi05_electricalbox-3_full/checkpoints/005000

path1="jz-7:/the_shared_storage/mnt/nvme0/yzc/robots/lerobot/outputs/pi05_electricalbox-2_full/checkpoints/020000/pretrained_model"
path3="jz-5:/storage/robotics/code/Being-H/outputs/post-so101_dataset_Being-H05-2B_freeze_mllm-False_chunk-50_mpg-True_lambda-0.1_proj-32_refine-1_rtc-False_d-0_20260130_120107"
path2="/home/ysy/data/weights"
mkdir -p "$(dirname "$path2")"
rsync -avzP "$path3" "$path2"