# path1=1
# path2=2
# mkdir -p 2
# rsync -avzP jz-5:/storage/robotics/code/lerobot/outputs/pi05_electricalbox-3_full/checkpoints/005000/pretrained_model /home/ysy/data/weights/pi05_electricalbox-3_full/checkpoints/005000

# path1="jz-7:/the_shared_storage/mnt/nvme0/yzc/lerobot/outputs/pi05_milk/checkpoints/020000/pretrained_model"
# path2="/home/ysy/data/weights/pi05_milk/checkpoints/020000"
# mkdir -p "$(dirname "$path2")"
# rsync -avzP "$path1" "$path2"

path1="jz-5:/root/.cache/huggingface/lerobot/Jezetek/v20"
path2="/home/ysy/.cache/huggingface/lerobot/Jezetek/ElectricalBox2_2.0_150"
# mkdir -p "$(dirname "$path2")"
rsync -avzP "$path2" "$path1"