  export HF_ENDPOINT=https://hf-mirror.com
  lerobot-train \
  --policy.type=pi05 \
  --policy.pretrained_path=lerobot/pi05_base \
  --policy.push_to_hub=false \
  --peft.method_type=lora \
  --dataset.repo_id=Jezetek/Huaneng5 \
  --dataset.root=/root/.cache/huggingface/lerobot/Jezetek/ElectricalBox \
  --dataset.revision=main \
  --batch_size 8 \
  --steps=80000 \
  --save_freq=20000 \
  --log_freq=200 \
  --output_dir=outputs/pi05_fast_150 \
  --num_workers 8 \
  --peft.method_type lora \
  --peft.r 16 \
  --wandb.enable false