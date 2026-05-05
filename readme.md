# 安装 uv 包管理器（如果尚未安装）
curl -LsSf https://astral.sh/uv/install.sh | sh

# 安装项目依赖
uv sync --all-extras
x
验证安装 ：
uv run python -c "import gr00t; print('GR00T installed successfully')"

source .venv/bin/activate

uv run huggingface-cli login
# 单 GPU 训练
CUDA_VISIBLE_DEVICES=0 uv run bash examples/finetune.sh \
  --base-model-path nvidia/GR00T-N1.7-3B \
  --dataset-path demo_data/cube_to_bowl_5 \
  --embodiment-tag NEW_EMBODIMENT \
  --modality-config-path examples/SO100/so100_config.py \
  --output-dir /tmp/test_finetune \
  --max-steps 2000 \
  --global-batch-size 32


bash ./examples/finetune.sh --base-model-path nvidia/GR00T-N1.7-3B --dataset-path demo_data/cube_to_bowl_5 --embodiment-tag NEW_EMBODIMENT --modality-config-path examples/SO100/so100_config.py --output-dir /home/yaoyh/workspace/Isaac-GR00T/output -- --max_steps 2000 --global_batch_size 32

# 转换V30 数据到V20   
uv run python tools/convert_v3_to_v2.py \
    --src-dir demo_data/G1_Dex3_CameraPackaging_V30 \
    --dst-dir demo_data/G1_Dex3_CameraPackaging_V20


# 训练 V20 版数据 2 GPU
NUM_GPUS=2 bash ./examples/finetune.sh \
    --base-model-path nvidia/GR00T-N1.7-3B \
    --dataset-path demo_data/G1_Dex3_CameraPackaging_V20 \
    --embodiment-tag NEW_EMBODIMENT \
    --modality-config-path examples/G1_dex3/g1_dex3_config.py \
    --output-dir G1_dex3_output \
    -- \
    --max_steps 50000 \
    --global_batch_size 64 \
    --learning_rate 1e-4 \
    --dataloader_num_workers 4


# 验证模型
uv run python gr00t/eval/open_loop_eval.py \
  --dataset-path demo_data/cube_to_bowl_5 \
  --embodiment-tag NEW_EMBODIMENT \
  --model-path /home/yaoyh/workspace/Isaac-GR00T/output/checkpoint-2000 \
  --traj-ids 0 \
  --action-horizon 16 

# 评估结果
ls -la /tmp/open_loop_eval/
