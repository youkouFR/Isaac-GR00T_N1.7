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

# 验证模型
uv run python gr00t/eval/open_loop_eval.py \
  --dataset-path demo_data/cube_to_bowl_5 \
  --embodiment-tag NEW_EMBODIMENT \
  --model-path /home/yaoyh/workspace/Isaac-GR00T/output/checkpoint-2000 \
  --traj-ids 0 \
  --action-horizon 16 

# 评估结果
ls -la /tmp/open_loop_eval/
