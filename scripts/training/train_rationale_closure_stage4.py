"""stage4 兼容入口；阶段的全部参数由 sft.STAGE_CONFIGS 自动加载。"""

from scripts.training import sft


sft.TRAINING_STAGE = 4


if __name__ == "__main__":
    sft.main()
