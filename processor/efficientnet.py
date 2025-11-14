import logging
import numpy as np
from processor.processor import Processor
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image

logger = logging.getLogger(__name__)


class EfficientNetProcessor(Processor):
    def __init__(self):
        super().__init__("EfficientNet")
        # 加载预训练模型
        logger.info("加载预训练 EfficientNet 模型...")
        model = models.efficientnet_b0(pretrained=True)

        # 移除最后的分类层 (classifier)
        # 我们保留到全局平均池化层为止
        self.extractor = torch.nn.Sequential(*list(model.children())[:-1])
        # 设置为评估模式
        self.extractor.eval()
        logger.info("EfficientNet 模型已加载并设置为评估模式。")
        if torch.cuda.is_available():
            logger.info("CUDA 可用，使用 GPU 进行计算。")
            self.device = torch.device("cuda")
        else:
            logger.info("CUDA 不可用，使用 CPU 进行计算。")
            self.device = torch.device("cpu")
        self.extractor.to(self.device)
        logger.info("EfficientNet 模型已移动到设备: %s", self.device)

        # 定义预处理变换
        self.preprocess = transforms.Compose(
            [
                transforms.Resize(256),  # 先放大到256x256
                transforms.CenterCrop(224),  # 中心裁剪到224x224
                transforms.ToTensor(),  # 转换为 Tensor
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),  # 标准化
            ]
        )

    def get_name(self) -> str:
        return "EfficientNet"

    def iter(self, vecs: list[np.ndarray]) -> list[np.ndarray]:
        # 在主进程中批量处理，避免多进程导致的日志配置问题
        logger.info("开始处理 %d 张图像...", len(vecs))
        results = []
        for i, vec in enumerate(vecs):
            logger.info("正在处理第 %d/%d 张图像...", i, len(vecs))
            result = self.process(vec)
            results.append(result)
        logger.info("完成所有 %d 张图像的处理。", len(vecs))
        return results

    def process(self, vecs: np.ndarray) -> np.ndarray:
        # 如果是 uint8，转换为 float32 并归一化到 [0, 1]
        logger.debug("处理输入图像，形状: %s，数据类型: %s", vecs.shape, vecs.dtype)
        if vecs.dtype == np.uint8:
            vecs = vecs.astype(np.float32) / 255.0

        # 转换为 PIL Image
        pil_image = (
            Image.fromarray((vecs * 255).astype(np.uint8))
            if vecs.max() <= 1.0
            else Image.fromarray(vecs.astype(np.uint8))
        )

        # 应用预处理
        input_tensor: torch.Tensor = self.preprocess(pil_image)  # type: ignore
        input_batch = input_tensor.unsqueeze(0)  # 添加 batch 维度 -> (1, 3, 224, 224)
        logger.debug("预处理后的输入张量形状: %s", input_batch.shape)

        input_batch = input_batch.to(self.device)
        with torch.no_grad():
            features = self.extractor(input_batch)
            features = torch.flatten(features, 1)

        feature_vector = features.cpu().numpy().flatten()
        logger.debug("特征向量形状: %s", feature_vector.shape)
        return feature_vector
