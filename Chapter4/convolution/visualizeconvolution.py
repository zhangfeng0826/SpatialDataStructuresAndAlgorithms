import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import convolve2d


def visualize_convolution_effects():
    """可视化不同卷积核的效果"""

    # 创建包含噪声的测试图像
    np.random.seed(42)
    clean_image = np.zeros((100, 100))

    # 添加一些几何形状
    clean_image[20:40, 20:40] = 1.0  # 矩形
    clean_image[60:80, 60:80] = 0.7  # 另一个矩形

    # 添加噪声
    noisy_image = clean_image + np.random.normal(0, 0.1, (100, 100))

    # 定义不同的卷积核
    kernels = {
        '均值滤波': np.ones((5, 5)) / 25,
        '高斯模糊': np.array([[1, 4, 6, 4, 1],
                              [4, 16, 24, 16, 4],
                              [6, 24, 36, 24, 6],
                              [4, 16, 24, 16, 4],
                              [1, 4, 6, 4, 1]]) / 256,
        '边缘检测': np.array([[-1, -1, -1],
                              [-1, 8, -1],
                              [-1, -1, -1]]),
        '锐化': np.array([[0, -1, 0],
                          [-1, 5, -1],
                          [0, -1, 0]])
    }

    # 应用卷积并可视化
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    # 展平为 6 个面板：前 2 个放原图与噪声图，其余依次放各卷积结果，
    # 避免用 axes[row, col] 手动定位时列数不够（4 个卷积核会越界）
    panels = axes.ravel()

    # 显示原始图像和噪声图像
    panels[0].imshow(clean_image, cmap='gray')
    panels[0].set_title('原始图像')
    panels[0].axis('off')

    panels[1].imshow(noisy_image, cmap='gray')
    panels[1].set_title('带噪声图像')
    panels[1].axis('off')

    # 应用不同的卷积核并显示结果
    for idx, (name, kernel) in enumerate(kernels.items()):
        ax = panels[2 + idx]
        result = convolve2d(noisy_image, kernel, mode='same', boundary='symm')
        ax.imshow(result, cmap='gray')
        ax.set_title(f'{name}效果')
        ax.axis('off')

    plt.tight_layout()
    plt.show()


# 运行可视化
visualize_convolution_effects()