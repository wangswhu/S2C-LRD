import numpy as np
import torch.utils.data as data
import scipy.io as sio
import torch
import os
import random
from skimage.transform import resize
import utils
import warnings

# warnings.filterwarnings("ignore", category=UserWarning, message=
# "Anti-aliasing standard deviation greater than zero but not down-sampling along all axes")


def is_mat_file(filename):
    # 检查文件名是否以.mat扩展名结尾
    return any(filename.endswith(extension) for extension in [".mat"])


class HSArbitraryDataVis(data.Dataset):
    # 类的初始化方法，接收多个参数用于配置数据集
    def __init__(self, image_dir, augment=None, use_3D=False, lr_size=(64, 64),
                 scale_range=(1.0, 4.0)):
        self.image_files = [
            os.path.join(image_dir, f)
            for f in os.listdir(image_dir)
            if is_mat_file(f)
        ]
        self.augment = augment
        self.use_3Dconv = use_3D
        self.lr_size = lr_size  # LR的裁剪尺寸
        self.scale_range = scale_range

        # 用于存储当前批次的缩放因子
        self.current_scale_factor = None


    def get_filename(self, file_path):
        """
        从文件路径中提取文件名
        """
        return os.path.basename(file_path)

    def __len__(self):
        return len(self.image_files) * (8 if self.augment else 1)

    def spectral_aware_degrade(self, hr_img, scale_factor):
        # 输入为 H W C 格式
        # 直接使用 resize 方法生成低分辨率图像
        lr_shape = (
            max(1, int(hr_img.shape[0] / scale_factor)),
            max(1, int(hr_img.shape[1] / scale_factor)),
            hr_img.shape[2]
        )

        lr_img = resize(hr_img, lr_shape[:2], order=3,  # 双三次插值
                        anti_aliasing=True, preserve_range=True).astype(np.float32)

        return lr_img

    def __getitem__(self, index):
        # 如果当前缩放因子未设置，则生成一个新的缩放因子
        if self.current_scale_factor is None:
            # 直接生成一位小数的字符串，再转换为浮点数
            scale_str = f"{random.uniform(*self.scale_range):.1f}"
            self.current_scale_factor = float(scale_str)

        file_index = index % len(self.image_files)
        load_dir = self.image_files[file_index]
        file_name = self.get_filename(load_dir)  # 提取文件名
        data = sio.loadmat(load_dir)
        hr = np.array(data['gt'], dtype=np.float32)  # [H,W,C]

        # 获取当前缩放因子
        scale_factor = self.current_scale_factor

        # 计算HR的裁剪尺寸（使用四舍五入确保尺寸为整数）
        hr_height = int(round(self.lr_size[0] * scale_factor))
        hr_width = int(round(self.lr_size[1] * scale_factor))

        # 确保HR图像足够大以进行裁剪
        if hr.shape[0] < hr_height or hr.shape[1] < hr_width:
            raise ValueError(f"HR图像尺寸({hr.shape[0]}, {hr.shape[1]})小于所需裁剪尺寸({hr_height}, {hr_width})")

        # 将裁剪起点定位为左上角
        h_start = 0
        w_start = 0

        hr_patch = hr[h_start:h_start + hr_height, w_start:w_start + hr_width, :]

        # 生成LR图像
        lr_patch = self.spectral_aware_degrade(hr_patch, scale_factor)

        # 确保LR的尺寸与指定的lr_size一致（处理因四舍五入导致的微小差异）
        if lr_patch.shape[0] != self.lr_size[0] or lr_patch.shape[1] != self.lr_size[1]:
            lr_patch = resize(lr_patch, self.lr_size, order=3, anti_aliasing=True, preserve_range=True)

        # 数据增强
        if self.augment:
            aug_num = random.randint(0, 7)
            hr_patch = utils.data_augmentation(hr_patch, mode=aug_num)
            lr_patch = utils.data_augmentation(lr_patch, mode=aug_num)

        # 转换为张量
        hr_tensor = torch.from_numpy(hr_patch.copy())
        lr_tensor = torch.from_numpy(lr_patch.copy())

        # 处理维度顺序
        if self.use_3Dconv:
            hr_tensor = hr_tensor.permute(2, 0, 1).unsqueeze(0)
            lr_tensor = lr_tensor.permute(2, 0, 1).unsqueeze(0)
        else:
            hr_tensor = hr_tensor.permute(2, 0, 1)
            lr_tensor = lr_tensor.permute(2, 0, 1)

        return {
            'lr': lr_tensor,
            'hr': hr_tensor,
            'scale': scale_factor,  # 返回float类型的scale
            'file_name': file_name  # 返回文件名
        }


# 相同batchsize拥有相同的缩放因子
def custom_collate(batch, dataset):
    lr_batch = [item['lr'] for item in batch]
    hr_batch = [item['hr'] for item in batch]
    scale_batch = [item['scale'] for item in batch]  # 直接获取float类型的scale
    file_name_batch = [item['file_name'] for item in batch]  # 获取文件名列表
    dataset.current_scale_factor = None

    # 将lr和hr列表转换为torch.Tensor对象
    lr_tensor = torch.stack(lr_batch)
    hr_tensor = torch.stack(hr_batch)

    return {
        'lr': lr_tensor,
        'hr': hr_tensor,
        'scale': scale_batch,  # 返回float类型的scale列表
        'file_name': file_name_batch  # 返回文件名列表
    }


if __name__ == "__main__":
    dataset = HSArbitraryDataVis(
        image_dir=r"/home/wangshuo/hsiHR/datasets/chikusei_x4_256/vis_512",
        augment=True,
        use_3D=False,
        lr_size=(32, 32),  # LR的裁剪尺寸
        scale_range=(3.1, 3.3)  # 缩放因子范围
    )

    # 创建DataLoader
    dataloader = data.DataLoader(
        dataset,
        batch_size=1,  # 每个批次加载4个样本
        shuffle=True,  # 打乱数据顺序
        num_workers=2,  # 使用2个线程进行数据加载
        collate_fn=lambda batch: custom_collate(batch, dataset)  # 使用自定义的collate_fn
    )

    # 遍历数据加载器
    for i, batch in enumerate(dataloader):
        lr_batch = batch['lr']
        hr_batch = batch['hr']
        scale_batch = batch['scale']
        file_name_batch = batch['file_name'][0]

        print(f"Batch {i}:")
        print(f"LR batch shape: {[tensor.shape for tensor in lr_batch]}")
        print(f"HR batch shape: {[tensor.shape for tensor in hr_batch]}")
        print(f"Scale batch values: {scale_batch}")
        print(f"File name batch values: {file_name_batch}")

        if i == 2:  # 仅打印第一个批次
            break