import numpy as np
import torch.utils.data as data
import scipy.io as sio
import torch
import os
import random
from skimage.transform import resize
import utils
import warnings

def is_mat_file(filename):
    """判断文件是否为.mat格式"""
    return any(filename.endswith(extension) for extension in [".mat"])


class HSArbitraryData(data.Dataset):
    def __init__(self, image_dir, augment=None, use_3D=False, lr_size=(64, 64),
                 scale_range=(1.0, 4.0), round_scale=False):
        self.image_files = [
            os.path.join(image_dir, f)
            for f in os.listdir(image_dir)
            if is_mat_file(f)
        ]
        self.augment = augment
        self.use_3Dconv = use_3D
        self.lr_size = lr_size
        self.scale_range = scale_range
        self.round_scale = round_scale

        # 用于存储当前批次的缩放因子
        self.current_scale_factor = None

    def __len__(self):
        """数据集总长度：若开启数据增强，每个文件对应8种增强方式，否则对应1种"""
        return len(self.image_files) * (8 if self.augment else 1)

    def spectral_aware_degrade(self, hr_img, scale_factor):
        """
        HSI 影像下采样：使用双三次插值 (Bicubic, order=3)
        保持光谱连续性
        """
        lr_shape = (
            max(1, int(hr_img.shape[0] / scale_factor)),
            max(1, int(hr_img.shape[1] / scale_factor)),
            hr_img.shape[2]
        )

        lr_img = resize(hr_img, lr_shape[:2], order=3,
                        anti_aliasing=True, preserve_range=True).astype(np.float32)

        return lr_img

    def __getitem__(self, index):
        # 1. 确定缩放因子（若未初始化，随机生成并存储）
        # 训练时 mains_d_xiongan.py 中传入 round_scale=True、scale_range=[2, 4]。
        # 这里改为从整数倍率列表中等概率选择，使 x2/x3/x4 概率完全一致。
        if self.current_scale_factor is None:
            if self.round_scale:
                min_scale = int(round(self.scale_range[0]))
                max_scale = int(round(self.scale_range[1]))
                scale_candidates = list(range(min_scale, max_scale + 1))
                scale = random.choice(scale_candidates)
            else:
                scale = round(random.uniform(*self.scale_range), 1)
            self.current_scale_factor = scale

        # 2. 加载.mat文件数据
        file_index = index % len(self.image_files)
        load_dir = self.image_files[file_index]
        data_mat = sio.loadmat(load_dir)

        # 提取高分辨率高光谱影像（gt：ground truth）
        hr_patch_origin = np.array(data_mat['gt'], dtype=np.float32)

        # 提取高分辨率语义分割标签，并将所有标签 -1
        if 'seg' in data_mat:
            seg_patch_origin = np.array(data_mat['seg'], dtype=np.int64) - 1
        else:
            warnings.warn(f"Key 'seg' not found in {load_dir}. Using -1 (ignored background).")
            # 如果没有标签，全图填充 -1（作为被忽略的背景）
            seg_patch_origin = np.full((hr_patch_origin.shape[0], hr_patch_origin.shape[1]), -1, dtype=np.int64)

        # 3. 随机裁剪（HR Img 和 Seg 同步，保证空间对齐）
        scale_factor = self.current_scale_factor
        hr_crop_height = int(round(self.lr_size[0] * scale_factor))
        hr_crop_width = int(round(self.lr_size[1] * scale_factor))

        if hr_patch_origin.shape[0] < hr_crop_height or hr_patch_origin.shape[1] < hr_crop_width:
            hr_crop_height = hr_patch_origin.shape[0]
            hr_crop_width = hr_patch_origin.shape[1]

        h_start = random.randint(0, hr_patch_origin.shape[0] - hr_crop_height)
        w_start = random.randint(0, hr_patch_origin.shape[1] - hr_crop_width)

        hr_patch = hr_patch_origin[h_start:h_start + hr_crop_height, w_start:w_start + hr_crop_width, :]
        seg_patch = seg_patch_origin[h_start:h_start + hr_crop_height, w_start:w_start + hr_crop_width]

        # 4. 生成低分辨率数据（仅影像降采样，标签不再降采样）
        lr_patch = self.spectral_aware_degrade(hr_patch, scale_factor)

        # 5. 尺寸强行对齐（处理计算误差，确保严格匹配 self.lr_size）
        if lr_patch.shape[0] != self.lr_size[0] or lr_patch.shape[1] != self.lr_size[1]:
            lr_patch = resize(lr_patch, self.lr_size, order=3,
                              anti_aliasing=True, preserve_range=True).astype(np.float32)

        # 6. 数据增强（影像、高分辨率标签同步增强，保证空间对齐）
        if self.augment:
            aug_num = random.randint(0, 7)
            hr_patch = utils.data_augmentation(hr_patch, mode=aug_num)
            lr_patch = utils.data_augmentation(lr_patch, mode=aug_num)
            # 【核心修改】：现在直接对 HR_Label 进行数据增强
            seg_patch = utils.data_augmentation(seg_patch, mode=aug_num)

        # 7. 格式转换：numpy -> PyTorch Tensor
        hr_tensor = torch.from_numpy(hr_patch.copy()).permute(2, 0, 1)
        lr_tensor = torch.from_numpy(lr_patch.copy()).permute(2, 0, 1)

        # 【核心修改】：高分辨率语义标签：[H, W] -> [ H, W]
        sem_hr_gt_tensor = torch.from_numpy(seg_patch.copy()).long()

        # 8. 适配 3D 卷积
        if self.use_3Dconv:
            hr_tensor = hr_tensor.unsqueeze(0)
            lr_tensor = lr_tensor.unsqueeze(0)

        # 9. 极简构造返回字典
        return {
            'lr': lr_tensor,              # 低分辨率高光谱影像 [C, H, W]
            'hr': hr_tensor,              # 高分辨率高光谱影像 [C, sH, sW]
            'scale': scale_factor,        # 缩放因子
            'label_hr': sem_hr_gt_tensor  # 高分辨率语义标签 [sH, sW]
        }

if __name__ == "__main__":
    import os
    import random
    import scipy.io as sio
    import numpy as np

    # 指定 Houston x4 训练集路径
    train_dir = "/data/wangshuo/hsiHR/datasets_diffusion/houston_x4_256/train"

    # 获取所有 .mat 文件
    mat_files = [
        os.path.join(train_dir, f)
        for f in os.listdir(train_dir)
        if f.endswith(".mat")
    ]

    if len(mat_files) == 0:
        raise FileNotFoundError(f"该文件夹下没有找到 .mat 文件: {train_dir}")

    # 随机选择一个 .mat 文件
    random_mat_path = random.choice(mat_files)

    print("=" * 80)
    print(f"随机选中的 mat 文件:")
    print(random_mat_path)
    print("=" * 80)

    # 读取 .mat 文件
    data_mat = sio.loadmat(random_mat_path)

    # 检查 key 是否存在
    required_keys = ["gt", "ms", "ms_bicubic"]

    print("该 mat 文件中包含的 key:")
    print(data_mat.keys())
    print("-" * 80)

    for key in required_keys:
        if key not in data_mat:
            print(f"[缺失] {key} 不存在")
        else:
            arr = np.array(data_mat[key])
            print(f"{key:12s} shape: {arr.shape}, dtype: {arr.dtype}")

    print("=" * 80)