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

        self.current_scale_factor = None

    def __len__(self):
        return len(self.image_files) * (8 if self.augment else 1)

    def spectral_aware_degrade(self, hr_img, scale_factor):
        lr_shape = (
            max(1, int(hr_img.shape[0] / scale_factor)),
            max(1, int(hr_img.shape[1] / scale_factor)),
            hr_img.shape[2]
        )

        lr_img = resize(hr_img, lr_shape[:2], order=3,
                        anti_aliasing=True, preserve_range=True).astype(np.float32)

        return lr_img

    def __getitem__(self, index):
        if self.current_scale_factor is None:
            if self.round_scale:
                min_scale = int(round(self.scale_range[0]))
                max_scale = int(round(self.scale_range[1]))
                scale_candidates = list(range(min_scale, max_scale + 1))
                scale = random.choice(scale_candidates)
            else:
                scale = round(random.uniform(*self.scale_range), 1)
            self.current_scale_factor = scale

        file_index = index % len(self.image_files)
        load_dir = self.image_files[file_index]
        data_mat = sio.loadmat(load_dir)

        hr_patch_origin = np.array(data_mat['gt'], dtype=np.float32)

        if 'seg' in data_mat:
            seg_patch_origin = np.array(data_mat['seg'], dtype=np.int64) - 1
        else:
            warnings.warn(f"Key 'seg' not found in {load_dir}. Using -1 (ignored background).")
            seg_patch_origin = np.full((hr_patch_origin.shape[0], hr_patch_origin.shape[1]), -1, dtype=np.int64)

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

        lr_patch = self.spectral_aware_degrade(hr_patch, scale_factor)

        if lr_patch.shape[0] != self.lr_size[0] or lr_patch.shape[1] != self.lr_size[1]:
            lr_patch = resize(lr_patch, self.lr_size, order=3,
                              anti_aliasing=True, preserve_range=True).astype(np.float32)

        if self.augment:
            aug_num = random.randint(0, 7)
            hr_patch = utils.data_augmentation(hr_patch, mode=aug_num)
            lr_patch = utils.data_augmentation(lr_patch, mode=aug_num)
            seg_patch = utils.data_augmentation(seg_patch, mode=aug_num)

        hr_tensor = torch.from_numpy(hr_patch.copy()).permute(2, 0, 1)
        lr_tensor = torch.from_numpy(lr_patch.copy()).permute(2, 0, 1)

        sem_hr_gt_tensor = torch.from_numpy(seg_patch.copy()).long()

        if self.use_3Dconv:
            hr_tensor = hr_tensor.unsqueeze(0)
            lr_tensor = lr_tensor.unsqueeze(0)

        return {
            'lr': lr_tensor,
            'hr': hr_tensor,
            'scale': scale_factor,
            'label_hr': sem_hr_gt_tensor
        }

if __name__ == "__main__":
    import os
    import random
    import scipy.io as sio
    import numpy as np

    train_dir = "/data/wangshuo/hsiHR/datasets_diffusion/houston_x4_256/train"

    mat_files = [
        os.path.join(train_dir, f)
        for f in os.listdir(train_dir)
        if f.endswith(".mat")
    ]

    if len(mat_files) == 0:
        raise FileNotFoundError(f"该文件夹下没有找到 .mat 文件: {train_dir}")

    random_mat_path = random.choice(mat_files)

    print("=" * 80)
    print(f"随机选中的 mat 文件:")
    print(random_mat_path)
    print("=" * 80)

    data_mat = sio.loadmat(random_mat_path)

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