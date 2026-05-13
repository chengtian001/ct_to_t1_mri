import os
import re
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms

transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

def get_patient_folders(base_dir, subfolder='PNG'):
    """返回患者文件夹的完整路径列表，例如 CT/PNG/Patient_01"""
    png_dir = os.path.join(base_dir, subfolder)
    if not os.path.isdir(png_dir):
        return []
    # 只保留以 Patient_ 开头的文件夹
    folders = [os.path.join(png_dir, d) for d in os.listdir(png_dir)
               if os.path.isdir(os.path.join(png_dir, d)) and d.startswith('Patient_')]
    return sorted(folders)  # 按患者编号排序

def natural_sort_key(filename):
    """用于按数字排序，例如 1,2,3,...,10,11,..."""
    numbers = re.findall(r'\d+', filename)
    return [int(num) for num in numbers] if numbers else [0]

class CTMRIDataset(Dataset):
    def __init__(self, ct_dir, mri_dir, transform=transform, subfolder='PNG'):
        self.transform = transform
        self.files = []

        # 获取患者子文件夹列表
        ct_patients = get_patient_folders(ct_dir, subfolder)
        mri_patients = get_patient_folders(mri_dir, subfolder)

        if not ct_patients or not mri_patients:
            print(f"错误：在 {ct_dir} 或 {mri_dir} 中没有找到患者文件夹 (Patient_*)")
            return

        if len(ct_patients) != len(mri_patients):
            print(f"警告：CT 患者数 ({len(ct_patients)}) 与 MRI 患者数 ({len(mri_patients)}) 不一致，将按最小数量配对")
            min_len = min(len(ct_patients), len(mri_patients))
            ct_patients = ct_patients[:min_len]
            mri_patients = mri_patients[:min_len]

        # 遍历每个患者
        for ct_patient, mri_patient in zip(ct_patients, mri_patients):
            # 获取患者文件夹内的所有 PNG 文件
            ct_img_files = [f for f in os.listdir(ct_patient) if f.lower().endswith('.png')]
            mri_img_files = [f for f in os.listdir(mri_patient) if f.lower().endswith('.png')]

            # 按自然顺序排序（按数字大小）
            ct_img_files.sort(key=natural_sort_key)
            mri_img_files.sort(key=natural_sort_key)

            if len(ct_img_files) != len(mri_img_files):
                print(f"警告：患者 {os.path.basename(ct_patient)} CT 切片数 ({len(ct_img_files)}) 与 MRI 切片数 ({len(mri_img_files)}) 不一致，将按最小数量配对")
                min_slice = min(len(ct_img_files), len(mri_img_files))
                ct_img_files = ct_img_files[:min_slice]
                mri_img_files = mri_img_files[:min_slice]

            # 配对切片
            for ct_f, mri_f in zip(ct_img_files, mri_img_files):
                self.files.append((
                    os.path.join(ct_patient, ct_f),
                    os.path.join(mri_patient, mri_f)
                ))

        print(f"成功加载 {len(self.files)} 对配对的 CT-MRI 图像")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        ct_path, mri_path = self.files[idx]
        ct_img = Image.open(ct_path).convert("L")
        mri_img = Image.open(mri_path).convert("L")
        if self.transform:
            ct_img = self.transform(ct_img)
            mri_img = self.transform(mri_img)
        return ct_img, mri_img