import os
import glob

base_dir = r"D:\CITY\word\archive (6)\Paired MRI (T1, T2) and CT Scans Dataset"

ct_dir = os.path.join(base_dir, "CT")
mri_dir = os.path.join(base_dir, "T1-MRI")

exts = ('*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tif', '*.tiff')

ct_paths = []
mri_paths = []

for ext in exts:
    ct_paths.extend(glob.glob(os.path.join(ct_dir, '**', ext), recursive=True))

for ext in exts:
    mri_paths.extend(glob.glob(os.path.join(mri_dir, '**', ext), recursive=True))

ct_paths = sorted(ct_paths)
mri_paths = sorted(mri_paths)

print("=" * 80)
print(f"CT数量: {len(ct_paths)}")
print(f"T1数量: {len(mri_paths)}")
print("=" * 80)

check_num = min(30, len(ct_paths), len(mri_paths))

for i in range(check_num):
    print(f"[{i}]")
    print("CT : ", os.path.basename(ct_paths[i]))
    print("MRI: ", os.path.basename(mri_paths[i]))
    print("-" * 80)