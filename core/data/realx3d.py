import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import math

# Helper functions to parse standard COLMAP text files 
# (You may need to adapt these if RealX3D uses .bin instead of .txt)
def read_colmap_cameras(path):
    cameras = {}
    with open(path, "r") as f:
        for line in f:
            if line.startswith("#"): continue
            data = line.split()
            camera_id = int(data[0])
            model = data[1]
            width = int(data[2])
            height = int(data[3])
            params = np.array([float(x) for x in data[4:]])
            cameras[camera_id] = {"model": model, "width": width, "height": height, "params": params}
    return cameras

def read_colmap_images(path):
    images = {}
    with open(path, "r") as f:
        lines = f.readlines()
        for i in range(0, len(lines), 2):
            line = lines[i]
            if line.startswith("#"): continue
            data = line.split()
            image_id = int(data[0])
            qvec = np.array([float(x) for x in data[1:5]])
            tvec = np.array([float(x) for x in data[5:8]])
            camera_id = int(data[8])
            image_name = data[9]
            images[image_id] = {"qvec": qvec, "tvec": tvec, "camera_id": camera_id, "name": image_name}
    return images

def qvec2rotmat(qvec):
    return np.array([
        [1 - 2 * qvec[2]**2 - 2 * qvec[3]**2,
         2 * qvec[1] * qvec[2] - 2 * qvec[0] * qvec[3],
         2 * qvec[3] * qvec[1] + 2 * qvec[0] * qvec[2]],
        [2 * qvec[1] * qvec[2] + 2 * qvec[0] * qvec[3],
         1 - 2 * qvec[1]**2 - 2 * qvec[3]**2,
         2 * qvec[2] * qvec[3] - 2 * qvec[0] * qvec[1]],
        [2 * qvec[3] * qvec[1] - 2 * qvec[0] * qvec[2],
         2 * qvec[2] * qvec[3] + 2 * qvec[0] * qvec[1],
         1 - 2 * qvec[1]**2 - 2 * qvec[2]**2]
    ])

class RealX3DDataset(Dataset):
    def __init__(self, root_dir, split="train", holdout_rate=5, downsample=1.0):
        """
        root_dir: Path to the scene directory.
        split: 'train' or 'test'
        holdout_rate: Every Nth image is used for testing (5 = 20% test set).
        downsample: Factor to scale down image resolution for faster debugging.
        """
        self.root_dir = root_dir
        self.split = split
        self.downsample = downsample
        
        # Expected folder structure inside the scene directory
        self.colmap_dir = os.path.join(root_dir, "sparse", "0")
        self.degraded_dir = os.path.join(root_dir, "images_1_400") # Low-light inputs
        self.gt_dir = os.path.join(root_dir, "images_1_10")        # Clean references
        
        # Parse COLMAP data
        cam_data = read_colmap_cameras(os.path.join(self.colmap_dir, "cameras.txt"))
        img_data = read_colmap_images(os.path.join(self.colmap_dir, "images.txt"))
        
        # Sort images by name to ensure consistent ordering for train/test splits
        sorted_img_keys = sorted(img_data.keys(), key=lambda k: img_data[k]['name'])
        
        self.frames = []
        for idx, img_id in enumerate(sorted_img_keys):
            # 80/20 Train/Test Split Logic
            is_test_view = (idx % holdout_rate == 0)
            
            if split == "train" and is_test_view:
                continue
            if split == "test" and not is_test_view:
                continue
                
            img_info = img_data[img_id]
            cam_info = cam_data[img_info['camera_id']]
            
            # Construct projection matrices
            R = qvec2rotmat(img_info['qvec'])
            T = img_info['tvec']
            
            # Extract focal lengths (assuming PINHOLE or SIMPLE_PINHOLE model)
            if cam_info["model"] == "SIMPLE_PINHOLE":
                fl_x = fl_y = cam_info["params"][0]
                cx = cam_info["params"][1]
                cy = cam_info["params"][2]
            elif cam_info["model"] == "PINHOLE":
                fl_x = cam_info["params"][0]
                fl_y = cam_info["params"][1]
                cx = cam_info["params"][2]
                cy = cam_info["params"][3]
            else:
                raise ValueError(f"Unsupported COLMAP camera model: {cam_info['model']}")

            self.frames.append({
                "img_name": img_info['name'],
                "degraded_path": os.path.join(self.degraded_dir, img_info['name']),
                "gt_path": os.path.join(self.gt_dir, img_info['name']),
                "R": R,
                "T": T,
                "fl_x": fl_x * downsample,
                "fl_y": fl_y * downsample,
                "cx": cx * downsample,
                "cy": cy * downsample,
                "width": int(cam_info['width'] * downsample),
                "height": int(cam_info['height'] * downsample)
            })
            
        print(f"Loaded {len(self.frames)} frames for {split} split.")

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, idx):
        frame = self.frames[idx]
        
        # Load degraded (1/400) image
        img_degraded = Image.open(frame["degraded_path"]).convert("RGB")
        if self.downsample != 1.0:
            img_degraded = img_degraded.resize((frame["width"], frame["height"]), Image.Resampling.LANCZOS)
        tensor_degraded = torch.from_numpy(np.array(img_degraded)).float() / 255.0
        
        # Load Ground Truth (1/10) image
        img_gt = Image.open(frame["gt_path"]).convert("RGB")
        if self.downsample != 1.0:
            img_gt = img_gt.resize((frame["width"], frame["height"]), Image.Resampling.LANCZOS)
        tensor_gt = torch.from_numpy(np.array(img_gt)).float() / 255.0

        return {
            "name": frame["img_name"],
            "degraded": tensor_degraded.permute(2, 0, 1), # [C, H, W]
            "gt": tensor_gt.permute(2, 0, 1),             # [C, H, W]
            "R": torch.tensor(frame["R"], dtype=torch.float32),
            "T": torch.tensor(frame["T"], dtype=torch.float32),
            "fl_x": frame["fl_x"],
            "fl_y": frame["fl_y"],
            "cx": frame["cx"],
            "cy": frame["cy"]
        }

# ==========================================
# Local Testing Block for your MacBook
# ==========================================
if __name__ == "__main__":
    # 1. Create a dummy structure to test your dataloader logic locally
    dummy_dir = "./dummy_realx3d"
    os.makedirs(os.path.join(dummy_dir, "sparse/0"), exist_ok=True)
    os.makedirs(os.path.join(dummy_dir, "images_1_400"), exist_ok=True)
    os.makedirs(os.path.join(dummy_dir, "images_1_10"), exist_ok=True)
    
    # 2. Write dummy COLMAP text files
    with open(os.path.join(dummy_dir, "sparse/0/cameras.txt"), "w") as f:
        f.write("# Camera list with one line of data per camera:\n")
        f.write("1 PINHOLE 1920 1080 1000.0 1000.0 960.0 540.0\n")
        
    with open(os.path.join(dummy_dir, "sparse/0/images.txt"), "w") as f:
        f.write("# Image list with two lines of data per image:\n")
        for i in range(10): # 10 dummy images
            # image_id, qw, qx, qy, qz, tx, ty, tz, camera_id, name
            f.write(f"{i+1} 1.0 0.0 0.0 0.0 0.0 0.0 {float(i)} 1 img_{i:03d}.png\n")
            f.write("100 101\n") # dummy points2D line
            
            # Create dummy black images to test PIL loading
            Image.new('RGB', (1920, 1080), color='black').save(os.path.join(dummy_dir, f"images_1_400/img_{i:03d}.png"))
            Image.new('RGB', (1920, 1080), color='white').save(os.path.join(dummy_dir, f"images_1_10/img_{i:03d}.png"))
            
    # 3. Test the Dataset
    print("Testing Train Split (80%)...")
    train_dataset = RealX3DDataset(root_dir=dummy_dir, split="train", holdout_rate=5)
    print("Testing Test Split (20%)...")
    test_dataset = RealX3DDataset(root_dir=dummy_dir, split="test", holdout_rate=5)
    
    # Fetch an item to ensure tensors are built correctly
    sample = train_dataset[0]
    print(f"\nSample Keys: {list(sample.keys())}")
    print(f"Degraded Image Tensor Shape: {sample['degraded'].shape}")
    print(f"Rotation Matrix Shape: {sample['R'].shape}")
    
    print("\nLocal test passed! Ready to adapt to real dataset.")