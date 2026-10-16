# XFeat extraction attribution and changes

Guilherme Potje, Felipe Cadar, Andre Araujo, Renato Martins and Erickson R. Nascimento,
XFeat: Accelerated Features for Lightweight Image Matching, CVPR2024.
Official repository: https://github.com/verlab/accelerated_features
Pinned commit: e92685f57f8318b18725c5c8c0bd28c7fe188d9a
Apache License2.0 is retained in LICENSE.

model.py and interpolator.py are byte-for-byte upstream files. sparse.py includes
only detectAndCompute,preprocess_tensor,get_kpts_heatmap,NMS from modules/xfeat.py;
tabs were expanded to4 spaces. Imports are relative and initialization is replaced
with explicit device selection and a supplied tensor-only state dictionary. Sparse
extraction arithmetic,threshold0.05,NMS5,bicubic descriptors and resizing are unchanged.
No learned matching,semi-dense refinement,training,data downloader or external pose
estimator is included. Existing custom tracking,mapping,recovery and optimization
remain responsible for estimation.

Reviewed inference dependencies: existing NumPy and PyTorch only. Upstream demo/
training requirements poselib,kornia,gdown,opencv-contrib,tqdm are not imported here
or installed. Checkpoint SHA256 is verified by xfeat_features.py before weights_only
loading. No torch.hub or automatic download occurs in application code. The optional
experiment uses the official weights/xfeat.pt from the same commit,retained outside
Git with its exact hash and download source. No fine-tuning is performed. Upstream
training documentation specifies MegaDepth and COCO20k; all training-image overlap
with KITTI has not been independently audited.
