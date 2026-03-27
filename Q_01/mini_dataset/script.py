import os
import shutil

source= "../archive"
target= "../mini_dataset"

os.makedirs(target, exist_ok=True)
for cls in os.listdir(source):
    cls_path= os.path.join(source, cls)
    
    #skipping the folders that start with _
    if not os.path.isdir(cls_path) or cls.startswith("_"):
        continue
    
    target_cls= os.path.join(target, cls)
    os.makedirs(target_cls, exist_ok=True)
    #lets copy 10 files from each class
    files=[f for f in os.listdir(cls_path) if f.endswith(".wav")][:10]
    for f in files:
        shutil.copy(os.path.join(cls_path,f), os.path.join(target_cls,f))

print("Succesfully created a Mini Dataset from Google Speech Commands Dataset")