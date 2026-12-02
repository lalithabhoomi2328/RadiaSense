from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def image_transforms(train=False):
    ops=[transforms.Resize((224,224))]
    if train: ops += [transforms.RandomHorizontalFlip(), transforms.RandomRotation(8)]
    ops += [transforms.ToTensor(),
            transforms.Normalize([.485,.456,.406],[.229,.224,.225])]
    return transforms.Compose(ops)

def make_mri_loaders(data_dir,batch_size=16,num_workers=2):
    train=datasets.ImageFolder(f"{data_dir}/Training",transform=image_transforms(True))
    test=datasets.ImageFolder(f"{data_dir}/Testing",transform=image_transforms(False))
    return (train,test,
            DataLoader(train,batch_size=batch_size,shuffle=True,num_workers=num_workers),
            DataLoader(test,batch_size=batch_size,shuffle=False,num_workers=num_workers))
