import numpy as np
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

def make_gradcam(model, architecture, input_tensor, rgb_image, class_index):
    if architecture=="resnet18": layer=[model.layer4[-1]]
    elif architecture=="vgg16": layer=[model.features[-1]]
    elif architecture=="cnn": layer=[model.features[12]]
    else:
        raise ValueError("Grad-CAM demo currently supports cnn, resnet18 and vgg16.")
    with GradCAM(model=model,target_layers=layer) as cam:
        mask=cam(input_tensor=input_tensor,
                 targets=[ClassifierOutputTarget(int(class_index))])[0]
    rgb=np.asarray(rgb_image).astype(np.float32)/255.0
    return show_cam_on_image(rgb,mask,use_rgb=True)
