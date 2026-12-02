import os, streamlit as st, torch
from PIL import Image
from torchvision import transforms
from src.models import build_model
from src.gradcam import make_gradcam

st.set_page_config(page_title="RadiaSense",page_icon="🩻")
st.title("🩻 RadiaSense")
st.subheader("Explainable Diagnostic Imaging Assistant for X-Ray & MRI")
st.warning("Educational prototype only. Not for medical diagnosis or treatment.")
arch=st.selectbox("MRI architecture",["cnn","resnet18","vgg16","vit_b_16"])
upload=st.file_uploader("Upload brain MRI image",type=["png","jpg","jpeg"])
path=f"models/mri_{arch}.pth"
if upload:
    image=Image.open(upload).convert("RGB")
    st.image(image,caption="Uploaded MRI image",use_container_width=True)
    if not os.path.exists(path):
        st.info(f"Train the {arch} model first. Expected file: {path}")
    else:
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt=torch.load(path,map_location=device)
        classes=ckpt["classes"]; model=build_model(arch,len(classes),pretrained=False).to(device)
        model.load_state_dict(ckpt["state_dict"]); model.eval()
        tf=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),
             transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
        x=tf(image).unsqueeze(0).to(device)
        with torch.no_grad(): probs=torch.softmax(model(x),dim=1)[0]
        idx=int(probs.argmax())
        st.metric("Model prediction",classes[idx],f"{probs[idx].item()*100:.1f}% model score")
        st.caption("Model score is not a clinical probability.")
        try:
            heat=make_gradcam(model,arch,x,image.resize((224,224)),idx)
            st.image(heat,caption="Grad-CAM heatmap",use_container_width=True)
        except Exception as e: st.info(f"Grad-CAM unavailable for this architecture: {e}")
