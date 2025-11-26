import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image, ImageOps
import numpy as np

# ==========================================
# 1. CẤU HÌNH & ĐỊNH NGHĨA CLASS MODEL
# ==========================================
st.set_page_config(page_title="Nhận diện Ký tự & Hình học", page_icon="🤖", layout="centered")

LABELS = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'Circle', 'Square', 'Triangle']

# ⚠️ QUAN TRỌNG: Class này phải khớp 100% với model lúc train (in_channels=1)
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=13):
        super().__init__()
        # Input 1 kênh (Grayscale)
        self.conv1 = self.make_block(in_channels=1, out_channels=4)
        self.conv2 = self.make_block(in_channels=4, out_channels=8)
        self.conv3 = self.make_block(in_channels=8, out_channels=16)
        self.conv4 = self.make_block(in_channels=16, out_channels=32)
        self.conv5 = self.make_block(in_channels=32, out_channels=64)

        self.fc1 = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(in_features=3136, out_features=256),
            nn.LeakyReLU()
        )
        self.fc2 = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(in_features=256, out_features=512),
            nn.LeakyReLU()
        )
        self.fc3 = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(in_features=512, out_features=num_classes),
            nn.LeakyReLU()
        )

    def make_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding="same"),
            nn.BatchNorm2d(num_features=out_channels),
            nn.LeakyReLU(),
            nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=3, stride=1, padding="same"),
            nn.BatchNorm2d(num_features=out_channels),
            nn.LeakyReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        x = x.view(x.shape[0], -1)
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.fc3(x)
        return x

# ==========================================
# 2. HÀM XỬ LÝ (LOAD MODEL & PRE-PROCESS)
# ==========================================

@st.cache_resource
def load_model(model_path):
    try:
        model = SimpleCNN(num_classes=13)
        # Load file .pt (map_location='cpu' để chạy mọi máy)
        checkpoint = torch.load(model_path, map_location=torch.device('cpu'))
        
        # Xử lý trường hợp save cả dict hoặc chỉ state_dict
        if isinstance(checkpoint, dict) and 'model' in checkpoint:
            state_dict = checkpoint['model']
        else:
            state_dict = checkpoint
            
        model.load_state_dict(state_dict)
        model.eval()
        return model, None
    except Exception as e:
        return None, str(e)

def process_image(image_pil):
    """
    Xử lý ảnh đầu vào giống hệt quy trình Training:
    1. RGB -> Grayscale
    2. Auto-Invert (đảm bảo nền đen, vật trắng)
    3. Resize 224x224
    4. Normalize
    """
    # 1. Convert to grayscale
    image = image_pil.convert('L')
    
    # 2. Auto-Invert Logic
    bg_pixel = image.getpixel((0, 0))
    inverted = False
    if bg_pixel > 127: # Nếu nền sáng
        image = ImageOps.invert(image)
        inverted = True
        
    # 3. Transform
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]) # Khớp với file train.py
    ])

    image_tensor = transform(image).unsqueeze(0) # Thêm batch dim: [1, 1, 224, 224]
    
    return image_tensor, image, inverted

# ==========================================
# 3. GIAO DIỆN NGƯỜI DÙNG
# ==========================================

st.title("🤖 AI Phân loại Chữ số & Hình học")
st.markdown("---")

# Sidebar cấu hình
with st.sidebar:
    st.header("Cấu hình Model")
    # Cho phép người dùng nhập đường dẫn hoặc dùng mặc định
    default_path = 'C:/Users/OS/Downloads/MNIST-xl -final/MNIST-xl -fi/MNIST-xl/MNIST/Data/trained_models/best_cnn.pt'
    model_path = st.text_input("Đường dẫn file .pt:", value=default_path)
    
    if st.button("Load lại Model"):
        st.cache_resource.clear()

# Load Model
model, error = load_model(model_path)

if error:
    st.error(f"⚠️ Lỗi Load Model: {error}")
    st.warning("Hãy kiểm tra lại đường dẫn file `.pt` hoặc kiến trúc Model.")
else:
    st.success("✅ Model đã sẵn sàng!")

    # Upload ảnh
    uploaded_file = st.file_uploader("Tải ảnh (JPG, PNG, JPEG)", type=["jpg", "png", "jpeg"])

    if uploaded_file is not None:
        # Layout 2 cột
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("🖼️ Ảnh gốc")
            original_image = Image.open(uploaded_file)
            st.image(original_image, use_column_width=True)

        # Xử lý và Dự đoán
        if st.button('🔍 Phân tích ngay', type="primary"):
            with st.spinner('Đang xử lý...'):
                # Pre-process
                img_tensor, processed_img_pil, isInverted = process_image(original_image)
                
                # Hiển thị ảnh mà AI "nhìn thấy" (Rất quan trọng để debug)
                with col1:
                    with st.expander("👁️ Xem ảnh AI nhìn thấy (Đã xử lý)"):
                        st.image(processed_img_pil, caption=f"Grayscale (Đảo màu: {isInverted})", use_column_width=True)

                # Dự đoán
                with torch.no_grad():
                    outputs = model(img_tensor)
                    probabilities = torch.nn.functional.softmax(outputs, dim=1)
                    confidence, predicted = torch.max(probabilities, 1)
                
                pred_idx = predicted.item()
                pred_label = LABELS[pred_idx]
                pred_conf = confidence.item() * 100

            # Hiển thị kết quả bên cột 2
            with col2:
                st.subheader("Kết quả dự đoán")
                if pred_conf > 80:
                    st.success(f"# {pred_label}")
                elif pred_conf > 50:
                    st.warning(f"# {pred_label}")
                else:
                    st.error(f"# {pred_label} (?)")
                
                st.metric(label="Độ tin cậy", value=f"{pred_conf:.2f}%")
                st.progress(int(pred_conf))

                # Chi tiết xác suất
                st.markdown("---")
                st.write("📊 **Chi tiết xác suất:**")
                probs_np = probabilities.numpy()[0]
                # Top 3 dự đoán cao nhất
                top3_idx = np.argsort(probs_np)[-3:][::-1]
                
                for idx in top3_idx:
                    st.write(f"- **{LABELS[idx]}**: {probs_np[idx]*100:.2f}%")