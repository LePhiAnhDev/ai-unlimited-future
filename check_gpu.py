import torch

if torch.cuda.is_available():
    print("✅ GPU đã sẵn sàng để sử dụng.")
    print(f"→ Tên GPU: {torch.cuda.get_device_name(0)}")
else:
    print("❌ Không tìm thấy GPU. Sẽ dùng CPU.")
