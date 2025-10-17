#!/usr/bin/env python3
"""
Script untuk membuat dummy ONNX model untuk FER2013 testing
Input: (batch_size, 1, 48, 48) - grayscale images
Output: (batch_size, 7) - emotion logits
"""

import torch
import torch.nn as nn
import numpy as np
import os

class DummyFER2013Model(nn.Module):
    """Dummy CNN model untuk testing FER2013 evaluation pipeline"""
    
    def __init__(self):
        super(DummyFER2013Model, self).__init__()
        self.features = nn.Sequential(
            # Conv Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 48x48 -> 24x24
            
            # Conv Block 2  
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 24x24 -> 12x12
            
            # Conv Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 12x12 -> 6x6
        )
        
        # Fully connected layers
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 7)  # 7 emotion classes
        )
    
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)  # Flatten
        x = self.classifier(x)
        return x

def create_dummy_onnx_model(output_path: str):
    """Buat dummy ONNX model dan simpan ke file"""
    
    # Buat model
    model = DummyFER2013Model()
    model.eval()
    
    # Dummy input untuk export
    dummy_input = torch.randn(1, 1, 48, 48)
    
    # Export ke ONNX
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    
    print(f"✅ Dummy ONNX model berhasil dibuat: {output_path}")
    
    # Test inference dengan ONNX Runtime
    try:
        import onnxruntime as ort
        
        # Load dan test model
        session = ort.InferenceSession(output_path)
        
        # Test dengan random input
        test_input = np.random.randn(1, 1, 48, 48).astype(np.float32)
        outputs = session.run(None, {'input': test_input})
        
        print(f"✅ ONNX model test berhasil!")
        print(f"   Input shape: {test_input.shape}")
        print(f"   Output shape: {outputs[0].shape}")
        print(f"   Output range: [{outputs[0].min():.3f}, {outputs[0].max():.3f}]")
        
    except ImportError:
        print("⚠️ ONNX Runtime tidak tersedia untuk testing")
    except Exception as e:
        print(f"❌ Error testing ONNX model: {e}")

if __name__ == "__main__":
    # Buat directory artifacts jika belum ada
    artifacts_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "artifacts")
    os.makedirs(artifacts_dir, exist_ok=True)
    
    # Path output
    output_path = os.path.join(artifacts_dir, "dummy_fer2013_model.onnx")
    
    print("🔧 Membuat dummy ONNX model untuk FER2013...")
    create_dummy_onnx_model(output_path)
    
    print(f"\n🎯 Model siap untuk testing dengan:")
    print(f"   python scripts/evaluate_fer2013_onnx.py \\")
    print(f"     --csv data/fer2013.csv \\")
    print(f"     --onnx {output_path} \\")
    print(f"     --outdir artifacts/eval \\")
    print(f"     --subset 100")
