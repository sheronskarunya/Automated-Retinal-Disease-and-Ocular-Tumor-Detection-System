import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2
from flask import Flask, render_template, request, redirect, url_for

# --- CONFIGURATION ---
app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
MODEL_PATH = 'model.pth' 
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Create upload folder if not exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

CLASSES = [
    'Central Serous Chorioretinopathy', 'Diabetic Retinopathy', 'Disc Edema', 
    'Glaucoma', 'Healthy', 'Macular Scar', 'Myopia', 
    'Retinal Detachment', 'Retinitis Pigmentosa'
]

# --- GLOBAL HOOK VARIABLES ---
gradients = None
activations = None

def backward_hook(module, grad_input, grad_output):
    global gradients
    gradients = grad_output[0]

def forward_hook(module, input, output):
    global activations
    activations = output

# --- MODEL LOADING ---
def load_trained_model():
    print("Loading EfficientNet-B0...")
    model = models.efficientnet_b0(weights=None) 
    
    num_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(num_features, 256),
        nn.ReLU(),
        nn.Dropout(p=0.3),
        nn.Linear(256, len(CLASSES))
    )
    
    # Load Weights
    state_dict = torch.load(MODEL_PATH, map_location=torch.device('cpu'))
    
    # Fix 'module.' prefix if present
    new_state_dict = {}
    for k, v in state_dict.items():
        name = k.replace("module.", "") 
        new_state_dict[name] = v
        
    model.load_state_dict(new_state_dict)
    model.eval() 
    
    # REGISTER HOOKS (Important: Register once)
    target_layer = model.features[-1]
    target_layer.register_full_backward_hook(backward_hook)
    target_layer.register_forward_hook(forward_hook)
    
    print("Model loaded and Hooks registered successfully!")
    return model

# Initialize model
model = load_trained_model()

# --- HELPER FUNCTIONS ---

def process_image(image_path):
    img = Image.open(image_path).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    return transform(img).unsqueeze(0) 

def generate_heatmap(image_path, pred_idx, output_tensor):
    """
    Generates Grad-CAM heatmap, saves it, and returns the filename.
    """
    # 1. Backward Pass to get gradients
    model.zero_grad()
    score = output_tensor[0, pred_idx]
    score.backward()
    
    # 2. Compute Heatmap using Globals
    pooled_gradients = torch.mean(gradients, dim=[0, 2, 3])
    
    # Clone activations to avoid modifying the global variable in place if needed
    acts = activations.detach().clone()
    
    for i in range(acts.shape[1]):
        acts[:, i, :, :] *= pooled_gradients[i]
        
    heatmap = torch.mean(acts, dim=1).squeeze()
    heatmap = torch.relu(heatmap)
    heatmap /= torch.max(heatmap)
    heatmap = heatmap.cpu().numpy()
    
    # 3. Image Processing (OpenCV)
    # Read original image again to overlay
    original_img = cv2.imread(image_path) # Reads in BGR
    heatmap_resized = cv2.resize(heatmap, (original_img.shape[1], original_img.shape[0]))
    
    # Create Color Map
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    
    # Blend: 0.4 Heatmap + 0.6 Original
    superimposed = cv2.addWeighted(heatmap_color, 0.4, original_img, 0.6, 0)
    
    # 4. Save Heatmap
    filename = os.path.basename(image_path)
    heatmap_filename = "heatmap_" + filename
    heatmap_path = os.path.join(app.config['UPLOAD_FOLDER'], heatmap_filename)
    
    cv2.imwrite(heatmap_path, superimposed)
    
    return heatmap_filename

# --- ROUTE ---

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)
            
        file = request.files['file']
        
        if file.filename == '':
            return redirect(request.url)

        if file:
            # 1. Save Original Image
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filepath)
            
            # 2. Predict
            tensor = process_image(filepath)
            
            # We need gradients, so no torch.no_grad() for the whole block!
            # But we are in eval mode, so we must enable grad manually for the input
            # Actually, for model weights it's fine, we just need backward pass.
            
            outputs = model(tensor)
            probs = torch.nn.functional.softmax(outputs, dim=1)[0]
            conf, pred_idx = torch.max(probs, 0)
            
            prediction = CLASSES[pred_idx.item()]
            confidence = f"{conf.item() * 100:.2f}%"
            
            # 3. Generate Grad-CAM
            heatmap_filename = generate_heatmap(filepath, pred_idx, outputs)
            
            return render_template('index.html', 
                                   image_loc=file.filename,
                                   heatmap_loc=heatmap_filename,  # <--- NEW PARAMETER
                                   prediction=prediction, 
                                   confidence=confidence)

    return render_template('index.html', image_loc=None)

if __name__ == '__main__':
    app.run(debug=True, port=5000)