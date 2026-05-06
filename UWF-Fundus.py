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
# Make sure this matches the name of the file you saved earlier
MODEL_PATH = 'best_fundus_model.pth' 
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Create upload folder if not exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# YOUR SPECIFIC CLASSES (Alphabetical order, matching ImageFolder)
CLASSES = [
    'Choroidal Hemangioma (CH)', 
    'Choroidal Osteoma (CO)', 
    'Normal', 
    'Retinal Capillary Hemangioma (RCH)', 
    'Retinoblastoma (RB)', 
    'Uveal Melanoma (UM)'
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
    model = models.efficientnet_b0(weights=None) # No need for ImageNet weights now, we load ours
    
    # RECONSTRUCT EXACTLY AS TRAINED
    # We used a single Linear layer in the previous training step
    num_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_features, len(CLASSES))
    
    # Load Weights
    device = torch.device('cpu') # Run inference on CPU
    try:
        state_dict = torch.load(MODEL_PATH, map_location=device)
        model.load_state_dict(state_dict)
    except FileNotFoundError:
        print(f"ERROR: Model file '{MODEL_PATH}' not found!")
        exit()
        
    model.eval() 
    
    # REGISTER HOOKS FOR GRAD-CAM
    # model.features[-1] is the last convolutional block in EfficientNet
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
    # 1. Backward Pass
    model.zero_grad()
    score = output_tensor[0, pred_idx]
    score.backward()
    
    # 2. Compute Heatmap
    pooled_gradients = torch.mean(gradients, dim=[0, 2, 3])
    acts = activations.detach().clone()
    
    for i in range(acts.shape[1]):
        acts[:, i, :, :] *= pooled_gradients[i]
        
    heatmap = torch.mean(acts, dim=1).squeeze()
    heatmap = torch.relu(heatmap)
    
    # Avoid divide by zero
    if torch.max(heatmap) != 0:
        heatmap /= torch.max(heatmap)
    
    heatmap = heatmap.cpu().numpy()
    
    # 3. Overlay on Image
    original_img = cv2.imread(image_path)
    if original_img is None: return None

    heatmap_resized = cv2.resize(heatmap, (original_img.shape[1], original_img.shape[0]))
    
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    
    superimposed = cv2.addWeighted(heatmap_color, 0.4, original_img, 0.6, 0)
    
    # 4. Save
    filename = "heatmap_" + os.path.basename(image_path)
    heatmap_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    cv2.imwrite(heatmap_path, superimposed)
    
    return filename

# --- ROUTE ---
@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files: return redirect(request.url)
        file = request.files['file']
        if file.filename == '': return redirect(request.url)

        if file:
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filepath)
            
            # Predict
            tensor = process_image(filepath)
            outputs = model(tensor)
            probs = torch.nn.functional.softmax(outputs, dim=1)[0]
            conf, pred_idx = torch.max(probs, 0)
            
            prediction = CLASSES[pred_idx.item()]
            confidence = f"{conf.item() * 100:.2f}%"
            
            # Generate Heatmap
            heatmap_filename = generate_heatmap(filepath, pred_idx, outputs)
            
            return render_template('index.html', 
                                   image_loc=file.filename,
                                   heatmap_loc=heatmap_filename,
                                   prediction=prediction, 
                                   confidence=confidence)

    return render_template('index.html', image_loc=None)

if __name__ == '__main__':
    app.run(debug=True, port=5000)