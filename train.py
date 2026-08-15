import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import os

def main():
    # 1. Device configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"==========================================")
    print(f"Starting VeriSight Training Engine")
    print(f"Device: {device}")
    print(f"==========================================")

    # 2. Data Transformations & Augmentation
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 3. Load Local Dataset
    data_dir = './data/train'
    if not os.path.exists(data_dir):
        # Fallback check if unzipped directly inside data
        if os.path.exists('./data/REAL'):
            data_dir = './data'
        else:
            raise FileNotFoundError(f"Could not find training images in ./data/train. Please check your extracted folders.")

    print(f"Loading images from: {data_dir}")
    full_dataset = datasets.ImageFolder(data_dir, transform=train_transform)
    print(f"Found {len(full_dataset)} total images across classes: {full_dataset.classes}")

    # Split: 85% Training, 15% Validation
    train_size = int(0.85 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    # Apply validation transform without augmentation
    val_dataset.dataset.transform = val_transform

    train_loader = DataLoader(
        train_dataset, 
        batch_size=64, 
        shuffle=True, 
        num_workers=4, 
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=64, 
        shuffle=False, 
        num_workers=4
    )

    # 4. Model Architecture (EfficientNet-B0)
    print("\nInitializing EfficientNet-B0 backbone...")
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)

    # Freeze feature extraction layers
    for param in model.parameters():
        param.requires_grad = False

    # Replace classifier head for REAL (0) vs FAKE (1)
    num_ftrs = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(num_ftrs, 2)
    )
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.classifier.parameters(), lr=0.001)

    # 5. Training and Validation Loop
    epochs = 3
    for epoch in range(epochs):
        print(f"\n--- Epoch {epoch + 1}/{epochs} ---")
        
        # --- TRAINING PHASE ---
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        train_bar = tqdm(train_loader, desc="Training")
        for inputs, labels in train_bar:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            correct_train += torch.sum(preds == labels.data).item()
            total_train += labels.size(0)

            train_bar.set_postfix(
                loss=f"{loss.item():.4f}", 
                acc=f"{100 * correct_train / total_train:.2f}%"
            )

        epoch_loss = running_loss / total_train
        epoch_acc = (correct_train / total_train) * 100

        # --- VALIDATION PHASE ---
        model.eval()
        correct_val = 0
        total_val = 0
        with torch.no_grad():
            for inputs, labels in tqdm(val_loader, desc="Evaluating"):
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                correct_val += torch.sum(preds == labels.data).item()
                total_val += labels.size(0)

        val_acc = (correct_val / total_val) * 100
        print(f"Epoch {epoch + 1} Summary -> Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.2f}% | Val Acc: {val_acc:.2f}%")

    # 6. Save Trained Weights
    output_path = 'verisight_model.pth'
    torch.save(model.state_dict(), output_path)
    print(f"\nModel successfully trained and saved to: {output_path}")

if __name__ == '__main__':
    main()