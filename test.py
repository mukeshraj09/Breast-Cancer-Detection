import torch
import torch.nn as nn
import torchvision.models as models

# Define your custom model class
class ResNetCustomModel(nn.Module):
    def __init__(self, num_classes=3):
        super(ResNetCustomModel, self).__init__()
        
        # Load pretrained ResNet-50 model
        self.resnet = models.resnet50(pretrained=True)
        
        # Freeze the pretrained layers (optional)
        for param in self.resnet.parameters():
            param.requires_grad = False
        
        # Replace the final fully connected layer with custom layers
        num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.resnet(x)

# Step 1: Initialize the model and load the state dictionary
model = ResNetCustomModel(num_classes=3)
model.load_state_dict(torch.load("resnet_custom_model.pth", map_location=torch.device('cpu')))

# Step 2: Save the entire model
torch.save(model, "resnet_custom_full_model.pth")
print("Full model saved as resnet_custom_full_model.pth")
