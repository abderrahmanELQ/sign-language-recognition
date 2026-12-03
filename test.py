import torch

from torch.utils.data import DataLoader

from src.preprocessing.dataset_loader import ASLDataset
from src.preprocessing.preprocess import transform
from src.model.cnn import ASLCNN


test_dataset = ASLDataset(
    "dataset/raw/asl_alphabet_test",
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)


print("test img : ", len(test_dataset))

print("Classes:", test_dataset.classes)


model = ASLCNN()


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using:", device)


model = model.to(device)


model.load_state_dict(
    torch.load(
        "saved_models/asl_model.pth",
        map_location=device,
        weights_only=True
    )
)


model.eval()


correct = 0
total = 0


with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        correct += (predicted == labels).sum().item()

        total += labels.size(0)


accuracy = correct / total * 100


print(
    f"Test Accuracy: {accuracy:.2f}%"
)