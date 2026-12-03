import torch
import torch.nn as nn

from torch.utils.data import DataLoader ,random_split

from src.preprocessing.dataset_loader import ASLDataset
from src.preprocessing.preprocess import transform
from src.model.cnn import ASLCNN



train_dataset = ASLDataset("dataset/raw/asl_alphabet_train",transform=transform)


train_size = int(0.8 * len(train_dataset))
val_size = len(train_dataset) - train_size


train_dataset ,val_dataset = random_split(train_dataset ,[train_size ,val_size])


train_loader = DataLoader(train_dataset ,batch_size=32 ,shuffle=True)
val_loader = DataLoader(val_dataset ,batch_size=32,shuffle=False)


print("Total:", len(train_dataset) + len(val_dataset))
print("Training:", len(train_dataset))
print("Validation:", len(val_dataset))

model = ASLCNN()
print(model)


criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters() ,lr = 0.001)

device =torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("using : ",device)
model = model.to(device)


for epoch in range(30):

    model.train()

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs ,labels)

        loss.backward()
        optimizer.step()
        print( f"Epoch [{epoch + 1}/30], Loss: {loss.item():.4f}" )

    model.eval()

    val_correct = 0
    val_total = 0
    val_loss = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss += loss.item()

            _, predicted = torch.max(outputs, 1)

            val_correct += (predicted == labels).sum().item()
            val_total += labels.size(0)

    val_accuracy = val_correct / val_total * 100
    print(
        f"Epoch [{epoch + 1}/30] "
        f"Validation Loss: {val_loss / len(val_loader):.4f} "
        f"Validation Accuracy: {val_accuracy:.2f}%"
            )

torch.save(
    model.state_dict(),
    "saved_moodels/asl_model.pth"
)

print("Model saved as asl_model.pth")