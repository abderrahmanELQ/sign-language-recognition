from torch.utils.data import DataLoader

from src.preprocessing.dataset_loader import ASLDataset
from src.preprocessing.preprocess import transform

train_dataset = ASLDataset( "dataset/raw/asl_alphabet_train" ,
                            transform=transform)


train_loader = DataLoader(train_dataset,
                          batch_size=32,
                          shuffle=True)

images, labels = next(iter(train_loader))

print("Images shape:", images.shape)
print("Labels shape:", labels.shape)