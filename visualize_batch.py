import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

from src.preprocessing.dataset_loader import ASLDataset
from src.preprocessing.preprocess import transform


# Create the Dataset
train_dataset = ASLDataset(
    "dataset/raw/asl_alphabet_train",
    transform=transform
)


# Create the DataLoader
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)


# Get one batch
images, labels = next(iter(train_loader))


# Undo normalization
images = images * 0.5 + 0.5


# Create a 2 × 4 grid
fig, axes = plt.subplots(2, 4)


# Go through the first 8 images
for index, ax in enumerate(axes.flat):

    # Get one image
    image = images[index]

    # Change [C, H, W] to [H, W, C]
    image = image.permute(1, 2, 0)

    # Get the numerical label
    label = labels[index]

    # Convert the label number to the class name
    class_name = train_dataset.classes[label]

    # Display the image
    ax.imshow(image)

    # Display the letter
    ax.set_title(class_name)

    # Hide the axis
    ax.axis("off")


plt.show()