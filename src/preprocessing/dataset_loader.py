from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset


class ASLDataset(Dataset):

    def __init__(self, dataset_path, transform=None):

        self.dataset_path = Path(dataset_path)
        self.transform = transform

        self.classes = []
        self.image_paths = []
        self.labels = []

        class_folders = sorted(
            [folder for folder in self.dataset_path.iterdir()
            if folder.is_dir()]
        )

        for class_index, class_folder in enumerate(class_folders):

            class_name = class_folder.name
            self.classes.append(class_name)

            for image_path in class_folder.iterdir():

                if image_path.suffix.lower() in [".jpg", ".jpeg", ".png"]:

                    self.image_paths.append(image_path)
                    self.labels.append(class_index)


    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image_path = self.image_paths[index]
        label = self.labels[index]

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label