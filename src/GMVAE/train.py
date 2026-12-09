import torch
from .utils import get_model, NumpyEncoder
import torch.optim as optim
from collections import defaultdict
import numpy as np
import json
from tqdm import tqdm
import logging
import sys
import os


log = logging.getLogger(__name__)


def flatten_mnist(tensor):
    return tensor.reshape(-1, 28*28)


class Trainer:
    def __init__(self, model, optimizer, criterion, train_loader,
                 test_loader, device, path, track_ids=True, tracked_ids={},
                 n=1, binarize_x=False, transform_fn=flatten_mnist):
        """
        Trainer class for training and evaluating a PyTorch model.

        Args:
            model (nn.Module): The PyTorch model to train and _evaluate.
            optimizer (torch.optim.Optimizer): The optimizer for updating
                model parameters.
            criterion (callable): The loss function to compute
                the training loss.
            train_loader (torch.utils.data.DataLoader): DataLoader for
                the training dataset.
            test_loader (torch.utils.data.DataLoader): DataLoader for
                the test dataset.
            device (str): Device to run the computations on ("cuda" or "cpu").
            track_ids (bool): Flag indicating whether to track specific sample
                IDs during training (default: True).
            tracked_ids (set): Set of sample IDs to track during training
                (default: empty set).
            n (int): Number of sample IDs to track during training
                (default: 2).
            transform_fn (callable): Optional function to transform the input
            data (default: flatten_mnist).
        """
        self.optimizer = optimizer
        self.criterion = criterion

        self.train_loader = train_loader
        self.test_loader = test_loader
        self.transform_fn = transform_fn
        self.binarize_x = binarize_x

        self.history = defaultdict(list)
        self.track_ids = track_ids
        self.tracked_ids = tracked_ids
        self.n = n
        self.ids_history = defaultdict(dict)

        self.current_epoch = 0
        self.device = torch.device("cuda" if (torch.cuda.is_available() and device == "cuda") else "cpu")
        self.model = model.to(self.device)
        
        self.path = path

    def train(self, epochs):
        """
        Train the model for the specified number of epochs.

        Args:
            epochs (int): Number of epochs to train the model.
        """
        log.info(f"Training on {self.device}")
        if self.track_ids:
            if len(self.tracked_ids) == 0:
                self.tracked_ids = self._get_n_ids_per_class(self.n)
            self._get_tracked_x_true()

        for epoch in range(epochs):
            self._train_epoch()
            self._evaluate()

            # Track history for ids over epochs:
            if self.track_ids:
                self._infer_tracked_ids()

            train_loss = self.history["train_loss"][-1]
            test_loss = self.history["test_loss"][-1]
            train_acc = self.history["train_accuracy"][-1]
            test_acc = self.history["test_accuracy"][-1]

            log.info(f"Epoch [{epoch+1}/{epochs}], Train Loss: {train_loss:.4f}, "
                     f"Test Loss: {test_loss:.4f} Train Acc: {train_acc:.4f} "
                     f"Test Acc: {test_acc:.4f}")
        # After trainig actions:
        os.makedirs(self.path, exist_ok=True)
        history_path = os.path.join(self.path, "history.json")
        self.dump_to_json(self.history, history_path, indent=4)
        ids_history_path = os.path.join(self.path, "ids_history.json")
        self.dump_to_json(self.ids_history, ids_history_path)

    def get_accuracy(self, y_true, y_pred):
        """
        Get accuracy.
        """
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        corrected_pred = -np.ones_like(y_pred)

        for cls in np.unique(y_pred):
            indx = y_pred == cls
            true_cls = np.bincount(y_true[indx]).argmax()
            corrected_pred[indx] = true_cls
        acc = np.mean(y_true == corrected_pred)
        return acc

    def _train_epoch(self):
        """
        Training loop
        """
        model = self.model.train()
        optimizer = self.optimizer
        criterion = self.criterion
        dataloader = self.train_loader
        device = self.device

        running_loss = 0.0
        running_entropy = 0.0
        pred_labels = []
        true_labels = []

        for data, labels in tqdm(dataloader):
            data = data.to(device)

            if self.transform_fn:
                data = self.transform_fn(data)

            if self.binarize_x:
                batch = data.shape[0]
                thresholds = torch.rand((batch, 1)).to(data.device)
                data = torch.where(data > thresholds, 1.0, 0.0)

            labels = labels.to(device)

            optimizer.zero_grad()
            out_train, out_infer = model(data)
            loss = criterion(data, out_train)
            loss['total_loss'].backward()
            optimizer.step()

            running_loss += loss['total_loss'].item()
            running_entropy += loss["cond_entropy"].item()

            pred_labels.extend(out_infer["y"].detach().cpu().numpy())
            true_labels.extend(labels.detach().cpu().numpy())

        train_loss = running_loss / len(dataloader.dataset)
        cond_entropy = running_entropy / len(dataloader.dataset)
        self.history["train_loss"].append(train_loss)
        self.history["train_accuracy"].append(self.get_accuracy(true_labels, pred_labels))
        self.history["train_cond_entropy"].append(-cond_entropy)
        self.current_epoch += 1
        return train_loss, out_infer

    def _evaluate(self):
        """
        Evaluate the model on the test dataset.

        Returns:
            tuple: A tuple containing the test loss and the inference results.
        """
        model = self.model.eval()
        criterion = self.criterion
        dataloader = self.test_loader
        device = self.device

        running_loss = 0.0
        running_entropy = 0.0
        pred_labels = []
        true_labels = []

        with torch.no_grad():
            for data, labels in dataloader:
                data = data.to(device)
                if self.transform_fn:
                    data = self.transform_fn(data)
                labels = labels.to(device)

                out_train, out_infer = model(data)
                loss = criterion(data, out_train)

                running_loss += loss['total_loss'].item()
                running_entropy += loss["cond_entropy"].item()

                pred_labels.extend(out_infer["y"].detach().cpu().numpy())
                true_labels.extend(labels.detach().cpu().numpy())

        test_loss = running_loss / len(dataloader.dataset)
        cond_entropy = running_entropy / len(dataloader.dataset)
        self.history["test_loss"].append(test_loss)
        self.history["test_accuracy"].append(self.get_accuracy(true_labels, pred_labels))
        self.history["test_cond_entropy"].append(-cond_entropy)
        return test_loss, out_infer

    def _get_n_ids_per_class(self, n):
        """
        Get n samples per class for evaluation.

        Args:
            n (int): Number of samples per class.

        Returns:
            numpy.ndarray: Array of random indices for each class.
        """
        targets = self.test_loader.dataset.targets
        unique_values = targets.unique(return_counts=False)

        random_indices = []

        for value in unique_values:
            indices = torch.where(targets == value)[0]
            random_index = torch.randperm(len(indices))[:n]
            random_indices.extend(indices[random_index])

        # random_indices = torch.tensor(random_indices)
        random_indices = np.array(random_indices)
        return random_indices

    def _get_tracked_x_true(self):
        """
        Get the true images for the tracked IDs and store them in the history.
        """
        for true_id in self.tracked_ids:
            true_id = int(true_id)
            self.ids_history[true_id]["x_true"] = self.test_loader.dataset.data[true_id].cpu().numpy()

    def _infer_tracked_ids(self):
        """
        Infer the latent variables for the tracked IDs and store them in the history.
        """
        model = self.model.eval()
        ids = self.tracked_ids
        dataset = self.test_loader.dataset
        device = self.device

        with torch.no_grad():
            data, labels = dataset.data[ids], dataset.targets[ids]
            data = data.to(device)
            if self.transform_fn:
                data = self.transform_fn(data)/255.0
            labels = labels.to(device)

            _, out_infer = model(data)

            for rel_id, true_id in enumerate(ids):
                true_id = int(true_id)
                for key in out_infer.keys():
                    temp_array = out_infer[key][rel_id].detach().cpu().numpy()
                    self.ids_history[true_id].setdefault(key, []).append(temp_array)

    def dump_to_json(self, data, file_path, indent=None):
        """
        Dump data to a JSON file.

        Args:
            data: Data to be saved as JSON.
            file_path (str): File path where the JSON data will be saved.
            indent (int, optional): Number of spaces for indentation. Defaults to None.
        """
        with open(file_path, 'w') as f:
            json.dump(data, f, indent=indent, cls=NumpyEncoder)
        log.info(f"JSON data saved to: {file_path}")


