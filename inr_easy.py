from collections import OrderedDict

import numpy as np
import pytorch_lightning as pl
import torch
from torch import nn
from torch.utils.data.dataset import Dataset


class SineLayer(torch.nn.Module):
    """
    Represents a sine activation-based neural network layer.
    Like in the original paper, the weights are initialized randomly.
    see: `https://arxiv.org/pdf/2006.09661`
    :ivar in_features: Number of input features to this layer.
    :type in_features: int
    :ivar out_features: Number of output features produced by this layer.
    :type out_features: int
    :ivar omega_0: Scaling factor for the frequency of the sine function. Default is 30.
    :type omega_0: int
    :ivar is_first: Indicates if this is the first layer. Affects weight initialization.
    :type is_first: bool
    :ivar linear: Linear transformation applied to the input.
    :type linear: torch.nn.Linear
    """

    def __init__(
        self, in_features, out_features, omega_0: int = 30, first: bool = False
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.omega_0 = omega_0
        self.is_first = first
        self.linear = torch.nn.Linear(in_features, out_features)
        self.init_weights()

    def init_weights(self):
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1 / self.in_features, 1 / self.in_features)
            else:
                self.linear.weight.uniform_(
                    -np.sqrt(6 / self.in_features) / self.omega_0,
                    np.sqrt(6 / self.in_features) / self.omega_0,
                )

    def forward(self, input):
        return torch.sin(self.omega_0 * self.linear(input))


def get_mgrid(sidelens):
    """Generates a flattened grid of (x,y,...) coordinates in a range of -1 to 1.
    sidelen: list[int]"""
    tensors = tuple(torch.linspace(-1, 1, steps=sidelen) for sidelen in sidelens)
    mgrid = torch.stack(torch.meshgrid(*tensors), dim=-1)
    mgrid = mgrid.reshape(-1, len(sidelens))
    return mgrid


class INREasy(pl.LightningModule):
    """
    First attempt at INR, working on SIREN implementation
    """

    def __init__(
        self,
        input_size: int = 2,
        hidden_size: int = 64,
        out_size: int = 3,
        num_hidden: int = 3,
        omega: int = 40,
        im_size=(256, 256, 3),
    ):
        super().__init__()

        model = OrderedDict()
        model["input"] = SineLayer(input_size, hidden_size, omega, first=True)
        for i in range(num_hidden):
            model[f"hidden_{i}"] = SineLayer(hidden_size, hidden_size, omega)

        model["output"] = torch.nn.Linear(hidden_size, out_size)

        self.model = torch.nn.ModuleDict(model)  # torch.nn.Sequential(model)
        self.lr = 1e-4
        self.anim = []
        self.im_size = im_size

    def forward(self, x):
        for k, v in self.model.items():
            # input(f"{x.shape} {k}, {v}")
            x = v(x) + x if k.startswith("hidden") else v(x)
        return x

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        return optimizer

    def freeze_zeros(self, threshold=1e-10):
        for param in self.parameters():
            if torch.abs(param).max() < threshold:
                param.requires_grad = False

    def get_weights(self):
        weights = []
        for k, v in self.model.items():
            if k != "output":
                v = v.linear
            assert isinstance(v, nn.Linear)
            weights.append(np.ravel(v.weight.detach().cpu().numpy()))
            # print(k, weights[-1].shape)
            weights.append(v.bias.detach().cpu().numpy())
        weights = np.concatenate(weights)
        return weights

    def load_weights(self, weights, mask=None):
        for k, v in self.model.items():
            if k != "output":
                v = v.linear
            assert isinstance(v, nn.Linear)
            # print(k, v.weight.shape, v.bias.shape)
            # print(weights[:v.weight.numel()].shape, weights[v.weight.numel():v.weight.numel()+v.bias.numel()].shape)
            v.weight = torch.nn.Parameter(
                torch.tensor(weights[: v.weight.numel()]).reshape(v.weight.shape)
            )
            weights = weights[v.weight.numel() :]
            v.bias = torch.nn.Parameter(
                torch.tensor(weights[: v.bias.numel()]).reshape(v.bias.shape)
            )
            weights = weights[v.bias.numel() :]
            if mask is not None and v.weight.grad is not None:
                print(v.weight.grad, v.bias.grad)
                v.weight.grad = v.weight.grad * mask[: v.weight.numel()].reshape(
                    v.weight.shape
                )
                mask = mask[v.weight.numel() :]
                v.bias.grad = v.bias.grad * mask[: v.bias.numel()].reshape(v.bias.shape)
                mask = mask[v.bias.numel() :]

    def apply_mask(self, mask):
        """Apply mask to model weights after each optimizer step"""
        mask_idx = 0

        def get_mask_hook(mask_slice):
            def hook(grad):
                return grad * mask_slice

            return hook

        for k, v in self.model.items():
            layer = v.linear if k != "output" else v
            assert isinstance(layer, nn.Linear)

            # Create mask for weight
            weight_size = layer.weight.numel()
            weight_mask = torch.tensor(
                mask[mask_idx : mask_idx + weight_size].reshape(layer.weight.shape),
                dtype=layer.weight.dtype,
                device=torch.device("cuda"),
            )
            print(layer.weight.device, weight_mask.device)
            layer.weight.register_hook(get_mask_hook(weight_mask))
            mask_idx += weight_size

            # Create mask for bias
            bias_size = layer.bias.numel()
            bias_mask = torch.tensor(
                mask[mask_idx : mask_idx + bias_size],
                dtype=layer.bias.dtype,
                device=torch.device("cuda"),
            )
            layer.bias.register_hook(get_mask_hook(bias_mask))
            mask_idx += bias_size

    def _step(self, batch, split: str):
        loss = 0
        coords, y = batch
        y_hat = self(coords)

        loss += torch.nn.functional.mse_loss(y_hat, y)
        self.anim.append(y_hat.detach().cpu().view(self.im_size).numpy())
        self.log(f"{split}_loss", loss)
        return loss


class ImageFitting(Dataset):
    def __init__(self, img):
        super().__init__()
        self.pixels = torch.tensor(img, dtype=torch.float32).reshape(
            (-1, img.shape[-1])
        )
        sidelengths = [img.shape[0], img.shape[1]]
        self.coords = get_mgrid(sidelengths)

    def __len__(self):
        return 1

    def __getitem__(self, index):
        if index > 0:
            raise IndexError

        return self.coords, self.pixels


class INREasyDataModule(pl.LightningDataModule):
    def __init__(self, img, batch_size: int = 32):
        super().__init__()
        self.batch_size = batch_size
        self.img: np.array = img
        self.data: Dataset = ImageFitting(self.img)  # INREasyDataset(self.img)

    def train_dataloader(self):
        return torch.utils.data.DataLoader(
            self.data, batch_size=self.batch_size, shuffle=True, num_workers=10
        )
