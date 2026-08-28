import matplotlib.pyplot as plt
import numpy as np
import pytorch_lightning as pl
import torch

import inr_easy


def grad_cam(model, co, img):

    pixel_values = model(co)  # Forward pass

    # We need a scalar loss to backprop, so we take the mean across the batch
    # This effectively averages the gradient influence over the N pixels
    loss = ((pixel_values - img) ** 2).mean()

    loss.backward()

    # The gradients are stored in the INR parameters
    # You can aggregate them
    importance_map = [p.grad for p in model.parameters()]
    print([x.shape for x in importance_map])
    importance_map = np.concatenate(importance_map[2:-2:2], axis=0)
    print(importance_map.shape)
    plt.imshow(importance_map)
    plt.show()
    return importance_map


def main():
    data = plt.imread("../bus_0001-l.png")  # .mean(axis=-1)
    data = data[..., np.newaxis]
    model = inr_easy.INREasy(
        out_size=1, hidden_size=64, num_hidden=5, im_size=data.shape, omega=30
    )
    dm = inr_easy.INREasyDataModule(data, batch_size=1)
    trainer = pl.Trainer(max_epochs=100, devices=0)
    trainer.fit(model, dm.train_dataloader())

    cords, im = next(iter(dm.train_dataloader()))
    ind = torch.randint(0, cords.shape[1], (cords.shape[1] // 10,))
    print(cords.shape, im.shape, ind.shape)
    imp1 = grad_cam(model, cords, im)
    imp01 = grad_cam(model, cords[:, ind, :], im[:, ind, :])
    imp02 = grad_cam(model, cords[:, ::10, :], im[:, ::10, :])
    coef = np.corrcoef(imp1.reshape(-1), imp01.reshape(-1))
    coef2 = np.corrcoef(imp1.reshape(-1), imp02.reshape(-1))
    print(
        "Difference in importance maps: ",
        np.mean(np.abs(imp1 - imp01)),
        "Corr coef: ",
        coef,
        "",
    )
    print(
        "Difference in importance maps: ",
        np.mean(np.abs(imp1 - imp02)),
        "Corr coef: ",
        coef2,
        "",
    )

    out = model(cords).detach().reshape(data.shape).numpy()

    omax = out.max(axis=(0, 1))
    omin = out.min(axis=(0, 1))
    plt.imshow((out - omin) / (omax - omin))
    plt.show()


if __name__ == "__main__":
    main()
