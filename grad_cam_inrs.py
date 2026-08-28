import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from einops import rearrange

from occlusion import get_models, get_trained_siren
from siren_model import SirenModel
from tconfig import get_config
from util import get_mgrid, preview_img
from wt import WT


def fashionMnist_labels():
    """0: T-shirt/top
    1: Trouser
    2: Pullover
    3: Dress
    4: Coat
    5: Sandal
    6: Shirt
    7: Sneaker
    8: Bag
    9: Ankle boot"""
    return {
        0: "T-shirt/top",
        1: "Trousers",
        2: "Pullover",
        3: "Dress",
        4: "Coat",
        5: "Sandal",
        6: "Shirt",
        7: "Sneaker",
        8: "Bag",
        9: "Ankle boot",
    }


def CIFAR10_labels():
    """0: airplane
    1: automobile
    2: bird
    3: cat
    4: deer
    5: dog
    6: frog
    7: horse
    8: ship
    9: truck
    """
    return {
        0: "airplane",
        1: "automobile",
        2: "bird",
        3: "cat",
        4: "deer",
        5: "dog",
        6: "frog",
        7: "horse",
        8: "ship",
        9: "truck",
    }


def imagenette_labels():
    """tench, English springer, cassette player, chain saw, church, French
    horn, garbage truck, gas pump, golf ball, parachute
    """
    names = [
        "tench",
        "English springer",
        "cassette player",
        "chain saw",
        "church",
        "French horn",
        "garbage truck",
        "gas pump",
        "golf ball",
        "parachute",
    ]
    return {i: el for i, el in enumerate(names)}


def vis_image(p, device: str | torch.device = "cuda:0", idx=0):
    if isinstance(device, str):
        device = torch.device(device)
    x = torch.load(p, map_location=device)["image"].permute(0, 2, 3, 1)
    return to_image(x[idx, ...].detach().cpu().numpy())


def to_image(x):
    # print(x.shape, x.min(), x.max())
    pixlset = x
    pixlset = pixlset.clip(-1, 1)
    pixlset = (pixlset + 1) / 2 * 255
    pixlset = pixlset.astype(np.uint8)
    # print(pixlset.shape)
    pil_img = pixlset  # Image.fromarray(pixlset, mode="RGB")
    return pil_img


def grad_cam(model, siren, device, target_class=None, conf=None):
    model.eval()
    reps = False
    all = []
    for w, b in siren:
        assert len(w.shape) == 3, f"w should be 3D, {w.shape}"
        assert len(b.shape) == 2, f"b should be 2D, {b.shape}"
        # w as [N, CI, CO] and b as [N, CO]
        b = b.unsqueeze(1)  # [N, 1, CO]
        w = torch.cat([w, b], dim=1)  # [N, CI+1, CO]
        w = rearrange(w, "n ci co -> n co ci")  # [N, CO, CI+1]
        all += [w]
    print([x.shape for x in all])
    all = torch.cat(all, dim=1).repeat(1, len(siren) if reps else 1, 1)  # [N, CO, CI+1]

    all = torch.autograd.Variable(all, requires_grad=True)

    logits = model(all)
    if logits.shape[0] != 1:
        ret = []
        for x in siren:
            ret += [x[0], x[1]]
    pred = logits.argmax(dim=1)
    logits[0, pred].backward(retain_graph=True)
    # gr_chunks = torch.chunk(all.grad[0, :, 0], chunks=4)

    ret = []
    split = torch.chunk(all.grad * all, chunks=len(siren), dim=1)
    for i, w in enumerate(split):
        w = rearrange(w, "n co ci -> n ci co")
        [w, b] = w[:, :-1, :], w[:, -1:, :]
        print(w.shape, b.shape)
        w = w.detach()
        b = b.squeeze(1).detach()
        ret += [w, b]

    return ret


if __name__ == "__main__":
    conf = get_config()
    conf["device"] = "cpu"
    conf["class_count"] = 10
    model = WT(128, conf)
    siren = SirenModel(1, [128] * 4, 1, 30).to(conf["device"])
    print(siren.sirens)
    params = []
    for p1, p2 in zip(
        list(siren.parameters())[3:-1:2], list(siren.parameters())[4:-1:2]
    ):
        params += [(p1.unsqueeze(0), p2.unsqueeze(0))]
        print(params[-1][0].shape, params[-1][1].shape)
    w_repl = grad_cam(model, params, conf["device"])

    model_name = "siren_cifar_save_all"
    model_dir = "OG/training"
    mgrided = get_mgrid(32, 32, conf["device"]).unsqueeze(0).expand(1, -1, -1)

    fig, axs = plt.subplots(4, 4, figsize=(10, 10))
    axs = axs.flatten()
    for i, ax in enumerate(axs):
        ax.imshow(vis_image(f"{model_dir}/{model_name}.pt", idx=i))
    plt.savefig(f"{model_dir}/{model_name}_image.png")
    plt.close()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for j in os.listdir(f"{model_dir}/{model_name}_weights_offset"):
        fig, axs = plt.subplots(4, 4, figsize=(10, 10))
        axs = axs.flatten()
        fig2, axs2 = plt.subplots(4, 4, figsize=(10, 10))
        axs2 = axs2.flatten()
        print(j)
        for i, ax in enumerate(axs):
            siren_rgb, classifier, meta_sgd = get_models(
                f"{model_dir}/{model_name}.pt",  #'OG/epoch1_ckpt/siren_rgb.pt', # 'OG/checkpoints/cifar__first.pt',
                device,
                classifier_class=WT,
            )

            siren_rgb_w_list, wo = get_trained_siren(
                f"{model_dir}/{model_name}_weights_offset/{j}",  #'OG/epoch1_ckpt/siren_weights_offset.pt', # 'OG/epoch1_ckpt/siren_cifar__first_weights_offset_.pt', #
                siren_rgb,
                device,
                idx=i,
            )
            siren_rgb_w_list = siren_rgb_w_list[1:]
            w_repl = grad_cam(classifier, siren_rgb_w_list, device)
            logs = classifier(siren_rgb_w_list)
            pd = {}
            preview_img(
                siren_rgb,
                mgrided,
                wo,
                [0],
                pd,
                device,
                32,
                32,
                segm=False,
                verbose=False,
            )
            axs2[i].imshow(to_image(pd["images"][-1].detach().cpu().numpy()))
            vis_img, important_weights = siren_rgb.visualize(
                weights_replaced=w_repl, alpha=0.75, threshold=0.80
            )
            print(logs)
            cifar_labels = CIFAR10_labels()
            print(
                f"Predicted label: {cifar_labels[logs.argmax().item()]}, {len(important_weights)} visible"
            )
            ax.set_title(
                f"Predicted label: {cifar_labels[logs.argmax().item()]},\n{len(important_weights)} visible "
            )
            ax.imshow(vis_img)
            ax.axis("off")

        fig.savefig(f"{model_dir}/{model_name}_{j[:-3]}_image_grad_cam_{i}.png")
        fig2.savefig(f"{model_dir}/{model_name}_{j[:-3]}_images.png")
        plt.show()
        plt.close()
