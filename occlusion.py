import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from meta_sgd import MetaSGD
from siren_model import SirenModel, minmax
from tconfig import get_config
from wt import WT

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--ckpt", type=str, default="epoch1_ckpt/siren_rgb.pt")
parser.add_argument("--save_to", type=str, default="occlussion_vis.png")
parser.add_argument(
    "--weights", type=str, default="epoch1_ckpt/siren_weights_offset.pt"
)
conf = get_config(parents=[parser])
conf["class_count"] = 10


def score_fn(pred, target):
    return F.mse_loss(pred, target)


def occlusion(model, siren, device):
    model.eval()
    img = siren
    with torch.no_grad():
        no_occ_pred = model(img)
    # Take the weights of the siren representing our image and zero out each neuron's weight, checking how the
    # prediction changes with this pixel occluded. Can also do this in a "sliding window" fashion. Create a
    # corresponding weight matrix `W`. It should be a matrix of the same shape as weights of a siren, but for each neuron
    # corresponding weight should be a mse loss between the prediction without occlusion and the prediction with
    # this neuron occluded. Plot this weight matrix using `siren.visualize(weights_replaced=W)`.

    W = []
    # siren.sirens: [W0, b0, W1, b1, ..., WL, bL] where Wi: [CI, CO], bi: [CO]
    params = []
    for p in siren:
        params += [(p[0], p[1])]
    # Build W with same shapes, fill with zeros initially
    for ps in params:
        for p in ps:
            # W.append(torch.zeros_like(p, device=p.device))
            W.append(torch.randn_like(p, device=p.device) * 100)

    # For each layer (weight matrix and bias), occlude each neuron (column j and bias[j])
    """Start main loop"""
    with torch.no_grad():
        for li in range(0, len(params)):
            w = params[li][0].squeeze(0)  # [CI, CO]
            b = params[li][1].squeeze(0)  # [CO]
            CI, CO = w.shape[0], w.shape[1]

            # Keep originals for restoration
            w_orig = w.clone()
            b_orig = b.clone()

            # Convenience references to the output slots
            W_w = W[li * 2]
            W_b = W[li * 2 + 1]

            for j in tqdm(range(CO)):
                # Zero-out neuron j (its incoming weights column and its bias)
                for i in range(CI):
                    col_backup = w_orig[i, j].clone()

                    w[i, j] = 0.0

                    # Forward with occlusion
                    params_occluded = (
                        params[:li]
                        + [(w.unsqueeze(0), b.unsqueeze(0))]
                        + params[li + 1 :]
                    )
                    pred_occ = model(params_occluded)
                    score = score_fn(pred_occ, no_occ_pred)
                    # Fill the cell (i, j) in W_w with the score
                    W_w[:, i, j] = score
                    # Restore original weights for next neuron
                    w[i, j] = col_backup

                # Repeat for biases
                bias_backup = b_orig[j].clone()
                b[j] = 0.0

                params_occluded = (
                    params[:li] + [(w.unsqueeze(0), b.unsqueeze(0))] + params[li + 1 :]
                )
                pred_occ = model(params_occluded)
                score = score_fn(pred_occ, no_occ_pred)

                W_b[:, j] = score
                b[j] = bias_backup

            # Ensure parameters are exactly restored at the end of the layer loop
            w.copy_(w_orig)
            b.copy_(b_orig)

    """stop"""
    # Visualize importance as a network plot using the SIREN's visualize function
    vis_img, wmin, wmax = SirenModel(ch_in=2, ch_hiddens=[128] * 4, ch_out=1).visualize(
        weights_replaced=W
    )
    for w in W[::2]:
        if isinstance(wmin, np.ndarray):
            wmin = torch.tensor(wmin)
            wmax = torch.tensor(wmax)
        w = minmax(w, wmin, wmax, device=device)
        mean_imp = w.mean()

    plt.tight_layout()
    plt.imshow(vis_img)
    plt.title("Occlusion-based neuron importance")
    plt.axis("off")
    plt.show()

    return W, vis_img


def get_models(checkpoint_file, device, classifier_class=WT):
    siren_rgb = SirenModel(
        ch_in=2, ch_hiddens=conf["siren_dim"], ch_out=1, omega=10
    ).to(device)
    # param_groups_siren = [ {'params': list(siren_rgb.parameters()), 'lr': conf['lr_siren_rgb']} ]
    PI = siren_rgb.pass_indices.shape[0]
    print("Passing number of indices:", PI)

    meta_sgd = MetaSGD(conf, PI).to(device)
    classifier = classifier_class(dim=conf["siren_dim"][1], conf=conf).to(device)

    checkpoint = torch.load(checkpoint_file, weights_only=True, map_location=device)
    siren_rgb.load_state_dict(checkpoint["siren_rgb"])
    classifier.load_state_dict(checkpoint["classifier"])
    meta_sgd.load_state_dict(checkpoint["meta_sgd"])

    return siren_rgb, classifier, meta_sgd


def get_trained_siren(checkpoint_file, siren, device, idx=0):
    weight_offset = torch.load(
        checkpoint_file, weights_only=True, map_location=device
    ).to(device)
    print(f"{weight_offset.shape = }")
    weight_offset = weight_offset[idx : idx + 1, :]
    print(f"{weight_offset.shape = }")
    l = prep_weights(siren.sirens, weight_offset)
    return l, weight_offset


def prep_weights(sirens, weight_offset):
    vls = sirens
    N = weight_offset.shape[0]
    shapes = [p.shape for p in vls]
    l = []
    c = 0
    for shape in shapes:
        w = weight_offset[:, c : (c + shape.numel())]
        w = w.view(*([N] + list(shape)))
        if conf["cls_loss_weight"] == 0:
            w = w.detach()  # speed up, no need to backprop is this is the case

        l.append(w)
        c += shape.numel()
    # assert c == siren_rgb.num_params(), (
    #     "c should be equal to weight count but %d != %d" % (c, WC)
    # )
    # make pairs of 2, and skip first layer
    l = [(l[i], l[i + 1]) for i in range(0, len(l) - 1, 2)]
    return l


if __name__ == "__main__":
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    siren_rgb, classifier, meta_sgd = get_models(
        conf["ckpt"], device, classifier_class=WT
    )
    siren_rgb_w_list = get_trained_siren(conf["weights"], siren_rgb, device)
    W, vis_img = occlusion(classifier, siren_rgb_w_list, device)
    plt.imshow(vis_img)
    plt.title("Occlusion-based neuron importance")
    plt.axis("off")
    plt.savefig(conf["save_to"])
    plt.show()
