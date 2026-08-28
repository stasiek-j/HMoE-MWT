import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import MinMaxScaler

device = "cpu"


def minmax(x, vmin=None, vmax=None, device=device):
    if vmin is None:
        vmin = x.min()
    if vmax is None:
        vmax = x.max()

    ret = (x.to(device) - vmin.to(device)).to(device) / (
        vmax.to(device) - vmin.to(device)
    ).to(device)
    ret = ret * (1 - 0) + 0
    print("minmax: ", ret.min(), ret.max(), ret.shape)

    return ret


def rgba2rgb(rgba, background=(255, 255, 255)):
    row, col, ch = rgba.shape

    if ch == 3:
        return rgba

    assert ch == 4, "RGBA image has 4 channels."

    rgb = np.zeros((row, col, 3), dtype="float32")
    r, g, b, a = rgba[:, :, 0], rgba[:, :, 1], rgba[:, :, 2], rgba[:, :, 3]

    a = np.asarray(a, dtype="float32") / 255.0

    R, G, B = background

    rgb[:, :, 0] = r * a + (1.0 - a) * R
    rgb[:, :, 1] = g * a + (1.0 - a) * G
    rgb[:, :, 2] = b * a + (1.0 - a) * B

    return np.asarray(rgb, dtype="uint8")


def add_noise(tensor, scale, freq_decay=0.9, with_filter=False):
    """
    Add random/filtered noise to the input tensor.
    """
    noise = (
        torch.randn_like(tensor) * scale
    )  # extract noise from normal distribution [mean=0, std=scale]

    if with_filter:
        for i in range(noise.shape[0]):
            noise[i] *= (
                freq_decay**i
            )  # in case one wishes to trigger high-freq modes only

    return tensor + noise


def layer_(ch_in, ch_out, index, dev, omega=None, fourier=False, S0=0.25, a=100):
    assert omega is not None, "omega must be specified"
    eps = sys.float_info.epsilon

    w_ = torch.zeros(
        size=(
            ch_in,
            ch_out,
        ),
        device=dev,
    )  # [CI, CO]
    b_ = torch.zeros(size=(ch_out,), device=dev)  # [CO]

    if index == 0:
        v = 1.0 / ch_in
    else:
        v = 1.0 / omega * np.sqrt(6 / ch_in)
    torch.nn.init.uniform_(w_, -v, v)

    # # SIREN^2 weight initilization

    #
    i = 2 * (index + 1)
    scale = S0 / ((a + eps) ** (i / 2 - 1) + eps)
    # base = torch.empty_like(self.net[i].weight).uniform_(-np.sqrt(6.0/HL_dim)/w0, np.sqrt(6.0/HL_dim)/w0)   # base
    w_ = add_noise(w_, scale=scale, with_filter=False)

    train = True  # (index > 0)
    w_ = nn.Parameter(w_, requires_grad=train)
    b_ = nn.Parameter(b_, requires_grad=train)
    return [w_, b_]  # [CI, CO], [G, CI//G, CO//G] or [CO]


def get_pass_indices(siren):
    r = []
    for i, p in enumerate(siren.sirens):
        r += [1] * p.numel()
    indices = torch.tensor(r, device=siren.sirens[-1].device).nonzero().squeeze()
    return indices


class SirenModel(nn.Module):
    def __init__(self, ch_in, ch_hiddens, ch_out, omega=30.0, svd=False):
        super().__init__()
        self.ch_out = ch_out
        self.omega = omega

        # initialize an initial SIREN weight list
        siren_base = []

        dim = ch_hiddens[0]
        depth = len(ch_hiddens)
        self.depth = depth

        siren_base += layer_(ch_in, dim, index=0, dev=device, omega=omega)
        for k in range(1, depth + 1):
            siren_base += layer_(dim, dim, index=k, dev=device, omega=omega)

        self.sirens = nn.ParameterList(siren_base)
        self.out_scale = nn.Parameter(0.1 * torch.ones((ch_out,)))
        r_init = lambda size, a, b: a + (b - a) * torch.rand(size=size, device=device)
        ch_hidden = ch_hiddens[0]
        self.out = nn.Linear(dim, ch_out)
        self.act = lambda o, x: torch.sin(o * x)
        self.pass_indices = get_pass_indices(self)
        # print number of parameters for each named param
        for name, param in self.named_parameters():
            print(name, param.numel())
        self.svd = svd

    def num_params(self):
        return sum(
            [p.numel() for p in self.sirens]
        )  # exclude the last bias and weight # [:-2]

    def forward(self, x, omega: int = 0, weight_offset: torch.Tensor | None = None):
        if weight_offset is None:
            raise ValueError("Provide weight offset")
        # weight_offset as [N, E]
        assert len(x.shape) == 3, "x should be [N, H*W, CI]"
        assert len(weight_offset.shape) == 2, "weight_offset should be [N, E]"
        assert weight_offset.shape[1] == self.num_params(), (
            "weight_offset should have same number of elements as parameters"
        )
        assert weight_offset.shape[0] == x.shape[0], (
            "weight_offset should have same batch size as x"
        )
        N, HW = x.shape[0:2]

        WC = self.num_params()
        N = x.shape[0]
        # x is [N, H*W, CI]
        # each weight gets an offset
        shapes = [p.shape for p in self.sirens]  # [:-2]
        offsets = []
        global_i = 0
        for shape in shapes:
            w = weight_offset[:, global_i : (global_i + shape.numel())]
            w = w.view(*([N] + list(shape)))
            offsets.append(w)
            global_i += shape.numel()
        assert global_i == WC, "global_i should be equal to WC but %d != %d" % (
            global_i,
            WC,
        )
        assert len(offsets) == len(self.sirens), (
            "offsets should have same length as self.sirens"
        )

        m = self.sirens  # the siren weights and biases
        pairs = [(m[i], m[i + 1]) for i in range(0, len(m) - 1, 2)]
        mask = torch.zeros((N, pairs[0][0].shape[1]))
        mask[:, 1::2] = 1

        skip = None
        for i, (w, b) in enumerate(pairs):
            first = i == 0
            last = i == (len(pairs) - 1)

            off_w = offsets[i * 2]  # [N, CI, CO]
            off_b = offsets[i * 2 + 1]  # [N, CO]
            off_b = off_b.unsqueeze(1)  # [N, 1, CO]
            w = w.view(1, *w.shape)  # [1, CI, CO]
            if w.isnan().any():
                print(f"Changed {w.isnan().sum()} nan(s) to 0")
                w = w.nan_to_num()
            if b.isnan().any():
                print(f"Changed {b.isnan().sum()} nan(s) to 0")
                b = b.nan_to_num()
            w = w + off_w  # [N, CI, CO]
            if self.svd:
                u, s, v = torch.linalg.svd(w.float(), full_matrices=False)
                s = s * mask
                w = u @ torch.diag_embed(s) @ v

            assert not off_w.isnan().any(), "off_w should not contain nan values"
            assert not w.isnan().any(), "w should not contain nan values"
            assert not b.isnan().any(), "b should not contain nan values"
            assert not x.isnan().any(), "x should not contain nan values"
            # print(x, f"=x, {x.isnan().sum()} nan(s)")
            x = torch.matmul(x, w)  # [N, H*W, CO]
            b = b.view(1, 1, -1)  # [1, 1, CO] share over all H*W pixels
            b = b + off_b
            assert not x.isnan().any(), "x should not contain nan values"
            x = x + b  # [N, H*W, CO]
            assert not x.isnan().any(), "x should not contain nan values"

            if first:
                x = self.act(self.omega, x)
            else:
                x = self.act(1, x)
            # self.act(self.omega // max(i, 1), x)

        assert not x.isnan().any(), "x should not contain nan values"

        x = self.out(x)
        x = x.nan_to_num()
        assert not x.isnan().any(), (
            f"x should not contain nan values, contains {x.isnan().sum()} nan(s), {x.shape = }"
        )
        if not self.out_scale.isnan().any():
            x = x * self.out_scale  # [N, H*W, CO]
        else:
            print("Nan in self.out_scale")
        assert len(x.shape) == 3, "x should be [N, H*W, CO]"
        assert x.shape[0] == N, "batch size should be same as input"
        assert x.shape[1] == HW, "H*W should be same as input"
        assert x.shape[2] == self.ch_out, "CO should be same as output scale"
        assert not x.isnan().any(), "x should not contain nan values"

        return x

    def visualize(self, weight_offset=None, weights_replaced=None):
        import matplotlib.pyplot as plt
        import networkx as nx

        layers_weights = []
        layers_weights += [x for x in self.sirens]
        layers_weights += [self.out.weight.T, self.out.bias.T]
        print([l.shape for l in layers_weights])
        # Create graph
        G = nx.Graph()

        # Calculate layers sizes
        layers = [layers_weights[0].shape[0]]  # Input layer
        for i in range(2, len(layers_weights) - 1, 2):
            layers.append(layers_weights[i].shape[1])  # Hidden layers

        # Create positions for nodes
        print(layers)
        pos = {}
        node_count = 0
        for layer_idx, layer_size in enumerate(layers):
            if layer_idx != 0:
                biases = layers_weights[layer_idx * 2 + 1]
            else:
                biases = torch.zeros(layers[0])
            biases = biases.detach().cpu().numpy()

            print(biases.shape, layer_size, layer_idx)
            for neuron_idx in range(layer_size):
                # Normalize y position to be between 0 and 1
                y_pos = neuron_idx / (layer_size - 1) if layer_size > 1 else 0.5
                # print(biases.shape, neuron_idx, layer_size, layer_idx)
                G.add_nodes_from([(node_count, {"bias": biases[neuron_idx].item()})])
                pos[node_count] = (layer_idx, y_pos)
                node_count += 1

        # Add edges with weights
        current_node = 0
        weights = torch.cat(layers_weights[:-2:2])
        minmax_scaler_weights = MinMaxScaler().fit(weights.detach().cpu().numpy())
        if weights_replaced is not None:
            weights = torch.cat(weights_replaced[::2])
            minmax_scaler_weights = MinMaxScaler().fit(
                weights.reshape((-1, 1)).detach().cpu().numpy()
            )

        w_min, w_max = minmax_scaler_weights.data_min_, minmax_scaler_weights.data_max_
        biases = torch.cat([layers_weights[x] for x in range(1, len(layers), 2)])
        minmax_scaler_biases = MinMaxScaler().fit(
            biases.detach().cpu().numpy().reshape(-1, 1)
        )
        b_min, b_max = biases.min(), biases.max()
        del weights, biases
        for layer_idx in range(len(layers) - 1):
            current_layer_size = layers[layer_idx]
            next_layer_size = layers[layer_idx + 1]
            weights = layers_weights[layer_idx * 2]
            biases = layers_weights[layer_idx * 2 + 1]

            if weight_offset is not None:
                weights = weights + weight_offset[0, layer_idx * 2]
                biases = biases + weight_offset[0, layer_idx * 2 + 1]
            if weights_replaced is not None and layer_idx < len(layers_weights) - 1:
                weights = weights_replaced[(layer_idx - 1) * 2].squeeze(
                    0
                )  # pass the weights of the current layer, can be used to
                # visualize how important each neuron is in prediction.
                biases = weights_replaced[(layer_idx - 1) * 2 + 1].squeeze(0)
            # weights = minmax(weights.detach(), w_min, w_max)
            w_shape = weights.shape
            weights = minmax_scaler_weights.transform(
                weights.reshape((-1, 1)).detach().cpu().numpy()
            )
            weights = weights.reshape(w_shape)
            print(weights.shape, w_min, w_max)
            # print(torch.all(1 >= weights))
            # assert torch.all((1.01 >= weights) & (weights >= 0)), f'weights should be in 0, 1 since they`re scaled, currently: {weights.min() = }, {weights.max() = }'
            # biases = minmax(biases.detach(), b_min, b_max)
            # biases = minmax_scaler_biases.transform(biases.detach().cpu().numpy().reshape(-1, 1))

            for i in range(current_layer_size):
                for j in range(next_layer_size):
                    G.add_edge(
                        current_node + i,
                        current_node + current_layer_size + j,
                        weight=float(weights[i, j]),
                    )

            current_node += current_layer_size
        cmap_edges = plt.get_cmap("Reds")
        cmap_nodes = plt.get_cmap("Blues")
        edge_colors = [G[u][v]["weight"] for u, v in G.edges()]
        node_colors = [u[1]["bias"] for u in G.nodes.items()]
        # Draw the network
        plt.tight_layout()
        plt.figure(figsize=(20, 16))
        canvas = plt.gcf().canvas
        nx.draw(
            G,
            pos,
            node_color=node_colors,
            node_size=30,
            cmap=cmap_nodes,
            with_labels=False,
            edge_color=edge_colors,
            edge_cmap=cmap_edges,
        )
        vmin = min(edge_colors)
        vmax = max(edge_colors)
        sm = plt.cm.ScalarMappable(cmap=cmap_edges, norm=plt.Normalize(vmin, vmax))
        sm._A = []
        plt.colorbar(sm, ax=plt.gca(), ticks=np.linspace(vmin, vmax, 5), shrink=0.8)
        plt.colorbar(
            plt.cm.ScalarMappable(cmap=cmap_nodes),
            ax=plt.gca(),
            shrink=0.8,
            fraction=0.1,
            pad=0.05,
            orientation="horizontal",
        )
        plt.title("SIREN Network Architecture")
        plt.axis("off")
        canvas.draw()
        buf = canvas.buffer_rgba()
        img = np.asarray(buf)
        img = rgba2rgb(img)
        plt.close()
        return img, w_min, w_max


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    siren_rgb = SirenModel(ch_in=2, ch_hiddens=[128] * 4, ch_out=3, omega=30).to(device)
    param_groups_siren = [{"params": list(siren_rgb.parameters()), "lr": 1e-4}]
    plt.imshow(siren_rgb.visualize(weight_offset=torch.zeros((1, 128 * 4)))[0])
    plt.show()
