import os
import time
import torch
from einops import rearrange
from torch.amp import GradScaler, autocast
from torchmetrics import F1Score

from datasets import unpack
from util import to_wandb_image


def validation(loader_val, name, inner_steps, forward, device, val_data, conf, img=False):
    is_3d = conf['is_3d']

    all_predicted_labels = []
    all_actual_labels = []
    all_psnrs = []

    with autocast(enabled=conf['auto_cast'], device_type=device, dtype=torch.float16):
        timings = []
        inference_start = time.time()
        time_since_print = 0

        ijk = 0
        for tp in loader_val:
            ijk += 1
            image, label = unpack(tp, conf, torch.device('cpu'))
            logits, _, psnrs = forward(image.to(device), conf['sample_size'], None, False, inner_steps=inner_steps, save_siren=(ijk==1))
            # pred = logits.argmax(dim=1) if not conf['model'] == 'SEGM' else logits # [N]
            match conf['model']:
                case 'SEGM':
                    pred = logits
                case "SEGM2":
                    pred = (logits > .5)
                case _:
                    pred = logits.argmax(dim=1).detach().cpu()
            label = label.squeeze(1).view(label.shape[0], -1)  if conf['model'] == 'SEGM' else label
            if conf['model'] == 'SEGM2':
                label = label.squeeze(1)
            all_predicted_labels.append(pred.detach().cpu())
            all_actual_labels.append(label.detach().cpu())
            all_psnrs.append(psnrs.detach().cpu())
            prod = lambda l: l[0] * prod(l[1:]) if len(l) > 1 else l[0]
            if (time.time() - time_since_print) > 10:
                time_since_print = time.time()
                # print('validation scale', image.min(), image.max())
                print(pred.shape, label.shape)
                print('so far list sizes', len(all_predicted_labels), len(all_actual_labels), len(all_psnrs))
                print('pred', pred)
                print('actual', label)
                print('acc of batch',  (pred == label).long().sum().item() / prod(pred.shape))
                print('time taken so far', (time.time() - inference_start) / 60.0, 'minutes', flush=True)
                print()

            assert len(all_predicted_labels) == len(all_actual_labels) == len(all_psnrs)
        
        torch.cuda.synchronize()
        inference_end = time.time()
        val_took = (inference_end - inference_start)

        all_actual_labels = torch.cat(all_actual_labels)
        all_predicted_labels = torch.cat(all_predicted_labels)

        # checks
        assert all_actual_labels.shape == all_predicted_labels.shape, f'{all_actual_labels.shape} != {all_predicted_labels.shape}'
        if not  conf['model'].startswith('SEGM'):
            assert len(all_actual_labels.shape) == 1
        assert all_actual_labels.shape[0] == len(loader_val.dataset)

        correct_count = (all_actual_labels == all_predicted_labels).long().sum().item()
        total_count = prod(all_actual_labels.shape)
        acc = correct_count / total_count
        psnr_avg = torch.cat(all_psnrs).mean()


        ## Below works only for binary class
        # tp = (all_predicted_labels * all_actual_labels).sum()
        # fp = (all_predicted_labels * (~all_actual_labels)).sum()
        # fn = ((all_predicted_labels) * all_actual_labels).sum()
        # f1 = tp / (tp + 0.5 * (fp + fn))
        f1_scorer = F1Score('multiclass', num_classes=conf['class_count'], average='macro')
        f1 = f1_scorer(all_predicted_labels, all_actual_labels)

        print(f'Validation {name} accuracy: {acc}, psnr: {psnr_avg} computed from {correct_count} / {total_count} samples')
        print(f'Validation {name} F1 score: {f1}')


        val_data[f'acc_{name}'] = float(acc)
        val_data[f'psnr_{name}'] = float(psnr_avg)
        val_data[f'f1_{name}'] = float(f1)
        if img:
            print(f"Validation {name} image shape = {image.shape}, label shape = {label.shape}")
            val_data[f'img_{name}'] = to_wandb_image(rearrange(image[0], 'c h w -> h w c'), f"Validation {name} Image")
            val_data[f"segm_{name}"] = to_wandb_image(pred[0].unsqueeze(-1), f"Validation {name} Segmentation" )
            # val_data[f"segm_next{name}"] = to_wandb_image(pred[1].unsqueeze(-1), f"Validation {name} Next Segmentation" )

        # also compute acc per gt class
        if not conf['model'] == 'SEGM':
            acc_per_class = []
            label_count = torch.amax(all_actual_labels).item() + 1
            print('label count', label_count)
            for c in range(label_count):
                mask = (all_actual_labels == c)
                correct_count = (all_actual_labels[mask] == all_predicted_labels[mask]).long().sum().item()
                total_count = mask.long().sum().item()
                pair = ('c=' + str(c), correct_count, total_count, str(round(float(100 * correct_count / (total_count + 1e-6)), 2)) + '%')
                acc_per_class.append(pair)
            print('Accuracies per class', acc_per_class)


def validation_moe(loader_val, name, inner_steps, forward, device, val_data, conf, img=False):
    is_3d = conf['is_3d']

    all_predicted_labels = []
    all_actual_labels = []
    all_psnrs = []

    with autocast(enabled=conf['auto_cast'], device_type=device, dtype=torch.float16):
        timings = []
        inference_start = time.time()
        time_since_print = 0

        ijk = 0
        for tp in loader_val:
            ijk += 1
            image, label = unpack(tp, conf, torch.device('cpu'))
            logits, _, psnrs, balance = forward(image.to(device), conf['sample_size'], None, False, inner_steps=inner_steps, save_siren=(ijk==1))
            # pred = logits.argmax(dim=1) if not conf['model'] == 'SEGM' else logits # [N]
            match conf['model']:
                case 'SEGM':
                    pred = logits
                case "SEGM2":
                    pred = (logits > .5)
                case _:
                    pred = logits.argmax(dim=1).detach().cpu()
            label = label.squeeze(1).view(label.shape[0], -1)  if conf['model'] == 'SEGM' else label
            if conf['model'] == 'SEGM2':
                label = label.squeeze(1)
            all_predicted_labels.append(pred.detach().cpu())
            all_actual_labels.append(label.detach().cpu())
            all_psnrs.append(psnrs.detach().cpu())
            prod = lambda l: l[0] * prod(l[1:]) if len(l) > 1 else l[0]
            if (time.time() - time_since_print) > 10:
                time_since_print = time.time()
                # print('validation scale', image.min(), image.max())
                print(pred.shape, label.shape)
                print('so far list sizes', len(all_predicted_labels), len(all_actual_labels), len(all_psnrs))
                print('pred', pred)
                print('actual', label)
                print('acc of batch',  (pred == label).long().sum().item() / prod(pred.shape))
                print('time taken so far', (time.time() - inference_start) / 60.0, 'minutes', flush=True)
                print()

            assert len(all_predicted_labels) == len(all_actual_labels) == len(all_psnrs)
        
        torch.cuda.synchronize()
        inference_end = time.time()
        val_took = (inference_end - inference_start)

        all_actual_labels = torch.cat(all_actual_labels)
        all_predicted_labels = torch.cat(all_predicted_labels)

        # checks
        assert all_actual_labels.shape == all_predicted_labels.shape, f'{all_actual_labels.shape} != {all_predicted_labels.shape}'
        if not  conf['model'].startswith('SEGM'):
            assert len(all_actual_labels.shape) == 1
        assert all_actual_labels.shape[0] == len(loader_val.dataset)

        correct_count = (all_actual_labels == all_predicted_labels).long().sum().item()
        total_count = prod(all_actual_labels.shape)
        acc = correct_count / total_count
        psnr_avg = torch.cat(all_psnrs).mean()


        ## Below works only for binary class
        # tp = (all_predicted_labels * all_actual_labels).sum()
        # fp = (all_predicted_labels * (~all_actual_labels)).sum()
        # fn = ((all_predicted_labels) * all_actual_labels).sum()
        # f1 = tp / (tp + 0.5 * (fp + fn))
        f1_scorer = F1Score('multiclass', num_classes=conf['class_count'], average='macro')
        f1 = f1_scorer(all_predicted_labels, all_actual_labels)

        print(f'Validation {name} accuracy: {acc}, psnr: {psnr_avg} computed from {correct_count} / {total_count} samples')
        print(f'Validation {name} F1 score: {f1}')


        val_data[f'acc_{name}'] = float(acc)
        val_data[f'psnr_{name}'] = float(psnr_avg)
        val_data[f'f1_{name}'] = float(f1)
        if img:
            print(f"Validation {name} image shape = {image.shape}, label shape = {label.shape}")
            val_data[f'img_{name}'] = to_wandb_image(rearrange(image[0], 'c h w -> h w c'), f"Validation {name} Image")
            val_data[f"segm_{name}"] = to_wandb_image(pred[0].unsqueeze(-1), f"Validation {name} Segmentation" )
            # val_data[f"segm_next{name}"] = to_wandb_image(pred[1].unsqueeze(-1), f"Validation {name} Next Segmentation" )

        # also compute acc per gt class
        if not conf['model'] == 'SEGM':
            acc_per_class = []
            label_count = torch.amax(all_actual_labels).item() + 1
            print('label count', label_count)
            for c in range(label_count):
                mask = (all_actual_labels == c)
                correct_count = (all_actual_labels[mask] == all_predicted_labels[mask]).long().sum().item()
                total_count = mask.long().sum().item()
                pair = ('c=' + str(c), correct_count, total_count, str(round(float(100 * correct_count / (total_count + 1e-6)), 2)) + '%')
                acc_per_class.append(pair)
            print('Accuracies per class', acc_per_class)
