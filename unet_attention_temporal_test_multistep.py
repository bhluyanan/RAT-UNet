import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

import unet_attention_temporal
import dataclean

def unet_series_test_multistep(xdatafile,ydatafile,statsfile,modelfile):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    X_tensor = np.load(xdatafile)
    Y_tensor = np.load(ydatafile)
    X_tensor = dataclean.clean_array_with_neighbors_mean(X_tensor)
    Y_tensor = dataclean.clean_array_with_neighbors_mean(Y_tensor)

    X_tensor = torch.tensor(X_tensor, dtype=torch.float32)
    Y_tensor = torch.tensor(Y_tensor, dtype=torch.float32)
    X_tensor = dataclean.clean_tensor_with_neighbors_mean(X_tensor)
    Y_tensor = dataclean.clean_tensor_with_neighbors_mean(Y_tensor)

    loaded_stats = torch.load(statsfile)
    X_mean, X_std = loaded_stats['X_mean'], loaded_stats['X_std']
    Y_mean, Y_std = loaded_stats['Y_mean'], loaded_stats['Y_std']

    X_std[X_std == 0] = 1.0
    Y_std[Y_std == 0] = 1.0

    X_tensor_norm = (X_tensor - X_mean) / X_std
    Y_tensor_norm = Y_tensor.clone()
    Y_tensor_norm[:,:,4:6] = (Y_tensor[:,:,4:6] - Y_mean) / Y_std
    Y_tensor_norm[:,:,0:4] = (Y_tensor[:,:,0:4] - X_mean[:,:,0:4]) / X_std[:,:,0:4]

    dataset = TensorDataset(X_tensor_norm, Y_tensor_norm)
    batch_size = 64
    test_loader = DataLoader(dataset, batch_size=batch_size)

    model = unet_attention_temporal.UNetConvLSTM(in_channels=6, out_channels=2,T_in=5,T_out=5).to(device)
    model.load_state_dict(torch.load(modelfile))
    model.eval()

    num_steps = 20
    criterion = nn.MSELoss(reduction='none')
    all_mse_total = []
    all_mse_pressure = []
    all_mse_saturation = []
    all_predictions = []

    with torch.no_grad():
        for X_batch, Y_seq in tqdm(test_loader):
            X_batch = X_batch.to(device)
            Y_seq = Y_seq.to(device)

            batch_size = X_batch.size(0)
            current_input = X_batch.clone()

            batch_mse_total = []
            batch_mse_pressure = []
            batch_mse_saturation = []
            batch_predictions = []

            for step in range(num_steps):
                pred = model(current_input)
                gt = Y_seq[:, 5*step:5*(step+1),4:6]

                batch_predictions.append(pred.cpu().numpy())

                mse = criterion(pred, gt).mean(dim=[2, 3,4])
                mse_p = criterion(pred[:, :,0], gt[:, :,0]).mean(dim=[2,3])
                mse_s = criterion(pred[:, :,1], gt[:,:, 1]).mean(dim=[2,3])

                batch_mse_total.append(mse.cpu().numpy())
                batch_mse_pressure.append(mse_p.cpu().numpy())
                batch_mse_saturation.append(mse_s.cpu().numpy())


                current_input = torch.cat([Y_seq[:, 5*step:5*(step+1),0:4] , pred], dim=2)


            batch_mse_total_2 = []
            for arr in batch_mse_total:

                for i in range(arr.shape[1]):
                    batch_mse_total_2.append(arr[:, i])

            batch_mse_pressure_2 = []
            for arr in batch_mse_pressure:

                for i in range(arr.shape[1]):
                    batch_mse_pressure_2.append(arr[:, i])

            batch_mse_saturation_2 = []
            for arr in batch_mse_saturation:

                for i in range(arr.shape[1]):
                    batch_mse_saturation_2.append(arr[:, i])

            batch_predictions_2 = []
            for arr in batch_predictions:

                for i in range(arr.shape[1]):
                    batch_predictions_2.append(arr[:, i])

            batch_mse_total = np.stack(batch_mse_total_2, axis=0).T
            batch_mse_pressure = np.stack(batch_mse_pressure_2, axis=0).T
            batch_mse_saturation = np.stack(batch_mse_saturation_2, axis=0).T
            batch_predictions = np.stack(batch_predictions_2, axis=1)


            all_mse_total.append(batch_mse_total)
            all_mse_pressure.append(batch_mse_pressure)
            all_mse_saturation.append(batch_mse_saturation)
            all_predictions.append(batch_predictions)

    all_mse_total = np.concatenate(all_mse_total, axis=0)
    all_mse_pressure = np.concatenate(all_mse_pressure, axis=0)
    all_mse_saturation = np.concatenate(all_mse_saturation, axis=0)
    all_predictions = np.concatenate(all_predictions, axis=0)


    print("Unet attention series test result:")

    mean_mse_total = np.mean(all_mse_total, axis=0)       # shape: (n_steps,)
    mean_mse_pressure = np.mean(all_mse_pressure, axis=0)
    mean_mse_saturation = np.mean(all_mse_saturation, axis=0)


    for step in range(mean_mse_total.shape[0]):
        print(f"Step {step+1:3d} - Total MSE: {mean_mse_total[step]:.6f}, "
              f"Pressure MSE: {mean_mse_pressure[step]:.6f}, "
              f"Saturation MSE: {mean_mse_saturation[step]:.6f}")
