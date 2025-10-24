import numpy as np
import torch
def clean_array_with_neighbors_mean(arr):
    arr = arr.copy()
    nan_or_inf = np.isnan(arr) | np.isinf(arr)
    if not np.any(nan_or_inf):
        return arr
    mean_val = np.nanmean(arr[~np.isinf(arr)])


    indices = np.argwhere(nan_or_inf)
    for idx in indices:

        slices = []
        for d, i in enumerate(idx):
            lo = max(i - 1, 0)
            hi = min(i + 2, arr.shape[d])
            slices.append(slice(lo, hi))
        neighborhood = arr[tuple(slices)]


        valid_neighbors = neighborhood[~np.isnan(neighborhood) & ~np.isinf(neighborhood)]


        arr[tuple(idx)] = np.mean(valid_neighbors) if valid_neighbors.size > 0 else mean_val

    return arr


def clean_tensor_with_neighbors_mean(tensor):
    tensor = tensor.clone()
    nan_or_inf = torch.isnan(tensor) | torch.isinf(tensor)

    if not nan_or_inf.any():
        return tensor


    valid_values = tensor[~nan_or_inf]
    global_mean = valid_values.mean()


    indices = torch.nonzero(nan_or_inf, as_tuple=False)

    for idx in indices:

        slices = []
        for dim, i in enumerate(idx):
            lo = max(i.item() - 1, 0)
            hi = min(i.item() + 2, tensor.shape[dim])
            slices.append(slice(lo, hi))

        neighborhood = tensor[tuple(slices)]
        neighborhood_valid = neighborhood[~torch.isnan(neighborhood) & ~torch.isinf(neighborhood)]

        replacement = neighborhood_valid.mean() if neighborhood_valid.numel() > 0 else global_mean
        tensor[tuple(idx)] = replacement

    return tensor


def corner_outlier_removal(data, channel_idx, corner_size=3, threshold=100):

    data_clean = data.copy()
    channel_data = data[:, channel_idx, :, :]
    h, w = channel_data.shape[-2], channel_data.shape[-1]

    # 定义四个角落区域
    corners = [
        (0, corner_size, 0, corner_size),  # 左上
        (0, corner_size, w - corner_size, w),  # 右上
        (h - corner_size, h, 0, corner_size),  # 左下
        (h - corner_size, h, w - corner_size, w)  # 右下
    ]

    def process_corner(corner):

        median = np.median(corner, axis=(1, 2), keepdims=True)


        upper_threshold = threshold * median
        lower_threshold = median / threshold


        outliers_high = corner > upper_threshold
        outliers_low = corner < lower_threshold
        outliers = outliers_high | outliers_low


        return np.where(outliers, median, corner)


    for (i_start, i_end, j_start, j_end) in corners:
        corner_data = channel_data[:, i_start:i_end, j_start:j_end]
        processed_corner = process_corner(corner_data)
        data_clean[:, channel_idx, i_start:i_end, j_start:j_end] = processed_corner

    return data_clean

def corner_outlier_removal_series(data, channel_idx, corner_size=3, threshold=100):

    data_clean = data.copy()
    channel_data = data[:, :,channel_idx, :, :]
    h, w = channel_data.shape[-2], channel_data.shape[-1]


    corners = [
        (0, corner_size, 0, corner_size),
        (0, corner_size, w - corner_size, w),
        (h - corner_size, h, 0, corner_size),
        (h - corner_size, h, w - corner_size, w)
    ]

    def process_corner(corner):

        median = np.median(corner, axis=(1, 2,3), keepdims=True)

        upper_threshold = threshold * median
        lower_threshold = median / threshold

        outliers_high = corner > upper_threshold
        outliers_low = corner < lower_threshold
        outliers = outliers_high | outliers_low

        return np.where(outliers, median, corner)

    for (i_start, i_end, j_start, j_end) in corners:
        corner_data = channel_data[:, :,i_start:i_end, j_start:j_end]
        processed_corner = process_corner(corner_data)
        data_clean[:, :,channel_idx, i_start:i_end, j_start:j_end] = processed_corner

    return data_clean