
from unet_attention_temporal_test_multistep import unet_series_test_multistep
from unet_test_multistep import unet_test_multistep
from unet_attention_test_multistep import unet_attention_test_multistep


# Test the models trained using the first 1000 samples of the trainval dataset
#unet test
xdata = 'data/X_test_multistep.npy'
ydata = 'data/Y_test_multistep.npy'
stats = 'stats/unet_model_subset0_stats.pt'
model = 'model/unet_model_subset0.pth'
unet_test_multistep(xdata,ydata,stats,model)

#unet+attention test
xdata = 'data/X_test_multistep.npy'
ydata = 'data/Y_test_multistep.npy'
stats = 'stats/unet_attention_model_subset0_stats.pt'
model = 'model/unet_attention_model_subset0.pth'
unet_attention_test_multistep(xdata,ydata,stats,model)


#unt+attention+series RAS-Net test
xdata = 'data/X_test_series_multistep.npy'
ydata = 'data/Y_test_series_multistep.npy'
stats = 'stats/unet_attention_series_model_subset0_stats.pt'
model = 'model/unet_attention_series_model_subset0.pth'
unet_series_test_multistep(xdata,ydata,stats,model)


