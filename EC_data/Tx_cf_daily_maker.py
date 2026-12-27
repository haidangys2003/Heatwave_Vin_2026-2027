import numpy as np
import xarray as xr
import glob

files = glob.glob(r'../Tx_cf_6hourly/*nc')
#print(files)

for file_name in files:
  ds1 = xr.open_dataset(file_name)
  day = file_name.lstrip('../Tx_cf_6hourly/Tx_cf_').rstrip('.nc')
  ds2 = ds1.resample(time='1D').max()
  ds2.to_netcdf(rf'./Tx_cf_daily_{day}.nc')
