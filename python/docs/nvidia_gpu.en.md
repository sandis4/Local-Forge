# What to do if the NVIDIA GPU does not work on a laptop?

First press **Check GPU and driver**: Local Forge will show the NVIDIA GPU visible to Windows, the installed driver version, and the latest version available in NVIDIA's database. **Open driver page** takes you to the official page for the right driver.

## 1. Make sure the GPU is visible at all

- Open **Device Manager → Display adapters**. The NVIDIA GPU must be listed without a yellow warning sign.
- Run `nvidia-smi` in a terminal. If it is missing or fails, the problem is at the driver/BIOS level, not in Local Forge.
- Laptops often have two GPUs: integrated AMD/Intel and discrete NVIDIA. Both should be visible.

## 2. Check the driver

- Compare the installed and latest versions in the check card above.
- If an update is available, download it from the NVIDIA page. For a laptop choose **Notebook / Laptop GPU**, not a desktop GeForce driver.
- Use a **DCH** driver on Windows 10/11. If you see strange errors, use a clean install from NVIDIA App / the installer.
- Laptop-vendor drivers (ASUS, MSI, Lenovo, Acer) can be older than NVIDIA's. If the official NVIDIA driver refuses to install, update the BIOS/chipset first and check the model support page.

## 3. Laptop hybrid mode and MUX

- In the vendor app (Armoury Crate, MSI Center, Lenovo Vantage, PredatorSense, etc.) enable **Ultimate / Discrete GPU / dGPU only** if available. In **Optimus / Hybrid** mode some apps only see the integrated GPU.
- In NVIDIA Control Panel → **Manage 3D settings** select **High-performance NVIDIA processor** for the app.
- In Windows: **Settings → System → Display → Graphics**, add `local-forge.exe` and `python.exe`, and choose **High performance**.
- Reboot after changing the MUX/GPU mode.

## 4. Power and Windows mode

- Connect the charger: many laptops limit the GPU on battery.
- Disable **Battery saver** and choose the **High performance** power plan.
- In NVIDIA Control Panel → **Power management mode** choose **Prefer maximum performance**.
- Make sure the laptop is not in a quiet mode that disables the discrete GPU.

## 5. CUDA and PyTorch

- Make sure you have a **CUDA build of PyTorch**, not CPU-only:

```python
import torch
print(torch.__version__)
print(torch.cuda.is_available())
print(torch.version.cuda)
print(torch.cuda.get_device_name(0))
```

- If `torch.cuda.is_available()` is `False`, reinstall PyTorch with CUDA into the right environment (`.venv`), not the system Python.
- With 8 GB VRAM start with **QLoRA 4-bit** (`quant4=auto`), not full fine-tuning.

## 6. Local Forge

- In **Settings** choose the **GPU** or **Auto** device.
- Transformers GPU needs CUDA PyTorch; GGUF needs a separate CUDA build of `llama-server`. The stock CPU `llama_bin` does not use the GPU.
- If training runs out of memory, reduce context/batch or enable 4-bit QLoRA.
- Check the Local Forge log: the environment check prints `torch.cuda.is_available()` and the GPU name.

## 7. If it still does not work

- Check **Device Manager → NVIDIA GPU properties → Device status**: error 43, 31, etc. usually points to the driver, power, or BIOS.
- Run `nvidia-smi -q` and keep the output: it shows whether the driver is loaded and whether the GPU is disabled.
- Update the laptop BIOS/chipset, then repeat the clean NVIDIA driver install.
- If NVIDIA is not visible even in BIOS/Device Manager, this is a hardware/service issue; Local Forge cannot fix it.
