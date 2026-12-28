# ¿Qué hacer si la GPU NVIDIA no funciona en un portátil?

Primero pulsa **Comprobar GPU y controlador**: Local Forge mostrará la GPU NVIDIA visible para Windows, la versión del controlador instalada y la última disponible en la base de datos de NVIDIA. **Abrir página del controlador** te lleva a la página oficial del controlador adecuado.

## 1. Asegúrate de que la GPU sea visible

- Abre **Administrador de dispositivos → Adaptadores de pantalla**. La GPU NVIDIA debe aparecer sin un signo de advertencia amarillo.
- Ejecuta `nvidia-smi` en una terminal. Si no existe o falla, el problema está en el controlador o la BIOS, no en Local Forge.
- Los portátiles suelen tener dos GPU: una integrada AMD/Intel y una NVIDIA dedicada. Ambas deben ser visibles.

## 2. Comprueba el controlador

- Compara las versiones instalada y última en la tarjeta de comprobación de arriba.
- Si hay una actualización, descárgala desde la página de NVIDIA. En un portátil elige **Notebook / Laptop GPU**, no un controlador GeForce de escritorio.
- Usa un controlador **DCH** en Windows 10/11. Si ves errores extraños, haz una instalación limpia desde NVIDIA App o el instalador.
- Los controladores del fabricante del portátil (ASUS, MSI, Lenovo, Acer) pueden ser más antiguos que los de NVIDIA. Si el controlador oficial de NVIDIA se niega a instalarse, actualiza primero la BIOS/chipset y consulta la página de soporte del modelo.

## 3. Modo híbrido del portátil y MUX

- En la aplicación del fabricante (Armoury Crate, MSI Center, Lenovo Vantage, PredatorSense, etc.), activa **Ultimate / Discrete GPU / dGPU only** si está disponible. En modo **Optimus / Hybrid**, algunas aplicaciones solo ven la GPU integrada.
- En el Panel de control de NVIDIA → **Administrar configuración 3D**, selecciona **Procesador NVIDIA de alto rendimiento** para la aplicación.
- En Windows: **Configuración → Sistema → Pantalla → Gráficos**, añade `local-forge.exe` y `python.exe` y elige **Alto rendimiento**.
- Reinicia después de cambiar el modo MUX/GPU.

## 4. Energía y modo de Windows

- Conecta el cargador: muchos portátiles limitan la GPU con batería.
- Desactiva **Ahorro de batería** y elige el plan de energía **Alto rendimiento**.
- En el Panel de control de NVIDIA → **Modo de administración de energía**, elige **Preferir máximo rendimiento**.
- Asegúrate de que el portátil no esté en un modo silencioso que desactive la GPU dedicada.

## 5. CUDA y PyTorch

- Asegúrate de tener una **versión de PyTorch con CUDA**, no solo CPU:

```python
import torch
print(torch.__version__)
print(torch.cuda.is_available())
print(torch.version.cuda)
print(torch.cuda.get_device_name(0))
```

- Si `torch.cuda.is_available()` devuelve `False`, reinstala PyTorch con CUDA en el entorno correcto (`.venv`), no en el Python del sistema.
- Con 8 GB de VRAM, empieza con **QLoRA de 4 bits** (`quant4=auto`), no con ajuste fino completo.

## 6. Local Forge

- En **Configuración**, elige el dispositivo **GPU** o **Automático**.
- La GPU de Transformers necesita PyTorch con CUDA; GGUF necesita una versión de `llama-server` con CUDA. El `llama_bin` oficial de CPU no usa la GPU.
- Si el entrenamiento se queda sin memoria, reduce el contexto/batch o activa QLoRA de 4 bits.
- Consulta el registro de Local Forge: la comprobación del entorno muestra `torch.cuda.is_available()` y el nombre de la GPU.

## 7. Si aún no funciona

- Consulta **Administrador de dispositivos → Propiedades de la GPU NVIDIA → Estado del dispositivo**: los errores 43, 31, etc. suelen indicar un problema de controlador, energía o BIOS.
- Ejecuta `nvidia-smi -q` y guarda la salida: muestra si el controlador está cargado y si la GPU está deshabilitada.
- Actualiza la BIOS/chipset del portátil y repite la instalación limpia del controlador NVIDIA.
- Si NVIDIA no aparece ni siquiera en la BIOS o en el Administrador de dispositivos, es un problema de hardware/servicio; Local Forge no puede solucionarlo.
