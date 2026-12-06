# Pinned Upstream Commits, Toolchain, and Driver Versions

Every patch in this repository was developed, compiled, and validated against the exact software stack below (`docker/Dockerfile.golden-v6` and `docker/Dockerfile.qwen4-v6`).

## 1. Upstream Git Pins

| Component | Repository | Pinned Commit / Version | Build Notes |
| :--- | :--- | :--- | :--- |
| **SGLang** | `https://github.com/sgl-project/sglang.git` | `23abe0e4f1550728a376cdf2307aeab0a563384d` (`0.5.24.dev2590+g23abe0e4f`) | Editable install from `python/pyproject_xpu.toml` (stripping external `sglang-kernel-xpu` dep to use local build) |
| **sgl-kernel-xpu** | `https://github.com/sgl-project/sgl-kernel-xpu.git` | `65f1e78d203dfc81f0967c983528ab0793ad5a2e` (`0.0.8`) | Built with `DPCPP_SYCL_TARGET=bmg`, `USE_MLA=OFF`, `USE_QSA=OFF`, `USE_MOE=ON`, `USE_FMHA=ON`, `USE_GDN=ON` |
| **torch_memory_saver** | `https://github.com/fzyzcjy/torch_memory_saver.git` | `a5c99f11b18ebb8e9fda71a68812e476ae49e417` | Built with `TMS_PLATFORM=xpu` |
| **XGrammar** | PyPI | `xgrammar==0.1.33` | Installed `--no-deps` |

## 2. Python & Intel oneAPI Stack

| Component | Version |
| :--- | :--- |
| **Base OS** | `ubuntu:24.04` (`Python 3.12`) |
| **Intel oneAPI** | `intel-deep-learning-essentials=2026.1.3-10` (oneAPI Compiler `2026.1`, `oneCCL 2022.1`, MKL `2026.1`, MPI `2021.18`) |
| **PyTorch XPU** | `torch==2.14.0+xpu`, `torchvision==0.29.0+xpu`, `torchaudio==2.11.0+xpu` (`https://download.pytorch.org/whl/xpu`) |
| **Triton XPU** | `triton-xpu` (`3.8.0`) |

## 3. Intel Graphics Userspace Drivers (SHA-256 Verified)

| Package | Version | SHA-256 |
| :--- | :--- | :--- |
| `intel-igc-core-2` | `2.42.6+23070` | `e20539632f2d99875d8f8b225d5da58b31f98baa54bb47c6328aa98ec473ab9d` |
| `intel-igc-opencl-2` | `2.42.6+23070` | `7f5593cf828503ffb8450967768bde9209e22753bc576296e846b5a751011fa3` |
| `libigdgmm12` | `22.10.2` | `053fceadb84a1d2f9a30a0d1bc9b16424b3f1a90cc49900fcd80aadcf25c8a4d` |
| `intel-ocloc` | `26.40.40196.8-0` | `b2868d6d7958cc5ca28fa9b48a7d39961760ee39ef07673d5b58894dd53d6b4e` |
| `intel-opencl-icd` | `26.40.40196.8-0` | `96046069e94680b761df6e83ddc64244721178b826e3e1f8af3ca104cfd0c7c2` |
| `libze-intel-gpu1` | `26.40.40196.8-0` | `d9c86b2bb195baea6936c2708846cd1fceeadc39bc5e167f728858a5ca6fb86e` |
| `libze1` | `1.34.0+u24.04` | `45210e4549cd965ad7b9f160eefe53cbcdba01af341bea7ac7ba0aedeeb613ba` |
| `libze-dev` | `1.34.0+u24.04` | `2813bb3b06d0d8c0f3c771051defabdd74da2e454661cd654ebabcfb5ab21c01` |

## 4. Target Hardware Envelope

- **GPU:** 1x / 2x / 4x Intel Arc Pro B70 (`BMG-G31` / Xe2, `32 GiB` GDDR6 per card, `608 GB/s` per card, PCIe Gen5 x16).
- **Linux Host KMD:** `xe` kernel driver (`iommu=pt`, `pcie_aspm=off` recommended for low-latency PCIe BAR2 P2P).
