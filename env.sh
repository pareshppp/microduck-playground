# Source before running Isaac Lab locally: `source env.sh`
# WSLg on this hybrid laptop: Mesa defaults to llvmpipe (software GL), and
# forcing d3d12 alone picks the AMD Radeon 890M iGPU. Pin it to the NVIDIA card.
export GALLIUM_DRIVER=d3d12
export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
