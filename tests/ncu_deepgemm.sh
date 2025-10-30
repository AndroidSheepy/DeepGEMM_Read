export DG_NSYS_PROFILING=TRUE
sudo /opt/nvidia/nsight-compute/2025.2.1/ncu -k 'fp8_gemm_kernel' --set full --launch-count 10  -o ncu_deepgemm.ncu-rep -f \
python3 new_test_core.py