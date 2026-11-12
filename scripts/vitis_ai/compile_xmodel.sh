#!/bin/bash
# Compile a quantized INT8 *_int.xmodel for a DPU target with vai_c_xir (inside vai_container).
#
# All paths are relative to /workspace in the container, i.e. the Thesis/ folder
# (see start_container_bg.sh). Override any variable from the environment, e.g.:
#   ARCH_JSON=SAR_DDC_FPGA/scripts/fpga/deploy/DPU_archs/ZCU102_DPUCZDX8G_ISA1_B4096_arch_optimized.json \
#   OUT_DIR=INT8_XIR_model/student_FP_L1000_requant/recompiled_opt ./scripts/vitis_ai/compile_xmodel.sh

set -e

CONTAINER_NAME="${CONTAINER_NAME:-vai_container}"
XMODEL_INT="${XMODEL_INT:-INT8_XIR_model/student_FP_L1000_requant/FP-relu_s0_L1000_pt_int.xmodel}"
ARCH_JSON="${ARCH_JSON:-SAR_DDC_FPGA/scripts/fpga/deploy/DPU_archs/ZCU102_DPUCZDX8G_ISA1_B4096_arch_optimized.json}"
OUT_DIR="${OUT_DIR:-SAR_DDC_FPGA/models/FP-relu_s0_L1000_pt_opt}"
NET_NAME="${NET_NAME:-FactorizedPriorDPUWrapper_pt}"

docker exec "$CONTAINER_NAME" bash -c "
source /opt/vitis_ai/conda/etc/profile.d/conda.sh &&
conda activate vitis-ai-pytorch &&
export LD_PRELOAD=\$CONDA_PREFIX/lib/libstdc++.so.6:\$LD_PRELOAD &&
cd /workspace &&
vai_c_xir -x '$XMODEL_INT' -a '$ARCH_JSON' -o '$OUT_DIR' -n '$NET_NAME' &&
chmod -R a+rwX '$OUT_DIR'
"
