import torch
import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.append(parent_dir)

from model_zoo.edsr import buildEDSR
from model_zoo.carn import buildCARN
from model_zoo.camsr import buildCamSR
from model_zoo.mambair import buildMambaIR_light
from model_zoo.mambairv2 import buildMambaIRv2_light
from model_zoo.swinir import buildSwinIR_light
from model_zoo.mair import buildMaIR_Small
from model_zoo.slvr import buildSLVR
from model_zoo.srformer import buildSRFormer_light
from model_zoo.echosr import buildEchoSR
from model_zoo.dmnet import buildDMNet
from model_zoo.elan import buildELAN
from model_zoo.tranmamba import buildTranMamba

# Classicial Super-Resolution
# from model_zoo.cat import buildCAT
# from model_zoo.dat import buildDAT
# from model_zoo.edsr import buildEDSR
# from model_zoo.hat import buildHAT
# from model_zoo.rcan import buildRCAN

from utils_fvcore import FLOPs
fvcore_flop_count = FLOPs.fvcore_flop_count

if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    H = 720
    W = 1280
    scale = 4
    init_model = buildCamSR(upscale=scale).to(device)
    model_name = init_model.__class__.__name__
    with torch.no_grad():
        params, flops, peak_memory, avg_time = FLOPs.fvcore_flop_count(init_model, input_shape=(3, H // scale, W // scale))
    print(f"  Params={params / 1e3:.2f}K, FLOPs={flops:.2f}, peakmemory={peak_memory:.2f}, avgtime={avg_time:.2f}")

    # ---------- 表格化保存（居中对齐） ----------
    output_file = "camsr.txt"

    file_exists = os.path.isfile(output_file)

    with open(output_file, "a") as f:
        if not file_exists:
            # 表头居中对齐
            f.write(f"{'Model':^20} {'Params(K)':^15} {'Flops(G)':^15} {'peakmemory(M)':^15} {'avgtime(ms)':^15}\n")
            f.write(f"{'-' * 20} {'-' * 15} {'-' * 15} {'-' * 15} {'-' * 15}\n")
        # 数据行居中对齐（数值保留两位小数）
        f.write(f"{model_name:^20} {params/1e3:^15.02f} {flops:^15.02f} {peak_memory:^15.2f} {avg_time:^15.2f}\n")