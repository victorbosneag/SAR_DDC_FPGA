# 2026-10-13T16:35:41.037844687
import vitis

client = vitis.create_client()
client.set_workspace(path="hls")

comp = client.create_hls_component(name = "log-norm",cfg_file = ["hls_config.cfg"],template = "empty_hls_component")

