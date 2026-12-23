# 2026-12-15T15:11:40.042446584
import vitis

client = vitis.create_client()
client.set_workspace(path="hls")

comp = client.get_component(name="entropy-encode")
comp.run(operation="C_SIMULATION")

