# 2026-10-26T03:37:55.141361350
import vitis

client = vitis.create_client()
client.set_workspace(path="hls")

comp = client.get_component(name="log-norm")
comp.run(operation="SYNTHESIS")

comp.run(operation="CO_SIMULATION")

comp.run(operation="CO_SIMULATION")

comp.run(operation="SYNTHESIS")

comp.run(operation="CO_SIMULATION")

