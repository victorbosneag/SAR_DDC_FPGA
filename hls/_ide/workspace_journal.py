# 2026-12-09T04:02:21.586404232
import vitis

client = vitis.create_client()
client.set_workspace(path="hls")

comp = client.get_component(name="entropy-encode")
comp.run(operation="SYNTHESIS")

comp.run(operation="PACKAGE")

comp.run(operation="SYNTHESIS")

comp.run(operation="SYNTHESIS")

comp.run(operation="PACKAGE")

comp.run(operation="SYNTHESIS")

comp.run(operation="PACKAGE")

