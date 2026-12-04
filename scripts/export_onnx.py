import sys
import numpy as np
import torch
import onnxruntime as ort

sys.path.insert(0, "/Users/lljk/Desktop/MCU_TinyML/mcunet")
from mcunet.model_zoo import build_model

model, res, _ = build_model("mcunet-in2", pretrained=True)
model.eval()

x = torch.randn(1,3,res,res)

torch.onnx.export(
    model,
    x,
    "models/mcunet_in2.onnx",
    input_names = ["input"],
    output_names = ["logits"],
    opset_version=13,  
    dynamo=False, 
)

pt_out = model(x).detach().numpy()
sess = ort.InferenceSession("models/mcunet_in2.onnx")  # 打开刚导出的 ONNX
ort_out = sess.run(None, {"input": x.numpy()})[0]      # ONNX 算的结果

print("最大误差:", np.max(np.abs(pt_out - ort_out)))    # 小于 1e-5 就大功告成！

