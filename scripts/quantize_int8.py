import numpy as np
import tensorflow as tf


converter = tf.lite.TFLiteConverter.from_saved_model("models/tf_saved_model")
converter.optimizations = [tf.lite.Optimize.DEFAULT]

def representative_dataset():
    for _ in range(30):
        sample = np.random.uniform(-1.0, 1.0, size=(1, 160, 160, 3)).astype(np.float32)
        yield [sample]

converter.representative_dataset = representative_dataset

# 4. 强制全 INT8（输入/输出/算子全为 int8）
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8

# 5. 执行转换并保存为 .tflite
tflite_int8 = converter.convert()
with open("models/mcunet_in2_int8.tflite", "wb") as f:
    f.write(tflite_int8)

print("量化成功！大小(MB):", round(len(tflite_int8) / (1024 * 1024), 2))