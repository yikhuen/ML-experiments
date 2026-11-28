import json, os, glob, inspect
import transformers
from transformers.quantizers.auto import AUTO_QUANTIZER_MAPPING, AUTO_QUANTIZATION_CONFIG_MAPPING
print("quantizers:", sorted(AUTO_QUANTIZER_MAPPING.keys()))
print("modelopt in mapping:", "modelopt" in AUTO_QUANTIZER_MAPPING)
if "modelopt" in AUTO_QUANTIZER_MAPPING:
    q = AUTO_QUANTIZER_MAPPING["modelopt"]
    print("class:", q, inspect.getsourcefile(q))
    src = inspect.getsource(q)
    print(src[:4000])
