from huggingface_hub import hf_hub_download
from tsfm_public.models.tinytimemixer import TinyTimeMixerForPrediction
# CORRECT repo name!
model = TinyTimeMixerForPrediction.from_pretrained(
"ibm-granite/granite-timeseries-ttm-r2",
revision="main"
)
print("✓ TTM model loaded successfully!")
